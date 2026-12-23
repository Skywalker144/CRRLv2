"""Single joint PPO. All denominators refer to the complete macro step."""
import math

import torch

from ..models.distribution import cross_entropy, hl_targets
from ..models._parameters import ApexConfig
from ..models.primitives import centered_soft_cap

KL_LIMITS = (.025, .025, .090)
MANA_PLAY_PROBS = (.025, .04, .08, .25, .65)
FREE, CARD, VALID, MULTI_TILE, LEGAL_CARDS, CHOSEN_MULTI, MULTI_OPT = range(7)
WDL, DELTA, SPATIAL, BELIEF = range(7, 11)


def legal_masks(u):
    shifts = torch.arange(32, dtype=torch.int32, device=u.device)
    flags = ((u[..., 176, None] >> shifts[:16]) & 1).bool()
    cells = ((u[..., 104:176, None] >> shifts) & 1).bool().unflatten(-2, (4, 18)).flatten(-2)
    i = torch.arange(576, device=u.device)
    playable = flags[..., :4] & ((u[..., 1:5] & 65536) != 0)
    tile = cells & playable[..., None] & (~flags[..., 8:12, None] | ((i >= 18) & (i % 18 != 0)))
    return torch.cat((tile.any(-1), flags[..., 4:6]), -1), tile


def _logp(z, legal):
    blank = ~legal.any(-1, True) & (torch.arange(z.size(-1), device=z.device) == 0)
    return z.float().masked_fill(~legal, -1.e9).masked_fill(blank, 0.).log_softmax(-1)


def logps(out, opt, tile):
    gate = torch.cat((torch.ones_like(opt[..., :1]), opt), -1)
    return _logp(out.act, gate), _logp(out.tile, tile)


def gather(x, i):
    return x.gather(-1, i.long()[..., None]).squeeze(-1)


def selected(lp, actions):
    s, t = actions.long().unbind(-1)
    card = (s >= 1) & (s <= 4)
    row = gather(lp[1].flatten(-2), (s-1).clamp(0, 3)*576+t)
    return torch.stack((gather(lp[0], s), torch.where(card, row, 0.)), -1)


def mana_play_target(packed, opt, probs=MANA_PLAY_PROBS):
    """Piecewise-linear prior at 5, 7, 9, 9.65 and 10 elixir."""
    m = packed[..., 186].float()*1.e-4
    a, b, c, d, e = probs
    p = torch.where(m <= 5., a, torch.where(m <= 7., a + ((b-a)/2.)*(m-5.),
        torch.where(m <= 9., b + ((c-b)/2.)*(m-7.), torch.where(m <= 9.65,
        c + ((d-c)/.65)*(m-9.), d + ((e-d)/.35)*(m-9.65).clamp(0., .35)))))
    return m, torch.where(opt.any(-1), p, 0.)


def mana_prior_7way(packed, opt, probs=MANA_PLAY_PROBS):
    _, p = mana_play_target(packed, opt, probs)
    q = torch.cat(((1-p)[..., None], opt*(p/opt.sum(-1).clamp_min(1))[..., None]), -1)
    return q, -(q*q.clamp_min(1.e-8).log()).sum(-1)


def full_mana_leak_kl(lp_act, packed, opt, threshold=9.5, probs=MANA_PLAY_PROBS):
    m, p = mana_play_target(packed, opt, probs)
    p = p.clamp(1.e-6, 1.-1.e-6)
    play = lp_act[..., 1:].masked_fill(~opt, -1.e9).logsumexp(-1)
    active = opt.any(-1) & (m >= threshold) & (play.exp() < p)
    kl = (1-p)*((1-p).log()-lp_act[..., 0])+p*(p.log()-play)
    return torch.where(active, kl.clamp_min(0.), 0.)


def mean(x, mask, count):
    return torch.where(mask, x, 0.).sum()/count.detach().clamp_min(1.)


def masks(b, opt):
    valid = b['valid'].bool()
    free = valid & opt.any(-1)
    slot = b['actions'][..., 0]
    play = free & (slot > 0)
    return valid, free, play, play & (slot <= 4)


def counts(*rows):
    return torch.stack([r.sum(dtype=torch.float32) for r in rows]).detach()


def actor_counts(b, ppg=False):
    opt, tile = legal_masks(b['packed'])
    valid, free, play, card = masks(b, opt)
    multi = tile.sum(-1) >= 2
    rows = [free, card, valid, free[..., None] & multi, free[..., None] & tile.any(-1),
            card & gather(multi, (b['actions'][..., 0]-1).clamp(0, 3)), play & (opt.sum(-1) >= 2)]
    if ppg:
        rows.extend((valid & b['wdl_valid'], valid & b['delta_valid'], valid[..., None] & b['spatial_valid']))
        if 'belief_valid' in b:
            rows.append(valid & b['belief_valid'])
    return counts(*rows)


def joint_surrogate(delta, adv, clip_ratio=.2):
    ratio = delta.clamp(-15., 15.).exp()
    return -torch.minimum(ratio*adv, ratio.clamp(1.-clip_ratio, 1.+clip_ratio)*adv)


def policy_stats(lp, b, opt, n):
    _, free, _, card = masks(b, opt)
    diff = selected(lp, b['actions'])-b['old_logp'].detach()
    a, t = torch.where(free, diff[..., 0], 0.), torch.where(card, diff[..., 1], 0.)
    joint = a+t
    k3 = torch.stack([mean(d.expm1()-d, m, den) for d, m, den in
                      ((joint, free, n[FREE]), (a, free, n[FREE]), (t, card, n[CARD]))])
    return joint, k3.detach()


def exact_kl(anchor, current):
    anchor = anchor.detach()
    delta = current-anchor
    return (anchor.exp()*(delta.expm1()-delta)).sum(-1)


def emagnet_fwd(anchor, lp, free, count):
    act = exact_kl(anchor[0], lp[0])
    tile = exact_kl(anchor[1], lp[1])
    return mean(act+(anchor[0][..., 1:5].detach().exp()*tile).sum(-1), free, count)


def tile_weights(lp, opt, tile):
    return lp[..., 1:5].detach().exp()*(opt[..., :4] & tile.any(-1))


def z_loss(out, weights, free, count):
    return mean(out.zloss_act, free, count)+mean((weights*out.zloss_tile).sum(-1), free, count)


def entropy(lp, legal):
    x = lp.masked_fill(~legal, 0.)
    return -(x.exp()*x).sum(-1)/legal.sum(-1).clamp_min(2).float().log()


def chain_card_entropy(raw, opt, weights, free, count):
    """Same capped scores as the policy, but no gradient via WAIT/ability centering."""
    raw = torch.cat((raw[...,:1].detach(),raw[...,1:5],raw[...,5:].detach()),-1)
    mask = torch.cat((torch.ones_like(opt[...,:1]),opt),-1)
    act,_ = centered_soft_cap(raw,mask,ApexConfig.cap_act,penalty=False)
    cards = opt[...,:4]
    h = entropy(_logp(act[...,1:5],cards),cards)
    return mean(weights.sum(-1)*h*(cards.sum(-1)>=2),free,count)


@torch.no_grad()
def ev_sums(logits, targets, mask):
    centers = -1.5+.06*torch.arange(51, dtype=torch.float32, device=logits.device)
    pred = (logits.float().softmax(-1)*centers).sum(-1)
    y = torch.where(mask, targets, 0.)
    error = torch.where(mask, pred-y, 0.)
    return torch.stack((mask.float().sum(), y.sum(), y.square().sum(), error.sum(), error.square().sum()))


def ppo_loss(out, b, n, beta_prior, beta_tile, *, ema=None, alpha=0., clip_ratio=.2,
             full_elixir_leak_weight=.06, full_elixir_threshold=9.5, mana_play_probs=MANA_PLAY_PROBS,
             ppo_value_weight=.08, ppo_z_weight=.001, gate_entropy_beta=0., opt_entropy_beta=0.,
             use_opt_entropy=None, opt_entropy_mode='legacy'):
    opt, tile = legal_masks(b['packed'])
    valid, free, play, card = masks(b, opt)
    lp = logps(out, opt, tile)
    delta, k3 = policy_stats(lp, b, opt, n)
    adv = torch.where(free, b['adv'].detach(), 0.)
    pg = mean(joint_surrogate(delta, adv, clip_ratio), free, n[FREE])
    prior = leak = pg.new_zeros(())
    # Captured scalars vary on replay. A disabled schedule always passes a Python zero.
    if isinstance(beta_prior, torch.Tensor) or beta_prior:
        q, hq = mana_prior_7way(b['packed'], opt, mana_play_probs)
        prior = mean((-(q*lp[0]).sum(-1)-hq).clamp_min(0.), free, n[FREE])
    if full_elixir_leak_weight:
        leak = mean(full_mana_leak_kl(lp[0], b['packed'], opt, full_elixir_threshold, mana_play_probs),
                    free, n[FREE])
    w = tile_weights(lp[0], opt, tile)
    ht = entropy(lp[1], tile)
    multi = tile.sum(-1) >= 2
    chain = mean((w*ht*multi).sum(-1), free, n[FREE])
    z = z_loss(out, w, free, n[FREE]) if ppo_z_weight else pg.new_zeros(())
    if ppo_value_weight:
        value = mean(cross_entropy(out.aux_val[..., :51], hl_targets(torch.where(valid, b['g'], 0.))),
                     valid, n[VALID])
    else:
        value = pg.new_zeros(())
    loss = (pg + beta_prior*prior + full_elixir_leak_weight*leak - beta_tile*chain
            + ppo_z_weight*z + ppo_value_weight*value)
    terms = dict(pg=pg, prior=prior, leak=leak, tile_entropy=chain, z=z, value=value)
    # Average over all free decisions, independent of the sampled WAIT/ACT outcome.
    if gate_entropy_beta:
        gate_lp = torch.stack((lp[0][..., 0], lp[0][..., 1:].logsumexp(-1)), -1)
        gate_h = -(gate_lp.exp()*gate_lp).sum(-1)/math.log(2.)
        loss = loss-gate_entropy_beta*mean(gate_h, free, n[FREE])
    # Scheduled coefficients are graph input tensors. Only inspect the static switch.
    if use_opt_entropy is None:
        use_opt_entropy = isinstance(opt_entropy_beta,torch.Tensor) or bool(opt_entropy_beta)
    if opt_entropy_mode == 'chain_card':
        terms['chain_card_entropy'] = chain_card_entropy(out.act_raw,opt,w,free,n[FREE])
        if use_opt_entropy:
            loss = loss-opt_entropy_beta*terms['chain_card_entropy']
    elif use_opt_entropy:
        opt_h = entropy(_logp(out.act[..., 1:], opt), opt)
        loss = loss-opt_entropy_beta*mean(opt_h, free, n[FREE])
    if ema is not None:
        terms['magnet'] = emagnet_fwd(ema, lp, free, n[FREE])
        loss = loss+alpha*terms['magnet']
    with torch.no_grad():
        wait = lp[0][..., 0].exp().clamp(1.e-7, 1.-1.e-7)
        gate = -(wait*wait.log()+(1-wait)*(1-wait).log())/math.log(2.)
        options = entropy(_logp(lp[0][..., 1:], opt), opt)
        hand = (b['actions'][..., 0]-1).clamp(0, 3)
        if ppo_value_weight:
            terms['ev_sums'] = ev_sums(out.aux_val[..., :51], b['g'], valid)
        terms.update(
                     h_gate=mean(gate, free, n[FREE]),
                     h_opt=mean(options, play & (opt.sum(-1) >= 2), n[MULTI_OPT]),
                     h_tile=mean(ht, free[..., None] & multi, n[MULTI_TILE]),
                     h_chosen=mean(gather(ht, hand), card & gather(multi, hand), n[CHOSEN_MULTI]))
    return loss, dict(terms, k3=k3)


def critic_counts(b):
    lm = b['valid']
    sm, wm, rep = lm & b['short_valid'], lm & b['wdl_valid'], b['is_replay']
    return counts(lm, sm, wm, lm & ~rep, lm & rep, wm & ~rep, wm & rep)


def critic_loss(out, b, n, *, critic_long_weight=1., critic_short_weight=.4, critic_wdl_weight=.3):
    lm = b['valid']
    sm, wm, rep = lm & b['short_valid'], lm & b['wdl_valid'], b['is_replay']
    yl = hl_targets(torch.where(lm, b['y'], 0.))
    ys = hl_targets(torch.where(sm, b['gs'], 0.))
    cl = cross_entropy(out.long_51, yl)
    cw = cross_entropy(out.wdl, torch.where(wm, b['wdl'], 0))
    long = mean(cl, lm, n[0])
    short = mean(cross_entropy(out.short_51, ys), sm, n[1])
    wdl = mean(cw, wm, n[2])
    loss = critic_long_weight*long + critic_short_weight*short + critic_wdl_weight*wdl
    return loss, dict(long=long, short=short, wdl=wdl,
        ev_sums=ev_sums(out.long_51, b['y'], lm & ~rep),
        online_long=mean(cl, lm & ~rep, n[3]), replay_long=mean(cl, lm & rep, n[4]),
        online_wdl=mean(cw, wm & ~rep, n[5]), replay_wdl=mean(cw, wm & rep, n[6]))
