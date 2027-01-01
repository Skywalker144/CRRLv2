"""Single joint PPO. All denominators refer to the complete macro step."""
import math

import torch

from ..models.distribution import cross_entropy, histogram_gaussian, hl_targets
from ..policy import ACTION_CAP, legal_masks
from torch.nn import functional as F
from ..policy import centered_soft_cap

KL_LIMITS = (.025, .025, .090)
MANA_PLAY_PROBS = (.025, .04, .08, .25, .65)
FREE, CARD, VALID, MULTI_TILE, LEGAL_CARDS, CHOSEN_MULTI, MULTI_OPT = range(7)
BELIEF, CYCLE, MULTI_CARD, SELF_CYCLE, IDM, DYNAMICS = 7, 8, 9, 10, 11, 12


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


def actor_masks(b):
    return legal_masks(b['packed'], b.get('action_flags'))


def actor_counts(b):
    opt, tile = actor_masks(b)
    valid, free, play, card = masks(b, opt)
    multi = tile.sum(-1) >= 2
    rows = [free, card, valid, free[..., None] & multi, free[..., None] & tile.any(-1),
            card & gather(multi, (b['actions'][..., 0]-1).clamp(0, 3)), play & (opt.sum(-1) >= 2)]
    belief = valid & b.get('belief_valid',False)
    cycle = belief[...,None] & (b['opp_cycle'] >= 0) if 'opp_cycle' in b else belief
    rows.extend((belief, cycle, free & (opt[..., :4].sum(-1) >= 2)))
    if 'self_cycle' in b:
        rows.append(valid & (b['self_cycle'] >= 0))
    if 'idm_horizon' in b:
        if 'self_cycle' not in b:
            rows.append(torch.zeros_like(valid))
        rows.append(b['idm_horizon'] > 0)
    if 'dynamics_horizon' in b:
        while len(rows) < DYNAMICS:
            rows.append(torch.zeros_like(valid))
        rows.append(b['dynamics_horizon'] > 0)
    return counts(*rows)


def joint_surrogate(delta, adv, clip_ratio=.2, log_ratio_limit=15.):
    ratio = delta.clamp(-log_ratio_limit, log_ratio_limit).exp()
    return -torch.minimum(ratio*adv, ratio.clamp(1.-clip_ratio, 1.+clip_ratio)*adv)


def policy_stats(lp, b, opt, n):
    _, free, _, card = masks(b, opt)
    diff = selected(lp, b['actions'])-b['old_logp'].detach()
    a, t = torch.where(free, diff[..., 0], 0.), torch.where(card, diff[..., 1], 0.)
    joint = a+t
    k3 = torch.stack([mean(d.expm1()-d, m, den) for d, m, den in
                      ((joint, free, n[FREE]), (a.detach(), free, n[FREE]), (t.detach(), card, n[CARD]))])
    return joint, k3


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


def conditional_card_logp(raw, opt):
    """Same capped scores as the policy, but no gradient via WAIT/ability centering."""
    raw = torch.cat((raw[...,:1].detach(),raw[...,1:5],raw[...,5:].detach()),-1)
    mask = torch.cat((torch.ones_like(opt[...,:1]),opt),-1)
    act,_ = centered_soft_cap(raw,mask,ACTION_CAP,penalty=False)
    return _logp(act[...,1:5], opt[...,:4])


def uniform_card_kl(logp, cards):
    """KL(U_legal || conditional cards) / log(k), zero for k < 2."""
    k = cards.sum(-1).float().clamp_min(2)
    cross = -logp.masked_fill(~cards, 0.).sum(-1) / k
    return ((cross - k.log()) / k.log()).clamp_min(0.)


@torch.no_grad()
def ev_sums(logits, targets, mask):
    centers = -1.5+.06*torch.arange(51, dtype=torch.float32, device=logits.device)
    pred = (logits.float().softmax(-1)*centers).sum(-1)
    y = torch.where(mask, targets, 0.)
    error = torch.where(mask, pred-y, 0.)
    return torch.stack((mask.float().sum(), y.sum(), y.square().sum(), error.sum(), error.square().sum()))


def ppo_loss(out, b, n, beta_prior, beta_tile, *, ema=None, alpha=0., slow_ema=None, slow_alpha=0., beta_kl=None,
             clip_ratio=.2, ppo_log_ratio_limit=15.,
             full_elixir_leak_weight=0., full_elixir_threshold=9.5, elixir_play_probs=MANA_PLAY_PROBS,
             ppo_z_weight=.001, wait_entropy_weight=0., card_entropy_weight=0., card_uniform_kl_weight=.002):
    opt, tile = actor_masks(b)
    valid, free, play, card = masks(b, opt)
    lp = logps(out, opt, tile)
    delta, k3 = policy_stats(lp, b, opt, n)
    adv = torch.where(free, b['adv'].detach(), 0.)
    pg = mean(joint_surrogate(delta, adv, clip_ratio, ppo_log_ratio_limit), free, n[FREE])
    prior = leak = pg.new_zeros(())
    # Captured scalars vary on replay. A disabled schedule always passes a Python zero.
    if isinstance(beta_prior, torch.Tensor) or beta_prior:
        q, hq = mana_prior_7way(b['packed'], opt, elixir_play_probs)
        prior = mean((-(q*lp[0]).sum(-1)-hq).clamp_min(0.), free, n[FREE])
    if full_elixir_leak_weight:
        leak = mean(full_mana_leak_kl(lp[0], b['packed'], opt, full_elixir_threshold, elixir_play_probs),
                    free, n[FREE])
    w = tile_weights(lp[0], opt, tile)
    ht = entropy(lp[1], tile)
    multi = tile.sum(-1) >= 2
    chain = mean((w*ht*multi).sum(-1), free, n[FREE])
    z = z_loss(out, w, free, n[FREE]) if ppo_z_weight else pg.new_zeros(())
    loss = pg + beta_prior*prior + full_elixir_leak_weight*leak - beta_tile*chain + ppo_z_weight*z
    terms = dict(pg=pg, prior=prior, leak=leak, tile_entropy=chain, z=z)
    if wait_entropy_weight:
        gate_lp = torch.stack((lp[0][..., 0], lp[0][..., 1:].logsumexp(-1)), -1)
        gate_h = -(gate_lp.exp()*gate_lp).sum(-1)/math.log(2.)
        loss = loss-wait_entropy_weight*mean(gate_h, free, n[FREE])
    use_entropy = isinstance(card_entropy_weight, torch.Tensor) or card_entropy_weight
    use_kl = isinstance(card_uniform_kl_weight, torch.Tensor) or card_uniform_kl_weight
    if use_entropy or use_kl:
        cards = opt[..., :4]
        conditional = conditional_card_logp(out.act_raw, opt)
        mass = w.sum(-1) * (cards.sum(-1) >= 2)
        if use_entropy:
            terms['chain_card_entropy'] = mean(mass*entropy(conditional, cards), free, n[FREE])
            loss = loss - card_entropy_weight*terms['chain_card_entropy']
        if use_kl:
            terms['weighted_card_uniform_kl'] = mean(mass*uniform_card_kl(conditional, cards), free, n[FREE])
            loss = loss + card_uniform_kl_weight*terms['weighted_card_uniform_kl']
    if ema is not None:
        terms['magnet'] = emagnet_fwd(ema, lp, free, n[FREE])
        loss = loss+alpha*terms['magnet']
    if slow_ema is not None:
        terms['slow_magnet'] = emagnet_fwd(slow_ema, lp, free, n[FREE])
        loss = loss + slow_alpha * terms['slow_magnet']
    if beta_kl is not None:
        terms['old_policy_kl'] = k3[0]
        loss = loss + beta_kl * k3[0]
    with torch.no_grad():
        wait = lp[0][..., 0].exp().clamp(1.e-7, 1.-1.e-7)
        gate = -(wait*wait.log()+(1-wait)*(1-wait).log())/math.log(2.)
        options = entropy(_logp(lp[0][..., 1:], opt), opt)
        hand = (b['actions'][..., 0]-1).clamp(0, 3)
        # Conditional entropy is a diagnostic. The loss also weights by play probability.
        cards = opt[..., :4]
        card_entropy = entropy(_logp(lp[0][..., 1:5], cards), cards)
        ratio = delta.clamp(-ppo_log_ratio_limit, ppo_log_ratio_limit).exp()
        # K3 on sampled cards, split by the observed base ID and cost. Fixed
        # shapes avoid a GPU sync or atomics during deterministic graph capture.
        word = 384 + 32 * (hand.long()+1)
        ids = ((gather(b['packed'], word+11) << 16).view(torch.float32)*256).long()
        cost = ((gather(b['packed'], word) << 16).view(torch.float32)*10).round().long()
        groups = torch.cat((ids[...,None] == torch.arange(1,125,device=ids.device),
                            cost[...,None] == torch.arange(0,11,device=ids.device)), -1)
        groups = groups & card[...,None]
        tile_delta = selected(lp, b['actions'])[...,1]-b['old_logp'][...,1]
        clipped = (ratio - 1).abs() > clip_ratio
        tile_ratio = tile_delta.clamp(-ppo_log_ratio_limit, ppo_log_ratio_limit).exp()
        wait_choice = free & ~play
        terms['clip_counts'] = counts(wait_choice, clipped & wait_choice, clipped & card,
                                      ((tile_ratio - 1).abs() > clip_ratio) & card)
        terms['card_kl_sums'] = torch.stack((groups.float().sum(0),
            torch.where(groups,(tile_delta.expm1()-tile_delta)[...,None],0.).sum(0)))
        terms.update(clip_fraction=mean(clipped.float(), free, n[FREE]),
                     card_entropy=mean(card_entropy, free & (cards.sum(-1)>=2), n[MULTI_CARD]),
                     h_gate=mean(gate, free, n[FREE]),
                     h_opt=mean(options, play & (opt.sum(-1) >= 2), n[MULTI_OPT]),
                     h_tile=mean(ht, free[..., None] & multi, n[MULTI_TILE]),
                     h_chosen=mean(gather(ht, hand), card & gather(multi, hand), n[CHOSEN_MULTI]))
    return loss, dict(terms, k3=k3.detach())


def elixir_targets(elixir, sigma=.35):
    return histogram_gaussian(elixir,bins=21,first=0.,step=.5,sigma=sigma)


def auxiliary_losses(out, b, n, *, sigma=.35, pos_weight=1.):
    """PPO and PPG share masks, targets and complete-macro denominators."""
    terms = {}
    valid = b['valid']
    if out.value_logits is not None:
        g = torch.where(valid,b['g'],0.)
        terms['value'] = mean(cross_entropy(out.value_logits,hl_targets(g)),valid,n[VALID])
        terms['ev_sums'] = ev_sums(out.value_logits,g,valid)
    if out.self_cycle_logits is not None:
        y = b['self_cycle'].long()
        active = valid & (y >= 0)
        z = out.self_cycle_logits
        terms['self_cycle'] = mean(cross_entropy(z, y.clamp_min(0)), active, n[SELF_CYCLE])
        terms['self_cycle_accuracy'] = mean((z.argmax(-1) == y).float(), active, n[SELF_CYCLE])
    mask = valid & b.get('belief_valid',False)
    if out.opp_deck_logits is not None:
        z = out.opp_deck_logits.float()
        y = b['opp_deck'].float()
        loss = y*pos_weight*F.softplus(-z)+(1-y)*F.softplus(z)
        terms['opp_deck'] = mean(loss.sum(-1)/8.,mask,n[BELIEF])
        with torch.no_grad():
            hits = y.gather(-1,z.topk(8,dim=-1).indices).sum(-1)
            terms['deck_recall'] = mean(hits/8.,mask,n[BELIEF])
    if out.opp_cycle_logits is not None:
        y = b['opp_cycle'].long()
        active = mask[...,None] & (y >= 0)
        z = out.opp_cycle_logits
        terms['opp_cycle'] = mean(cross_entropy(z,y.clamp_min(0)),active,n[CYCLE])
        terms['cycle_accuracy'] = mean((z.argmax(-1)==y).float(),active,n[CYCLE])
    if out.opp_elixir_logits is not None:
        y = torch.where(mask,b['opp_elixir'],0.)
        z = out.opp_elixir_logits.float()
        terms['opp_elixir'] = mean(cross_entropy(z,elixir_targets(y,sigma)),mask,n[BELIEF])
        with torch.no_grad():
            pred = (z.softmax(-1)*torch.arange(21,device=y.device)*.5).sum(-1)
            terms['elixir_mae'] = mean((pred-y).abs(),mask,n[BELIEF])
    return terms


def critic_counts(b):
    valid, rep = b['valid'], b['is_replay']
    known = valid & rep & b['win_loss_valid']
    return counts(valid,known,valid & ~rep,valid & rep)


def critic_loss(out,b,n,*,critic_main_weight=1.,critic_win_loss_weight=.3,critic_win_loss_floor=.025):
    valid, rep = b['valid'], b['is_replay']
    known = valid & rep & b['win_loss_valid']
    z = out.value_main_51
    ce = cross_entropy(z,hl_targets(torch.where(valid,b['y'],0.)))
    wl = F.binary_cross_entropy_with_logits(out.win_loss[...,0].float(),
            torch.where(known,b['win_loss'],0.).float(),reduction='none')
    main = mean(ce,valid,n[0])
    score = mean(wl,known,torch.maximum(n[1],critic_win_loss_floor*n[0]))
    with torch.no_grad():
        p = out.win_loss[...,0].float().sigmoid()
        errors = (p-b['win_loss'].float()).square()
        brier = mean(errors,known,n[1])
    return critic_main_weight*main + critic_win_loss_weight*score, dict(
        replay_brier=brier, main=main,win_loss=score,ev_sums=ev_sums(z,b['y'],valid & ~rep),
        online_main=mean(ce,valid & ~rep,n[2]),replay_main=mean(ce,valid & rep,n[3]),
        replay_win_loss=mean(wl,known,n[1]))
