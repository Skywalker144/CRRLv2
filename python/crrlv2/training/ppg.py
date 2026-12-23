"""Auxiliary phase with frozen post-PPO log-probabilities."""
import torch
from torch.nn import functional as F

from ..models.distribution import cross_entropy, hl_targets
from .ppo import (BELIEF, DELTA, FREE, LEGAL_CARDS, SPATIAL, VALID, WDL, counts, exact_kl,
                  legal_masks, logps, mean, tile_weights, z_loss)

KL_LIMITS = (.020, .050)


def ppg_kl_sums(anchor, lp, opt, tile, valid):
    free = valid & opt.any(-1)
    cards = free[..., None] & tile.any(-1)
    values = [torch.where(m, exact_kl(a, b), 0.).sum()
              for a, b, m in zip(anchor, lp, (free, cards))]
    return torch.stack(values), counts(free, cards)


def bce(z, y, weight):
    y = y.detach().float()
    return weight*y*F.softplus(-z)+(1-y)*F.softplus(z)


def ppg_loss(out, b, n, anchor, *, aux_mode='legacy', ppg_value_weight=1.,
             ppg_action_kl_weight=1., ppg_tile_kl_weight=.5, ppg_z_weight=.001,
             ppg_wdl_weight=.25, opp_hand_weight=.08, opp_elixir_weight=.04,
             delta_hp_weight=.04, spatial_weight=.20, hand_pos_weight=16., spatial_pos_weight=12.):
    opt, tile = legal_masks(b['packed'])
    valid = b['valid']
    free = valid & opt.any(-1)
    lp = logps(out, opt, tile)
    sums, _ = ppg_kl_sums(anchor, lp, opt, tile, valid)
    kd = (ppg_action_kl_weight*sums[0]/n[FREE].clamp_min(1.)
          + ppg_tile_kl_weight*sums[1]/n[LEGAL_CARDS].clamp_min(1.))
    val, bel = out.aux_val, out.aux_belief
    zero = kd.new_zeros(())
    long = zero
    if ppg_value_weight:
        long = mean(cross_entropy(val[..., :51], hl_targets(torch.where(valid, b['g'], 0.))),
                    valid, n[VALID])
    z = z_loss(out, tile_weights(anchor[0], opt, tile), free, n[FREE]) if ppg_z_weight else zero
    loss = kd + ppg_value_weight*long
    if aux_mode in ('spr_self','spr_both'):
        return loss + ppg_z_weight*z, dict(kd=kd, long=long, z=z)

    def categorical(logits, key, mask, index):
        return mean(cross_entropy(logits, torch.where(mask, b[key], 0)), mask, n[index])

    wdl = hand = elixir = delta = spatial = zero
    if ppg_wdl_weight:
        wdl = categorical(val[..., 51:54], 'wdl', valid & b['wdl_valid'], WDL)
    if aux_mode == 'legacy' and (opp_hand_weight or opp_elixir_weight):
        mask,index = (valid & b['belief_valid'],BELIEF) if 'belief_valid' in b else (valid,VALID)
        if opp_hand_weight:
            truth = torch.where(mask[..., None], b['opp_hand'], 0)
            hand = mean(bce(bel[..., :256], truth, hand_pos_weight).mean(-1), mask, n[index])
        if opp_elixir_weight:
            elixir = categorical(bel[..., 256:272], 'opp_elx', mask, index)
    if delta_hp_weight:
        delta = categorical(bel[..., 272:288], 'delta_hp', valid & b['delta_valid'], DELTA)
    if spatial_weight:
        sm = valid[..., None] & b['spatial_valid']
        truth = torch.where(sm[..., None, :, None], b['spatial'].unflatten(-1, (2, 4)), 0)
        cells = bce(out.aux_spatial.unflatten(-1, (2, 4)), truth, spatial_pos_weight).mean((-3, -1))
        spatial = mean(cells, sm, n[SPATIAL])
    loss = (loss + ppg_wdl_weight*wdl + opp_hand_weight*hand + opp_elixir_weight*elixir
            + delta_hp_weight*delta + spatial_weight*spatial + ppg_z_weight*z)
    return loss, dict(kd=kd, long=long, wdl=wdl, hand=hand, elixir=elixir,
                      delta=delta, spatial=spatial, z=z)
