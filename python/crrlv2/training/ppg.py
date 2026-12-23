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


def ppg_loss(out, b, n, anchor, *, actor_value_distill=True, aux_mode='legacy', legacy_belief_aux=True):
    opt, tile = legal_masks(b['packed'])
    valid = b['valid']
    free = valid & opt.any(-1)
    lp = logps(out, opt, tile)
    sums, _ = ppg_kl_sums(anchor, lp, opt, tile, valid)
    kd = sums[0]/n[FREE].clamp_min(1.)+.5*sums[1]/n[LEGAL_CARDS].clamp_min(1.)
    val, bel = out.aux_val, out.aux_belief
    if actor_value_distill:
        long = mean(cross_entropy(val[..., :51], hl_targets(torch.where(valid, b['g'], 0.))),
                    valid, n[VALID])
    else:
        long = kd.new_zeros(())
    if aux_mode in ('spr_self','spr_both'):
        z = z_loss(out, tile_weights(anchor[0], opt, tile), free, n[FREE])
        return kd+long+.001*z, dict(kd=kd,long=long,z=z)

    def categorical(logits, key, mask, index):
        return mean(cross_entropy(logits, torch.where(mask, b[key], 0)), mask, n[index])

    wdl = categorical(val[..., 51:54], 'wdl', valid & b['wdl_valid'], WDL)
    if aux_mode == 'legacy' and legacy_belief_aux:
        mask,index = (valid & b['belief_valid'],BELIEF) if 'belief_valid' in b else (valid,VALID)
        hand = mean(bce(bel[..., :256], torch.where(mask[..., None], b['opp_hand'], 0), 16.).mean(-1),
                    mask, n[index])
        elixir = categorical(bel[..., 256:272], 'opp_elx', mask, index)
    else:
        hand = elixir = kd.new_zeros(())
    delta = categorical(bel[..., 272:288], 'delta_hp', valid & b['delta_valid'], DELTA)
    sm = valid[..., None] & b['spatial_valid']
    truth = torch.where(sm[..., None, :, None], b['spatial'].unflatten(-1, (2, 4)), 0)
    cells = bce(out.aux_spatial.unflatten(-1, (2, 4)), truth, 12.).mean((-3, -1))
    spatial = mean(cells, sm, n[SPATIAL])
    z = z_loss(out, tile_weights(anchor[0], opt, tile), free, n[FREE])
    loss = kd+long+.25*wdl+.08*hand+.04*elixir+.04*delta+.20*spatial+.001*z
    return loss, dict(kd=kd, long=long, wdl=wdl, hand=hand, elixir=elixir,
                      delta=delta, spatial=spatial, z=z)
