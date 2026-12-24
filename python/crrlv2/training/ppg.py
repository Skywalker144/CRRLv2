"""Auxiliary phase with frozen post-PPO log-probabilities."""
import torch
from .ppo import (FREE, LEGAL_CARDS, counts, exact_kl,
                  legal_masks, logps, mean, tile_weights, z_loss)

KL_LIMITS = (.020, .050)


def ppg_kl_sums(anchor, lp, opt, tile, valid):
    free = valid & opt.any(-1)
    cards = free[..., None] & tile.any(-1)
    values = [torch.where(m, exact_kl(a, b), 0.).sum()
              for a, b, m in zip(anchor, lp, (free, cards))]
    return torch.stack(values), counts(free, cards)


def ppg_loss(out,b,n,anchor,*,ppg_action_kl_weight=1.,ppg_tile_kl_weight=.5,ppg_z_weight=.001):
    opt, tile = legal_masks(b['packed'])
    valid = b['valid']
    free = valid & opt.any(-1)
    lp = logps(out, opt, tile)
    sums, _ = ppg_kl_sums(anchor, lp, opt, tile, valid)
    kd = (ppg_action_kl_weight*sums[0]/n[FREE].clamp_min(1.)
          + ppg_tile_kl_weight*sums[1]/n[LEGAL_CARDS].clamp_min(1.))
    z = z_loss(out,tile_weights(anchor[0],opt,tile),free,n[FREE]) if ppg_z_weight else kd.new_zeros(())
    return kd+ppg_z_weight*z, dict(kd=kd,z=z)
