"""Experimental policy boundary for canonical BoardFrames. All outputs are player-oriented."""
import math

import torch

from .models.symmetry import mirror_tiles
from .policy import ACTION_CAP, TILE_CAP, Policy, centered_soft_cap


def average_reflections(logits, mask, even, symmetric):
    """Mix only genuinely symmetric histories at temperature one."""
    tie = symmetric[:, None, None]
    torch._assert_async((~tie | (mirror_tiles(mask, even) == mask)).all(),
                        'Asymmetric legality in symmetric history')
    mixture = torch.logaddexp(logits, mirror_tiles(logits, even)) - math.log(2.)
    return torch.where(tie, mixture, logits).masked_fill(~mask, -1e9)


def board_distribution(output, obs, *, penalty=True):
    """Return the temperature-one distribution as flattened, masked logits."""
    raw = output.flatten_time()
    mask = obs.tile_mask()
    skill = obs.skills & obs.valid[:, 10:12] & obs.valid[:, :8].any(1, keepdim=True)
    options = torch.cat((torch.ones_like(skill[:, :1]), mask.any(-1), skill), -1)
    act, za = centered_soft_cap(raw.action_logits.float(), options, ACTION_CAP, penalty=penalty)
    z, zt = centered_soft_cap(raw.tile_logits.float(), mask, TILE_CAP, even=obs.even,
                              zloss_thresh=6.5, penalty=penalty)
    flip = obs.direction[:, None, None] < 0
    physical = torch.where(flip, mirror_tiles(z, obs.even), z)
    legal = torch.where(flip, mirror_tiles(mask, obs.even), mask)
    tile = average_reflections(physical, legal, obs.even, obs.direction == 0)
    return Policy(act, tile, raw.action_logits, za, zt, raw.value_logits, raw.opp_deck_logits,
                  raw.opp_cycle_logits, raw.opp_elixir_logits, raw.self_cycle_logits)
