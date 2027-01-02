"""Only policy boundary shared by rollout, training, evaluation and play."""
from dataclasses import dataclass

import torch
from .models.primitives import smooth_tanh

ACTION_CAP, TILE_CAP = 8., 10.


@dataclass
class Policy:
    act: torch.Tensor
    tile: torch.Tensor
    act_raw: torch.Tensor
    zloss_act: torch.Tensor | None
    zloss_tile: torch.Tensor | None
    value_logits: torch.Tensor | None
    opp_deck_logits: torch.Tensor | None
    opp_cycle_logits: torch.Tensor | None
    opp_elixir_logits: torch.Tensor | None
    self_cycle_logits: torch.Tensor | None


def clicked_hand(u, echo):
    """Match the last submitted intent to a still-visible hand slot, never a receipt."""
    slot, _, identity, _, _, _, submitted = echo.unbind(-1)
    hand = u[..., 1:5]
    same = (hand & 65535) == identity[..., None]
    slots = torch.arange(1, 5, device=u.device, dtype=slot.dtype)
    return ((slot[..., None] == slots) & same & ((hand & 65536) != 0)
            & (submitted.bool() & (identity != 0))[..., None])


def decision_flags(u, clicked):
    """Subtract only the previous click. Preserve skills, geometry and spell bits."""
    bits = 1 << torch.arange(4, device=u.device, dtype=torch.int32)
    return u[..., 176] & ~(clicked * bits).sum(-1, dtype=torch.int32)


def legal_masks(u, action_flags=None):
    shifts = torch.arange(32, dtype=torch.int32, device=u.device)
    word = u[..., 176] if action_flags is None else action_flags
    flags = ((word[..., None] >> shifts[:16]) & 1).bool()
    cells = ((u[..., 104:176, None] >> shifts) & 1).bool().unflatten(-2, (4, 18)).flatten(-2)
    i = torch.arange(576, device=u.device)
    playable = flags[..., :4] & ((u[..., 1:5] & 65536) != 0)
    tile = cells & playable[..., None] & (~flags[..., 8:12, None] | ((i >= 18) & (i % 18 != 0)))
    return torch.cat((tile.any(-1), flags[..., 4:6]), -1), tile


def centered_soft_cap(logits, legal, cap, *, zloss_thresh=6., penalty=True, even=None):
    def reduce(x):
        if even is None:
            return x.sum(-1)
        # Both footprint types must have the same reduction order after reflection.
        grid = x.unflatten(-1, (32, 18))
        rev = grid.flip(-1)
        mirror = torch.where(even[...,None,None], rev.roll(1,-1), rev)
        return .5 * (grid + mirror).sum((-1,-2))

    n = legal.sum(-1).clamp_min(1)
    x = logits.masked_fill(~legal, 0.)
    centered = (x - (reduce(x)/n)[..., None]).masked_fill(~legal, 0.)
    capped = (cap*smooth_tanh(centered/cap)).masked_fill(~legal, -1e9)
    loss = None
    if penalty:
        z = 20 * torch.relu(centered.abs()-zloss_thresh).square()
        loss = reduce(z)/n
    return capped, loss


def action_scores(raw, valid, *, penalty):
    if not getattr(raw, 'separate_gate', False):
        return centered_soft_cap(raw.action_logits, valid, ACTION_CAP, penalty=penalty)
    wait, options = raw.action_logits.float().split((1, 6), -1)
    can_act = valid[..., 1:].any(-1, keepdim=True)
    gate, zg = centered_soft_cap(torch.cat((wait, torch.zeros_like(wait)), -1),
                                torch.cat((valid[..., :1], can_act), -1), ACTION_CAP, penalty=penalty)
    scores, zo = centered_soft_cap(options, valid[..., 1:], ACTION_CAP, penalty=penalty)
    conditional = scores.log_softmax(-1).masked_fill(~valid[..., 1:], -1e9)
    act = torch.cat((gate[..., :1], gate[..., 1:] + conditional), -1)
    z = zg + gate.detach().softmax(-1)[..., 1] * zo if penalty else None
    return act, z


def distribution(raw, packed, *, penalty=True):
    opt, tiles = legal_masks(packed, getattr(raw, 'action_flags', None))
    valid = torch.cat((torch.ones_like(opt[..., :1]), opt), -1)
    act, za = action_scores(raw, valid, penalty=penalty)
    even = ((packed[...,176,None] >> torch.arange(8,12,device=packed.device)) & 1).bool()
    tile, zt = centered_soft_cap(raw.tile_logits, tiles, TILE_CAP, even=even,
                                 zloss_thresh=6.5, penalty=penalty)
    if getattr(raw, 'symmetric', None) is not None:
        from .board_policy import average_reflections
        tile = average_reflections(tile, tiles, even, raw.symmetric)
    return Policy(act, tile, raw.action_logits, za, zt, raw.value_logits, raw.opp_deck_logits,
                  raw.opp_cycle_logits, raw.opp_elixir_logits, raw.self_cycle_logits)
