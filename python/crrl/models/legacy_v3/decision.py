"""Legacy v3 dual anchors and the V4 option comparison, adapted from ../apex.py.
CR-Kata-v2 (MIT), copyright (c) 2026 chen-006. See THIRD_PARTY_NOTICES.md.
"""
import math

import torch
from torch.nn import functional as F

from ..primitives import even_pool_2d, rms, sym_sum_576


def _evidence(scores, mask, spell):
    raw = scores.detach()
    masked = raw.masked_fill(~mask, -1.e9)
    count = sym_sum_576(mask.float()).clamp_min(1.)
    has = mask.any(-1)
    peak = torch.where(has, masked.amax(-1), 0.)
    shifted = (masked - peak[..., None]).masked_fill(~mask, -1.e9)
    log_z = sym_sum_576(shifted.exp()).clamp_min(1.e-8).log()
    logp = (shifted - log_z[..., None]).masked_fill(~mask, 0)
    prob = logp.exp() * mask
    mean = sym_sum_576(raw.masked_fill(~mask, 0.)) / count
    entropy = -sym_sum_576(prob * logp) / count.clamp_min(2.).log()
    stats = torch.stack(((peak / 8).clamp(-2, 2),
                         ((peak + log_z - count.log()) / 8).clamp(-2, 2),
                         (mean / 8).clamp(-2, 2), entropy.clamp(0, 1)), -1)
    stats = stats.masked_fill(~has[..., None], 0)
    return prob, torch.cat((stats * ~spell[..., None], stats * spell[..., None]), -1)


def placement(fine, g, hands, even, mask, spell, p, lin):
    odd = rms(F.silu(lin(fine, '4_heads/odd')))
    corner = rms(F.silu(lin(even_pool_2d(fine), '4_heads/even')))
    anchors = torch.stack((odd, corner), 1).flatten(2, 3)
    home = p['4_heads/home_half']
    home = torch.cat((home, home.flip(1)), 1)[None, ..., None]
    bias = torch.stack((home, even_pool_2d(home)), 1).flatten(2, 4)
    q = lin(rms(hands + lin(g, '4_heads/global')[:, None]), '4_heads/query')
    both = (q @ anchors.flatten(1, 2).transpose(1, 2)).unflatten(-1, (2, 576)) * .25
    both = both + bias[:, None]
    scores = torch.where(even[..., None], both[:, :, 1], both[:, :, 0])
    scores = scores.masked_fill(~mask.any(-1, keepdim=True), 0)
    prob, stats = _evidence(scores, mask, spell)
    uniform = mask.float() / mask.sum(-1, keepdim=True).clamp_min(1)
    weights = torch.stack((prob, prob - uniform), 2)
    phase = even[..., None, None]
    weights = torch.cat((weights.masked_fill(phase, 0), weights.masked_fill(~phase, 0)), -1)
    evidence = weights.flatten(1, 2) @ anchors.flatten(1, 2).tanh()
    cards = hands + lin(evidence.unflatten(1, (4, 2)).flatten(2), '4_heads/opt_u_proj')
    return scores, cards + lin(stats, '4_heads/opt_tval_proj')


def actions(g, cards, skills, f, held, avail, p, lin):
    options = torch.cat((cards, skills), 1)
    count = avail.sum(1, keepdim=True).float().clamp_min(1)
    mean = (options * avail[..., None]).sum(1) / count
    maximum = options.masked_fill(~avail[..., None], -1.e4).amax(1)
    maximum = maximum.masked_fill(~avail.any(1, keepdim=True), 0)
    world, hand = f[:, 0], f[:, 1:5]
    playable = avail[:, :4]
    costs = hand[..., 0]
    low = costs.masked_fill(~playable, 1).amin(1).masked_fill(~playable.any(1), 0)
    high = costs.masked_fill(~held, 0).amax(1)
    short = held & (hand[..., 4] > 0)
    deficit = hand[..., 4].masked_fill(~short, 1).amin(1).masked_fill(~short.any(1), 0)
    extra = torch.stack((low, high, short.any(1).float(), deficit,
                         avail.sum(1).float().log1p() / math.log(6.)), -1)
    econ = torch.cat((world[:, 4:7], world[:, 1:4], world[:, 8:9], world[:, 11:12],
                      f.new_zeros(len(f), 7), extra), 1)
    wait = F.silu(lin(torch.cat((g, mean, maximum), -1), '4_heads/wait_w1')
                  + lin(econ, '4_heads/econ_proj'))
    wait = rms(g + .5 * lin(wait, '4_heads/wait_w2'))
    rows = torch.cat((wait[:, None], options), 1)
    valid = F.pad(avail, (1, 0), value=True)
    center = (rows * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None]
    rows = rms(rows + F.silu(lin(torch.cat((rows, rows - center), -1), '4_heads/act_compare')))
    logits = lin(rows, '4_heads/act_out').squeeze(-1)
    return torch.cat((logits[:, :1] + p['4_heads/wait_bias'], logits[:, 1:]), 1)
