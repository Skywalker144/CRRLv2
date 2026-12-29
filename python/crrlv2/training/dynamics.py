"""Short public-board forecasts on interleaved self-play trajectories."""
import numpy as np
import torch

from ..env.schema import OPENING_TICKS
from ..models.apex_deploy import _xy
from ..models.spatial import splat_weights


HORIZONS = (2, 4, 5)
PAIR_LIMIT = 8


def horizons(batch, seed):
    """Choose up to eight origins per seat/chunk, including forced waits.

    Collector time alternates banks. An example uses the preceding observation
    for the motion baseline and cannot cross any reset, fault or terminal.
    """
    length = batch.sequences.length
    chips, ticks, rows = batch.learner_valid.shape
    envs = batch.dones.shape[-1]

    def chunks(x):
        return x.reshape(chips, -1, length, 2, rows).transpose(2, 4).reshape(-1, length)

    done = chunks(torch.cat((batch.dones, batch.dones[..., :rows-envs]), -1))
    reset = chunks(batch.sequences.reset_before)
    tick = chunks(batch.packed[:, :, :rows, 177])
    valid = chunks(batch.learner_valid) & (tick >= OPENING_TICKS)
    broken = (~valid[:, :-1] | ~valid[:, 1:] | done[:, :-1] | reset[:, 1:] |
              (tick[:, 1:] != tick[:, :-1] + 5))
    segment = torch.cat((torch.zeros_like(broken[:, :1]), broken.cumsum(1)), 1)
    # Separate the random stream from PPO shuffles, replay and rollout.
    gen = torch.Generator(device=tick.device)
    gen.manual_seed(int(seed.generate_state(1, dtype=np.uint64)[0]))
    choice = torch.randint(3, tick.shape, device=tick.device, generator=gen)
    k = torch.where(choice == 0, 2, choice + 3)
    pos = torch.arange(length, device=tick.device)
    end = pos + k
    # Same set of candidate origins for all three horizons.
    ok = ((pos >= 1) & (pos + max(HORIZONS) < length) & valid &
          (segment[:, (pos-1).clamp_min(0)] == segment.gather(1, end.clamp_max(length-1))))
    rank = torch.rand(tick.shape, device=tick.device, generator=gen).masked_fill(~ok, -1.)
    keep = rank.topk(PAIR_LIMIT, 1).indices
    chosen = torch.zeros_like(k).scatter_(1, keep, k.masked_fill(~ok, 0).gather(1, keep))
    return chosen.view(chips, -1, rows, 2, length).transpose(2, 4).reshape(chips, ticks, rows)


@torch.no_grad()
def board(packed):
    """Render public V4 entity groups in seat coordinates, without row matching.

    Each side has unit, projectile, area and HP mass, plus a fixed four-channel
    code for the visible token type. No queue, hand, click or critic fields.
    """
    u = packed.view(torch.int32)
    tokens = u[:, 40:88]
    weights = splat_weights(*_xy(u[:, 192:240], (tokens & 65536) != 0))
    dyn = u[:, 384+40*32:3200].view(torch.bfloat16).reshape(-1, 48, 64)
    # Deterministic type code, independent of the trainable card embeddings.
    ids = (tokens & 65535).float()
    code = .5 * torch.stack((ids.sin(), ids.cos(), (ids * .1).sin(), (ids * .1).cos()), -1)
    x = torch.cat((dyn[..., 9:12].float(), dyn[..., 5:6].float(), code), -1)
    own = dyn[..., :1].float()
    values = torch.cat((own * x, (1 - own) * x), -1)
    return torch.bmm(weights, values).reshape(-1, 32, 18, 16)


def losses(actor, features, b, count):
    length = b['reset_before'].shape[1]
    k, row = b['dynamics_horizon'].view(-1, length).topk(PAIR_LIMIT, 1)
    start = (row + torch.arange(len(row), device=row.device)[:, None] * length).flatten()
    k = k.flatten()
    active = k > 0
    # Padded entries stay at the same position even at the start of a chunk.
    pred = actor.aux['dynamics'](features, start, k)
    indices = torch.cat((start-active.long(), start, start+k))
    prev, now, future = board(b['packed'].index_select(0, indices)).chunk(3)
    target = future - now

    def error(x):
        # Sum over space (avoid diluting sparse motion), average over channels.
        return x.square().sum((1, 2, 3)) / x.shape[-1]

    def mean(x):
        return x.masked_fill(~active, 0.).sum() / count.detach().clamp_min(1.)

    delta = error(pred - target)
    copy = error(target)
    motion = error((now - prev) * k[:, None, None, None] - target)
    terms = dict(dynamics=mean(delta), dynamics_copy=mean(copy), dynamics_linear=mean(motion))
    for h in HORIZONS:
        mask = k == h
        terms[f'dyn_count_{h}'] = mask.float().sum()
        terms[f'dyn_sse_{h}'] = delta.detach().masked_fill(~mask, 0.).sum()
        terms[f'dyn_copy_{h}'] = copy.masked_fill(~mask, 0.).sum()
    return terms
