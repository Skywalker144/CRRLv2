"""Sample within each learner's bank, episode and BPTT chunk, before shuffling."""
import numpy as np
import torch

from ..policy import legal_masks

HORIZONS = (8, 12, 16, 24)
PAIR_LIMIT = 16


def horizons(batch, seed):
    length = batch.sequences.length
    chips, ticks, rows = batch.learner_valid.shape
    envs = batch.accepted.size(2)

    def chunks(x):
        return x.view(chips, ticks//(2*length), length, 2, rows).transpose(2, 4).reshape(-1, length)

    def seats(x):
        return torch.cat((x, x[..., :rows-envs]), -1)

    accepted = torch.cat((batch.accepted[..., 0], batch.accepted[..., :rows-envs, 1]), -1)
    slot = batch.actions[..., 0]
    play = chunks(accepted & (slot >= 1) & (slot <= 4))
    valid = chunks(batch.learner_valid)
    done = chunks(seats(batch.dones))
    reset = chunks(batch.reset_before)
    # A terminal on the last row is fine: its observed board still belongs to
    # this game. A terminal on the first row or anywhere in between is not.
    broken = (~valid[:, :-1] | done[:, :-1] | reset[:, 1:]).long()
    segment = torch.cat((torch.zeros_like(broken[:, :1]), broken.cumsum(1)), 1)
    gen = torch.Generator(device=slot.device)
    gen.manual_seed(int(np.random.default_rng(seed).integers(2**63)))
    choice = torch.randint(len(HORIZONS), play.shape, device=slot.device, generator=gen)
    k = choice.new_tensor(HORIZONS)[choice]
    end = torch.arange(length, device=slot.device) + k
    index = end.clamp_max(length-1)
    ok = play & (end < length) & valid.gather(1,index) & (segment == segment.gather(1,index))
    # Cap work for static CUDA graphs without preferentially taking early plays.
    rank = torch.rand(play.shape, device=slot.device, generator=gen).masked_fill(~ok, -1.)
    keep = rank.topk(PAIR_LIMIT, 1).indices
    result = torch.zeros_like(k).scatter_(1, keep, k.masked_fill(~ok, 0).gather(1,keep))
    return result.view(chips, -1, rows, 2, length).transpose(2, 4).reshape(chips, ticks, rows)


def losses(actor, b, count):
    sequences, length = b['reset_before'].shape
    k, row = b['idm_horizon'].view(sequences, length).topk(PAIR_LIMIT, 1)
    start = (row + torch.arange(sequences, device=row.device)[:, None]*length).flatten()
    k = k.flatten()
    active = k > 0
    now, future = b['packed'][start], b['packed'][start+k]
    slot, tile = b['actions'][start].long().unbind(1)
    slot = slot.masked_fill(~active, 1)
    tile = tile.masked_fill(~active, 0)
    card = (now.gather(1, slot[:, None]).squeeze(1) & 65535).long()
    _, masks = legal_masks(now, b['action_flags'][start])
    legal = masks[torch.arange(len(slot), device=slot.device), slot-1]
    logits = actor.aux['idm'](actor, now, future, card, k)
    logp = logits.masked_fill(~legal, -1.e9).log_softmax(-1)
    selected = logp.gather(1, tile[:, None]).squeeze(1)

    def mean(x):
        return x.masked_fill(~active, 0.).sum()/count.clamp_min(1.)

    scale = legal.sum(-1).clamp_min(2).float().log()
    return dict(idm=mean(-selected/scale),
                idm_accuracy=mean((logp.argmax(-1) == tile).float()),
                idm_logp_gain=mean(selected.detach() - b['old_logp'][start, 1]))
