"""Score legal opportunities and compare the public budget left by each choice."""
import torch
from torch import nn
from torch.nn import functional as F

from .arena import norm


def gather(rows, index):
    return rows.gather(1, index[..., None].expand(-1, -1, rows.size(-1)))


class Placement(nn.Module):
    """Separate queries for where to play and what an option might accomplish."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(384, 2*32, bias=False)
        self.read = nn.Linear(2*32, 192, bias=False)

    def forward(self, cards, global_row, anchors, even, legal):
        context = torch.cat((cards, global_row.expand_as(cards)), -1)
        q = self.query(context).reshape(-1, 8, 32)
        # Both banks share one matrix multiply. Avoid a [N,4,576,C] activation.
        scores = (q @ anchors.transpose(1, 2)).reshape(-1, 4, 2, 2, 576)
        scores = torch.where(even[..., None, None], scores[..., 1, :], scores[..., 0, :])
        tiles, interest = (scores.float() * (32 ** -.5)).unbind(2)

        # Interest is private attention, not a second action distribution.
        # No legal cell gives a zero read and no gradient through that row.
        weights = interest.masked_fill(~legal, -1e9).softmax(-1).masked_fill(~legal, 0)
        baseline = legal.float() / legal.sum(-1, keepdim=True).clamp_min(1)
        pair = torch.stack((weights, weights - baseline), 2)
        phase = even[..., None, None]
        both = torch.cat((pair.masked_fill(phase, 0), pair.masked_fill(~phase, 0)), -1)
        evidence = both.flatten(1, 2).to(anchors.dtype) @ anchors
        return tiles, self.read(evidence.view(-1, 4, 64))


class Budget(nn.Module):
    """Compare a move to each *visible* other card, skill and preview.

    Last click accepted / not accepted are two hypotheses. Neither one
    changes legality, simulates an execution, nor updates persistent state.
    """

    def __init__(self):
        super().__init__()
        self.balance = nn.Linear(8, 192, bias=False)
        self.move = nn.Linear(192, 64, bias=False)
        self.other = nn.Linear(192, 128, bias=False)
        self.margin = nn.Linear(4, 64, bias=False)
        self.out = nn.Linear(64, 192, bias=False)
        # Rows: WAIT, four hands, two skills. Columns: hands, skills, preview.
        same = torch.arange(7)[:, None] == (torch.arange(7) + 1)
        self.register_buffer('different', ~same, persistent=False)

    def forward(self, obs, options, costs, preview, preview_cost, present):
        free = obs.attributes[:, 8, 5:6]
        click = obs.attributes[:, 9, 3:4].masked_fill(~obs.valid[:, 9:10], 0)
        balance = free - costs
        actual, reserved = obs.attributes[:, 8, 4:5], obs.attributes[:, 8, 6:7]
        rate = obs.attributes[:, 8, 1:2]
        budget = torch.stack(torch.broadcast_tensors(
            actual, free, reserved, rate, costs, click, balance, balance - click), -1)
        options = options + self.balance(budget)

        # Signed headroom for a pair, and its magnitude on either side of zero.
        # The comparison stays continuous even for currently unaffordable cards.
        others = torch.cat((costs[:, 1:], preview_cost), 1)
        slack = balance[:, :, None] - others[:, None]
        pending = slack - click[:, :, None]
        pair = torch.stack((slack, pending, slack.abs(), pending.abs()), -1)
        key, value = self.other(torch.cat((options[:, 1:], preview), 1)).chunk(2, -1)
        gate = self.move(options)[:, :, None] + key[:, None] + self.margin(pair)
        allowed = self.different & present[:, None]
        signals = (F.silu(gate) * value[:, None]).masked_fill(~allowed[..., None], 0)
        scale = allowed.sum(2, keepdim=True).float().clamp_min(1).rsqrt()
        return options + self.out(signals.sum(2) * scale)


class Decision(nn.Module):
    def __init__(self):
        super().__init__()
        self.placement = Placement()
        self.budget = Budget()
        self.compare = nn.Sequential(nn.Linear(384, 192, bias=False), nn.SiLU(),
                                     nn.Linear(192, 1, bias=False))
        with torch.no_grad():
            self.compare[-1].weight.mul_(.25)

    def forward(self, obs, tokens, anchors):
        # Sort by base ID for a fixed reduction order. A copied card and its
        # source can display identical IDs and still have distinct base IDs.
        ids = obs.card_id[:, :8].gather(1, obs.hand.clamp_min(0))
        order = ids.masked_fill(obs.hand < 0, 256).argsort(1)
        slots = obs.hand.gather(1, order)
        index = torch.cat((slots, obs.preview[:, None]), 1)
        present = (index >= 0) & obs.valid[:, :8].gather(1, index.clamp_min(0))
        cost = obs.attributes[:, :8, 32].gather(1, index.clamp_min(0)).masked_fill(~present, 0)
        selected = gather(tokens[:, :8], index.clamp_min(0)).masked_fill(~present[..., None], 0)
        cards, preview = selected[:, :4], selected[:, 4:5]
        legal = gather(obs.tile_mask(), order)
        even = obs.even.gather(1, order)
        wait = tokens[:, 8:9]
        tiles, evidence = self.placement(cards, wait, anchors, even, legal)

        skills = obs.valid[:, 10:12]
        options = torch.cat((wait, cards + evidence, tokens[:, 10:12]), 1)
        fees = torch.cat((cost[:, :4], obs.attributes[:, 10:12, 5].masked_fill(~skills, 0)), 1)
        known = torch.cat((present[:, :4], skills, present[:, 4:5]), 1)
        options = self.budget(obs, options, F.pad(fees, (1, 0)), preview, cost[:, 4:5], known)

        # One shared scorer, including WAIT. Only legal choices enter the mean.
        valid = torch.cat((legal.any(-1), obs.skills & skills), 1)
        valid = F.pad(valid, (1, 0), value=True)
        x = norm(options)
        centre = x.masked_fill(~valid[..., None], 0).sum(1, keepdim=True, dtype=torch.float32)
        centre = (centre / valid.sum(1)[:, None, None]).to(x.dtype)
        scores = self.compare(torch.cat((x, x - centre), -1)).squeeze(-1).float()
        inverse = order.argsort(1)
        action = torch.cat((scores[:, :1], scores[:, 1:5].gather(1, inverse), scores[:, 5:]), 1)
        return action, gather(tiles, inverse)
