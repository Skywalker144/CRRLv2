"""Astra v3. A learned ordered trace alongside Astra v2's unchanged GRU."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .. import astra_v2 as v2
from ..apex import ActorOutput
from ..board_input import BoardFrames, motion

STATE = {**v2.STATE, 'opp_prev': ([256], torch.bfloat16), 'mem': ([6, 32], torch.float32)}


def _basis():
    # Each output row selects one old row or its own candidate (column 6).
    source = [list(range(6)), [6, 1, 2, 3, 4, 5]]
    for shift in range(1, 7):
        source.append([6] * shift + list(range(6 - shift)))
    return F.one_hot(torch.tensor(source), 7).float()


def enemy_evidence(summary, units, obs):
    u = obs.units.features
    deploying = ((obs.units.kind != 0) & (u[..., 3] == 0)
                 & (u[..., 5] == 0) & (u[..., 22] > .5))
    weights = deploying.float() * deploying.sum(1, keepdim=True).float().clamp_min(1).rsqrt()
    pool = (weights[:, None] @ units).squeeze(1)
    return torch.cat((summary[:, :3].flatten(1), pool), 1)


def evidence_delta(evidence, previous, ready, reset, visible):
    # Match the precision of a snapshot even for consecutive frames in one segment.
    e = evidence.unflatten(0, visible.shape).masked_fill(~visible[..., None], 0).bfloat16()
    prior = torch.cat((previous[:, None], e[:, :-1]), 1)
    use = visible & ~reset & torch.cat((ready[:, None], visible[:, :-1]), 1)
    return e, (e.float() - prior.float()).masked_fill(~use[..., None], 0)


class OrderedMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.write = nn.Linear(768, 128)
        self.norm = nn.LayerNorm(128)
        self.proposal = nn.Linear(128, 200)
        self.read = nn.Linear(192, 256, bias=False)
        self.register_buffer('basis', _basis(), persistent=False)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.write.weight)
            self.write.bias.zero_()
            self.proposal.weight[:8].zero_()
            nn.init.xavier_uniform_(self.proposal.weight[8:])
            self.proposal.bias.zero_()
            self.proposal.bias[0] = math.log(217.)
            self.read.weight.zero_()

    def forward(self, h, evidence, state, reset, visible):
        e, delta = evidence_delta(evidence, state['opp_prev'], state['ready'], reset, visible)
        x = self.write(torch.cat((h, e.float(), delta), -1))
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = F.silu(self.norm(x.float()))
        scores = F.linear(x, self.proposal.weight)
        with torch.autocast(device_type=x.device.type, enabled=False):
            gates, values = (scores.float() + self.proposal.bias).split((8, 192), -1)
            coeff = (gates.softmax(-1) @ self.basis.flatten(1)).unflatten(-1, (6, 7))
            write = coeff[..., 6:] * values.tanh().unflatten(-1, (6, 32))
            m = state['mem']
            history = []
            for i in range(reset.size(1)):
                old = m.masked_fill(reset[:, i, None, None], 0)
                m = torch.bmm(coeff[:, i, :, :6], old) + write[:, i]
                m = m.masked_fill(~visible[:, i, None, None], 0)
                history.append(m)
        residual = self.read(torch.stack(history, 1).flatten(2))
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = v2.norm(h + residual.float())
        return z.flatten(0, 1), m, e[:, -1].clone()


class Actor(v2.Actor):
    """Only the readout mixes both histories. The recurrent GRU never sees the residual."""

    def __init__(self, enabled_aux=()):
        super().__init__(enabled_aux)
        # BoardPlayer seeds the CPU generator. Keep the new draws independent of aux.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed() ^ 0x415354524133)
            self.ordered = OrderedMemory()

    def _hidden(self, initial, summary, semantic, reset, visible):
        # V2 recurrence, retaining every unnormalised state for the writer.
        x = torch.cat((summary.flatten(1), semantic[:, 8:10].flatten(1)), 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            gates = self.memory.inputs(x.float()).unflatten(0, reset.shape)
            h = initial
            steps = []
            for i, gate in enumerate(gates.unbind(1)):
                h = h.masked_fill(reset[:, i, None], 0)
                r, z, n = gate.chunk(3, -1)
                rh, zh, nh = self.memory.recurrent(h).chunk(3, -1)
                candidate = (n + (r + rh).sigmoid() * nh).tanh()
                h = torch.lerp(candidate, h, (z + zh).sigmoid())
                h = h.masked_fill(~visible[:, i, None], 0)
                steps.append(h)
            return torch.stack(steps, 1)

    def forward(self, obs: BoardFrames, state, reset_before, enabled_aux=()):
        if set(enabled_aux) - self.aux.keys():
            raise ValueError('Requested disabled astra_v3 auxiliary head')
        b, t = reset_before.shape
        visible = obs.valid[:, :8].any(1).view(b, t)
        delta, last = motion(obs.occupancy.bfloat16(), state['occupancy'], state['ready'],
                             reset_before, visible)
        semantic, valid, inverse = self.semantic(obs)
        field, summary, units = self.objects(obs, semantic)
        coarse, anchors = self.arena(obs, field, delta)
        h = self._hidden(state['h'], summary, semantic, reset_before, visible)
        evidence = enemy_evidence(summary, units, obs)
        z, mem, prev = self.ordered(h, evidence, state, reset_before, visible)

        x = torch.cat((semantic, self.recall(z).view(-1, 2, 192)), 1)
        k, v = self.kv(torch.cat((coarse, units), 1)).chunk(2, -1)
        spatial = F.pad(obs.units.kind != 0, (coarse.size(1), 0), value=True)
        x = x + self.read(v2._attend(self.query(x), k, v, spatial))
        live = F.pad(valid, (0, 2), value=True)
        for block in self.plan:
            x = block(x, live)
        x = v2.norm(x[:, :16]).masked_fill(~valid[..., None], 0)
        tokens = torch.cat((v2.gather(x[:, :8], inverse), x[:, 8:]), 1)
        action, tiles = self.decision(obs, tokens, anchors)
        aux = {}
        for name in enabled_aux:
            features = z if name.startswith('opp_') else torch.cat((z, x[:, 8].float()), 1)
            logits = self.aux[name](features).float()
            aux[name + '_logits'] = logits.unflatten(1, (124, 5)) if name == 'opp_cycle' else logits
        out = ActorOutput(action, tiles, **aux).reshape(b, t)
        return out, dict(h=h[:, -1].clone(), occupancy=last, ready=visible[:, -1].clone(),
                         opp_prev=prev, mem=mem)
