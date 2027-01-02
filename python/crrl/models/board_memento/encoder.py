from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from ...env._tables import ENT_UNIT_OFFSET, _CRTBData, load_schema_v2
from ...env.schema import TABLES
from ..board_actor import _gather
from ..board_input import motion
from .orders import COMMAND_TICKS, OBSERVATION_TICKS, TICK_SECONDS, track


@lru_cache(maxsize=1)
def _public_units():
    schema = load_schema_v2()
    tables = _CRTBData(TABLES)
    duration = torch.zeros(1536)
    for row in tables.units:
        duration[ENT_UNIT_OFFSET + row['row_index']] = max(0, row['deploy_time_ms']) * .001
    members = torch.zeros(256, 1536, dtype=torch.bool)
    for card, row in enumerate(schema.v2_card_to_table_card):
        if row < 0:
            continue
        c = tables.cards[row]
        parts = [c['unit_id']] if c['names_character'] else []
        if c['secondary_count']:
            parts.append(c['secondary_unit_id'])
        lo = c['listed_off']
        parts.extend(r[0] for r in tables.listed_units[lo:lo+c['listed_cnt']])
        for unit in parts:
            if unit >= 0:
                members[card, ENT_UNIT_OFFSET + unit] = True
    return duration, members


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        duration, members = _public_units()
        self.register_buffer('deploy_seconds', duration.clone(), persistent=False)
        self.register_buffer('members', members.clone(), persistent=False)
        self.register_buffer('roles', torch.tensor([0]*8 + [1, 2, 2]), persistent=False)
        self.kind = nn.Embedding(1536, 32, padding_idx=0)
        self.card = nn.Embedding(256, 32, padding_idx=0)
        self.unit = nn.Linear(80, 2*96, bias=False)
        self.process = nn.Sequential(nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 96))
        self.trace = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 96))
        self.command = nn.Sequential(nn.Linear(42, 64), nn.SiLU(), nn.Linear(64, 96))
        self.terrain = nn.Linear(5, 96)
        self.down = nn.Conv2d(96, 96, 3, stride=2)
        self.movement = nn.Linear(8, 96, bias=False)
        self.identity = nn.Linear(32 + 64, 96)
        self.composition = nn.Sequential(nn.Linear(33, 48, bias=False), nn.SiLU(), nn.Linear(48, 96, bias=False))
        self.copy = nn.Linear(32, 96, bias=False)
        self.role = nn.Embedding(3, 96)
        nn.init.normal_(self.role.weight, std=.12)
        self.status = nn.Linear(3, 96, bias=False)
        self.position = nn.Linear(3, 96, bias=False)
        self.feedback = nn.Linear(32 + 14 + 4, 96, bias=False)
        self.clock = nn.Linear(3, 96, bias=False)

    def lifecycle(self, obs, orders):
        u = obs.units
        features = u.features
        is_deploying = features[..., 22] > .5
        known = features[..., 33] > .5
        age = features[..., 32] * 30.
        duration = self.deploy_seconds[u.kind]
        timed = known & (duration > 0)
        estimated = age + OBSERVATION_TICKS * TICK_SECONDS
        elapsed = torch.where(is_deploying, estimated, (estimated - duration).clamp_min(0))
        remaining = (1 - estimated / duration.clamp_min(.05)).clamp(0, 1) * timed * is_deploying
        stages = torch.stack((is_deploying, ~is_deploying, age, elapsed * known,
                              duration, remaining, timed & is_deploying, known), -1)
        # Public type and visible age are evidence only. Never attach a private entity ID.
        facts = orders.token_features[:, :8]
        finished = facts[..., 1].bool() & ~facts[..., 2].bool()
        expected = facts[..., 4] - (COMMAND_TICKS + OBSERVATION_TICKS) * TICK_SECONDS
        match = self.members[orders.played_id[:, :8, None], u.kind[:, None]]
        match = match & finished[..., None] & (features[:, None, :, 3] > .5) & known[:, None]
        match = match & (age[:, None] < 30.) & ((age[:, None] - expected[..., None]).abs() <= .17)
        match = match & (match.sum(1, keepdim=True) == 1)
        deploying = (match & is_deploying[:, None]).any(2)
        active = (match & ~is_deploying[:, None]).any(2)
        left = (remaining[:, None] * match).amax(2)
        seconds = (elapsed[:, None] * match).amax(2)
        return stages, torch.stack((deploying, active, seconds, left), -1)

    def spatial(self, obs, orders, stages, delta):
        u = obs.units
        body = self.unit(torch.cat((self.kind(u.kind), u.features, stages), -1))
        ground, air = body.chunk(2, -1)
        body = torch.where((u.site % 2).bool()[..., None], air, ground)

        def encode(m):
            return torch.cat((self.kind(m.kind), m.features), -1)

        flying = self.process(encode(obs.effects))
        trace = self.trace(encode(obs.traces))
        clicks = self.command(torch.cat((self.card(orders.identity), orders.features), -1))
        area = self.process(encode(obs.areas)).masked_fill((obs.areas.kind == 0)[..., None], 0)
        fine = self.terrain(obs.maps.flatten(1, 2)) + obs.cover.to(area.dtype) @ area
        marks = torch.cat((body, flying, trace, clicks), 1)
        valid = torch.cat((u.kind, obs.effects.kind, obs.traces.kind, orders.identity), 1) != 0
        sites = torch.cat((u.site // 2, obs.effects.site, obs.traces.site, orders.site), 1)
        index = sites.masked_fill(~valid, 0) + torch.arange(len(fine), device=fine.device)[:, None] * (65 * 37)
        values = marks.float().masked_fill(~valid[..., None], 0)
        accum = fine.float().flatten(0, 1)
        accum.index_add_(0, index.flatten(), values.flatten(0, 1))
        accum = accum.view_as(fine)
        fine = F.silu(accum.to(fine.dtype)).unflatten(1, (65, 37)).movedim(-1, 1)
        grid = self.down(fine).movedim(1, -1).flatten(1, 2)
        return grid + self.movement(delta.flatten(1, 2))

    def tokens(self, obs, order, orders, life):
        def select(x):
            return torch.cat((_gather(x[:, :8], order), x[:, 8:9], x[:, 10:12]), 1)
        valid = torch.cat((obs.valid[:, :8].gather(1, order), obs.valid[:, 8:9], obs.valid[:, 10:12]), 1)
        ids = torch.cat((obs.card_id[:, :8].gather(1, order), obs.card_id[:, 8:9], obs.card_id[:, 10:12]), 1)
        attrs = select(obs.attributes)
        attrs[:, :8, 51] *= orders.held.gather(1, order)
        s = self.identity(torch.cat((self.card(ids), attrs), -1))
        s = s + self.role(self.roles).to(s.dtype)
        located = torch.cat((obs.located[:, 8:9], obs.located[:, 10:12]), 1)
        xy = torch.cat((obs.xy[:, 8:9], obs.xy[:, 10:12]), 1)
        pos = torch.stack((xy[..., 0] / 9 - 1, xy[..., 1] / 16 - 1, located), -1)
        pos = self.position(pos.masked_fill(~located[..., None], 0))
        preview = obs.visible_cards()[1]
        status = self.status(_gather(torch.stack((orders.shown, orders.held, preview), -1).float(), order))
        parts = self.composition(obs.components).sum(2)
        cards = status + _gather(parts + self.copy(self.card(obs.copy_id[:, :8])), order)
        detail = torch.cat((self.card(orders.played_id), orders.token_features, F.pad(life, (0, 0, 0, 2))), -1)
        event = self.feedback(detail)
        age = torch.full_like(obs.screen_tick, OBSERVATION_TICKS * TICK_SECONDS, dtype=torch.float32)
        reserve = obs.attributes[:, 9, 3] * orders.token_features[..., 0].bool().any(1)
        clock = self.clock(torch.stack((age, age, reserve), -1))
        bound = torch.cat((cards + event[:, :8], clock[:, None], event[:, 8:]), 1)
        s = F.silu(s + bound + F.pad(pos, (0, 0, 8, 0)))
        return s.masked_fill(~valid[..., None], 0), valid

    def forward(self, obs, state, reset):
        visible = obs.valid[:, :8].any(1).view_as(reset)
        delta, last = motion(obs.occupancy, state['occupancy'], state['ready'], reset, visible)
        order = obs.card_id[:, :8].argsort(1)
        orders = track(obs, state, reset, order)
        stages, life = self.lifecycle(obs, orders)
        x = self.spatial(obs, orders, stages, delta)
        s, valid = self.tokens(obs, order, orders, life)
        nxt = dict(orders.state, ready=visible[:, -1].clone(), occupancy=last)
        return x, s, valid, visible, order, nxt
