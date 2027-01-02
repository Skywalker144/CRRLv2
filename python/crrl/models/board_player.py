"""Bridge from the delayed, player-only native board packet to BoardActor.

The stride and action mask offsets are shared with V4. Board-only ranges have
their own marker. No observation is reconstructed from the Critic packet.
"""
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F

from ..env._tables import (ENT_AOE_OFFSET, ENT_PROJ_OFFSET, ENT_UNIT_OFFSET,
                           _CRTBData, load_schema_v2)
from ..env.schema import CONTRACT, Observation, TABLES, WEIGHTS
from ..policy import clicked_hand, decision_flags, legal_masks
from .apex import ActorOutput
from .apex_deploy import load_static_table
from .board_actor import BoardActor
from .board_input import BoardFrames, Marks, TimedBoardFrames
from .primitives import BF16, FP32, precision
from .recurrent_state import VARIANTS, choose, mirror_echo, variant, zero_state
from .symmetry import even_hands, mirror_tiles

BOARD_VERSION = 0x424F4101


@dataclass(frozen=True)
class BoardConfig:
    name: str
    click_feedback: bool = True
    version: int = 2


@dataclass
class BoardOutput(ActorOutput):
    symmetric: torch.Tensor | None = None
    action_flags: torch.Tensor | None = None  # public policy metadata, no learned head

    def flatten_time(self):
        return type(self)(**{k: x.flatten(0, 1) for k, x in vars(self).items() if x is not None})


class GatedBoardOutput(BoardOutput):
    separate_gate = True


@lru_cache(maxsize=3)
def _static_features(*, tf_v2=False, with_ids=False):
    """Only shared game rules. Keep each kind of constituent and its count."""
    schema = load_schema_v2()
    tables = _CRTBData(TABLES)
    entries = []
    for i, row in enumerate(schema.v2_card_to_table_card):
        parts = Counter()
        if row >= 0:
            c = tables.cards[row]
            if c['names_character'] and c['unit_id'] >= 0:
                parts[ENT_UNIT_OFFSET+c['unit_id']] += max(1, c['count'])
            if c['secondary_unit_id'] >= 0 and c['secondary_count']:
                parts[ENT_UNIT_OFFSET+c['secondary_unit_id']] += c['secondary_count']
            start = c['listed_off']
            for unit, *_ in tables.listed_units[start:start+c['listed_cnt']]:
                if unit >= 0:
                    parts[ENT_UNIT_OFFSET+unit] += 1
            if c['proj_id'] >= 0:
                parts[ENT_PROJ_OFFSET+c['proj_id']] += max(1, c['multiple_projectiles'])
            if c['aoe_id'] >= 0:
                parts[ENT_AOE_OFFSET+c['aoe_id']] += 1
        entries.append(parts)
    width = 32 if tf_v2 else 15
    members = np.zeros((256, max(map(len, entries)), 1 + width), np.float32)
    ids = np.zeros(members.shape[:2], np.int64)
    for vid, group in enumerate(entries):
        for j, (identity, count) in enumerate(sorted(group.items())):
            ids[vid, j] = identity
            members[vid, j, 0] = np.log1p(count)/3
            members[vid, j, 1:] = schema.X_static_ent[identity, :width]
    if tf_v2:
        table = load_static_table(WEIGHTS/'static_tab_v4.npy', CONTRACT['static_tab_sha256'])
        if with_ids:
            return torch.from_numpy(table[:256, :32].copy()), torch.from_numpy(members), torch.from_numpy(ids)
        return torch.from_numpy(table[:256, :32].copy()), torch.from_numpy(members)
    static = schema.X_static_card[:, :32].copy()
    static[229] = schema.merge_maiden_low_static[:32]
    static[230] = schema.merge_maiden_high_static[:32]
    return torch.from_numpy(static), torch.from_numpy(members)


def _directions(u, echo, reset, initial):
    """For each prefix, take the first nonzero direction since the last reset."""
    other = mirror_echo(echo)
    clicked = (other[..., 1] - echo[..., 1]).sign()
    side = torch.where(clicked != 0, clicked, u[:, 188].view_as(clicked))
    first = torch.where((initial != 0) & ~reset[:, 0], initial, side[:, 0])
    if side.size(1) == 1:
        direction = first[:, None]
    else:
        side = torch.cat((first[:, None], side[:, 1:]), 1)
        # A later episode outranks every earlier one. Earlier asymmetric
        # observations outrank every subsequent observation within a game.
        t = side.size(1)
        rank = reset.int().cumsum(1)*(t+1) + (side != 0)*torch.arange(t, 0, -1, device=u.device)
        direction = side.gather(1, rank.cummax(1).indices)
    return direction, choose(direction < 0, other, echo)


def _xy(words, flip):
    x, y = words & 65535, (words >> 16) & 65535
    return torch.stack((torch.where(flip[:, None], 18000-x, x), y), -1)


def _units(u, flip):
    data = u[:, 1216:2368].unflatten(1, (96, 12))
    kind = (data[..., 0] & 65535).long()
    site = (data[..., 0] >> 16).long()
    col = (site // 2) % 37
    site = torch.where(flip[:, None], site + 2*(36-2*col), site)
    pos = _xy(data[..., 1], flip)
    attrs = data[..., 2:].contiguous().view(torch.int8).float()/127.
    point = torch.stack(((site // 2) % 37, site // 74), -1)
    attrs[..., 1:3] = (pos - point*500).float() * .001
    return Marks(site, kind, attrs), pos


def _marks(data, flip, category):
    code, loc, radius, age, bits = data.unbind(-1)
    kind = (code & 65535).long()
    own, density = (code >> 16) & 1, code >> 17
    pos = _xy(loc, flip)
    cell = (pos.float() / 500).round().long()
    site = cell[..., 1] * 37 + cell[..., 0]
    dx, dy = ((pos - cell*500).float()*.001).unbind(-1)
    old = (age - 1).clamp_min(0)
    if category == 'trace':
        end = bits & 65535
        birth = end + old
        known = (age > 0) & (birth < 5)
        attrs = torch.stack((own, dx, dy, birth*known*.2, end*.2, known, torch.ones_like(end),
                             *((bits >> n) & 1 for n in (16, 17)),
                             ((bits >> 16) & 3) == 0, (bits >> 21) & 1, (bits >> 22) & 1,
                             ((bits >> 18) & 7) == 0, *((bits >> n) & 1 for n in (18, 19, 20))), -1)
    else:
        area = category == 'area'
        zero = torch.zeros_like(own)
        if area:
            # One vector per circle. Give its centre in the same reference
            # frame as the xy planes, without allocating a token per pixel.
            dx, dy = pos[..., 0]/9000.-1, pos[..., 1]/16000.-1
        roll, underground = (bits >> 16) & 1, (bits >> 17) & 1
        attrs = torch.stack((own, old*.01, age > 0, dx, dy, (bits & 65535)*.001,
                             zero, zero, zero, radius/5000., zero+int(area), density.float().log1p(),
                             (roll+underground == 0) & (not area), roll, underground, zero+int(area)), -1)
    return Marks(site, kind, attrs.float()), pos


def _density(unit, unit_pos, moving, moving_pos, areas, cover, offsets):
    """Bilinear, pre-assignment densities, four layers per physical side."""
    pos = torch.cat((unit_pos, moving_pos), 1)
    # Accumulate exact thousandths in each axis. Up to 192 objects at
    # 1,000,000 per object fit in int32 even at clamped edges.
    lo = (pos - 500) // 1000
    frac = (pos - 500 - lo*1000)[:, :, None]
    weights = torch.where(offsets.bool(), frac, 1000-frac).prod(-1, dtype=torch.int32)
    xx, yy = (lo[:, :, None] + offsets).unbind(-1)
    cell = yy.clamp(0, 31)*18 + xx.clamp(0, 17)
    layer = torch.cat((unit.site % 2, torch.full_like(moving.site, 2)), 1)
    own = torch.cat((unit.features[..., 3], moving.features[..., 0]), 1) > .5
    index = 8*cell + (layer + 4*own.long())[..., None]
    live = torch.cat((unit.kind, moving.kind), 1) != 0
    weights = weights.masked_fill(~live[..., None], 0)
    field = weights.new_zeros(len(pos), 576*8)
    field.scatter_add_(1, index.flatten(1), weights.flatten(1))
    field = field.view(-1, 32, 18, 8).float() / 1_000_000
    side = areas.features[..., 0] > .5
    # Evaluate the same circles at the ordinary action anchors.
    centers = cover.view(len(pos), 65, 37, -1)[:, 1::2, 1::2]
    field[..., 3] = (centers & ~side[:, None, None]).sum(-1)
    field[..., 7] = (centers & side[:, None, None]).sum(-1)
    return field


class BoardPlayer(BoardActor):
    """Registered actor with a stateless packet decoder and explicit player memory."""
    def __init__(self, name, *, seed=0, mode=BF16, wait_bias_init=0., enabled_aux=(),
                 click_feedback=True, version=2, idm=False):
        if isinstance(seed, np.random.SeedSequence):
            seed = seed.generate_state(1, dtype=np.uint64)[0]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            if name in VARIANTS:
                if version != 2 or not click_feedback or wait_bias_init or idm:
                    raise ValueError('Experimental actors use Board v2, click feedback and zero WAIT bias')
                torch.nn.Module.__init__(self)
                self.core = variant(name).Actor(enabled_aux=enabled_aux)
                self.core_fields = tuple(variant(name).STATE)
            else:
                super().__init__(name.removeprefix('board_'), enabled_aux, version=version)
                self.core = None
            if idm:
                from .board_idm import SpatialIDM
                self.aux['idm'] = SpatialIDM()
        self.cfg, self.mode = BoardConfig(name, click_feedback, version), mode
        self.enabled_aux = frozenset(enabled_aux)
        self.observation = Observation()
        if name == 'entity_memento':
            return
        with torch.no_grad():
            if name == 'board_tf_v2':
                self.readout.wait_bias.fill_(wait_bias_init)
            elif self.core is None:
                self.readout.wait.bias.fill_(wait_bias_init)
        static, members = _static_features(tf_v2=name == 'board_tf_v2' or self.core is not None)
        self.register_buffer('card_static', static.clone(), persistent=False)
        self.register_buffer('card_members', members.clone(), persistent=False)
        y, x = torch.meshgrid(torch.arange(65), torch.arange(37), indexing='ij')
        self.register_buffer('grid_xy', torch.stack((x/18-1, y/32-1), -1), persistent=False)
        self.register_buffer('cell_offsets', torch.tensor([[0,0],[0,1],[1,0],[1,1]]), persistent=False)
        self.register_buffer('tower_order', torch.tensor([1,0,2,4,3,5]), persistent=False)
        # Map the public queue record onto the hand schema in pack_v4.hpp.
        # Index 26 selects an explicit zero for every hand-only attribute.
        preview = [26] * 26
        for dst, src in ((0,1), (5,4), (6,11), (7,5), (8,6), (9,7), (10,8),
                         (12,9), (13,15), (18,10), (20,12), (21,13)):
            preview[dst] = src
        self.register_buffer('preview_columns', torch.tensor(preview), persistent=False)

    def initial_state(self, batch_size, device):
        return zero_state(self.cfg.name, batch_size, device)

    @property
    def deploy_count(self):
        model = self if self.core is None else self.core
        return sum(p.numel() for k,p in model.named_parameters() if not k.startswith('aux.'))

    def _semantics(self, u, echo, flip, last_click):
        dyn = u[:, 384:1152].contiguous().view(torch.bfloat16).view(-1, 24, 64).float()
        meta = dyn[:, 23]
        deck = (meta[:, 2:10]*256).round().long()
        held = (dyn[:, 1:5, 22]*256).round().long()
        preview = (dyn[:, 5, 14]*256).round().long()
        base = torch.cat((held, preview[:, None]), 1)
        valid = (u[:, 1:6] & 65536) != 0
        match = (deck[:, :, None] == base[:, None]) & valid[:, None]
        row = match.long().argmax(1).masked_fill(~match.any(1), -1)
        # Slots carry neither an embedding nor a positional encoding. Gather
        # each visible record by its *base* identity, including Mirror.
        gather = match.long().argmax(2)
        display = (u[:, 1:6] & 65535).long().gather(1, gather)
        current = torch.where(match.any(2), display, deck)
        mirror = (deck == 123) & (current != deck)
        copied = current * mirror
        card = dyn[:, 1:6, :26].clone()
        card[:, :4, 3:5] = 0   # count of legal tiles and explicit elixir shortfall
        card[:, :4, 17] = 0
        card[:, :4, 22] = 0
        if self.cfg.version == 1:
            card[:, 4, 14] = 0
        else:
            card[:, 4] = F.pad(card[:, 4], (0, 1)).index_select(1, self.preview_columns)
            card[:, :4, 25] = 0  # engine duplicates the evolution count in column 10
        details = card.gather(1, gather[..., None].expand(-1, -1, 26))
        details = details.masked_fill(~match.any(2, keepdim=True), 0)
        form = torch.where((current == 124) & match[:, :, :4].any(-1),
                           229 + (details[..., 16] > 0).long(), current)
        attrs = dyn.new_zeros((len(u), 16, 64))
        attrs[:, :8, :32] = self.card_static[form]
        attrs[:, :8, 32:58] = details
        attrs[:, :8, 58] = meta[:, 10:18]
        attrs[:, :8, 59] = current != deck
        if last_click is not None:
            # Bind by displayed slot AND identity, then follow slot -> base card.
            # Mirror and its source may display the same ID on different rows.
            attrs[:, :8, 60] = (match[:, :, :4] & last_click[:, None]).any(-1)
        # Only clock, elixir, crowns, towers and tower troop identities.
        attrs[:, 8, :7] = dyn[:, 0, :7]
        attrs[:, 8, 7:11] = dyn[:, 0, 12:16]
        towers = dyn[:, 0, 16:28].reshape(-1, 2, 6)
        attrs[:, 8, 11:23] = choose(flip, towers.index_select(2, self.tower_order), towers).flatten(1)
        attrs[:, 8, 23:25] = meta[:, :2]
        attrs[:, 8, 25] = dyn[:, 0, 41]
        attrs[:, 10:12, :28] = dyn[:, 9:11, :28]
        attrs[:, 10:12, 23] = 0
        attrs[:, 12:, :13] = dyn[:, 11:15, :13]
        slot, tile, clicked, cost, shape, even, submitted = echo.unbind(1)
        played = (slot >= 1) & (slot <= 4)
        cost_scale = .1 if self.cfg.version == 2 else .01
        attrs[:, 9, :6] = torch.stack((slot == 0, played, slot >= 5, cost*cost_scale, shape*.25, even), 1)
        if self.cfg.version == 2:
            # Conditional budget if our last click succeeded. No receipt or hard mask.
            remaining = (u[:, 186] - cost*10000).clamp_min(0)
            attrs[:, 9, 6] = remaining * .00001 * (slot > 0)
        ids = torch.cat((deck, torch.zeros_like(deck[:, :1]), clicked[:, None],
                         (u[:, 9:15] & 65535)), 1).long()
        active = ids != 0
        active[:, 8] = True
        active[:, 9] = submitted.bool()
        located = torch.zeros_like(active)
        located[:, 9] = played
        located[:, 10:] = (u[:, 336:342] != -1) & active[:, 10:]
        xy = attrs.new_zeros((len(u), 16, 2))
        xy[:, 9, 0] = tile%18 + .5*(1-even)
        xy[:, 9, 1] = tile//18 + .5*(1-even)
        xy[:, 10:] = _xy(u[:, 336:342], flip).float()*.001
        return dict(card_id=ids, copy_id=F.pad(copied, (0, 8)), attributes=attrs,
                    components=self.card_members[current], valid=active,
                    xy=xy.masked_fill(~located[..., None], 0), located=located,
                    hand=row[:, :4], preview=row[:, 4])

    def decode(self, u, echo, direction):
        flip = direction < 0
        unit, pos = _units(u, flip)
        moving, flight = _marks(u[:, 2368:2848].unflatten(1, (96, 5)), flip, 'process')
        records = u[:, 2848:3008].unflatten(1, (32, 5))
        areas, centers = _marks(records, flip, 'area')
        traces, _ = _marks(u[:, 3008:3708].unflatten(1, (140, 5)), flip, 'trace')
        # Integer geometry, inclusive circular boundary. Factor along each
        # axis to avoid a [batch,2405,32,2] tensor of coordinate differences.
        x = torch.arange(37, dtype=torch.int32, device=u.device)*500
        y = torch.arange(65, dtype=torch.int32, device=u.device)*500
        dx = (centers[..., 0, None] - x).square()
        dy = (centers[..., 1, None] - y).square()
        radius = records[..., 2].clamp(0, 40000)
        threshold = torch.where(areas.kind != 0, radius.square(), -1)
        cover = (dy[:, :, :, None] <= (threshold[..., None] - dx)[:, :, None]).flatten(2).transpose(1, 2)
        occupancy = _density(unit, pos, moving, flight, areas, cover, self.cell_offsets)
        shifts = torch.arange(32, device=u.device, dtype=torch.int32)
        bits = (u[:, 1152:1206, None] >> shifts) & 1
        planes = bits.reshape(len(u), 3, 32, 18).permute(0, 2, 3, 1)
        maps = self.grid_xy.new_zeros((len(u), 65, 37, 5))
        maps[:, 1::2, 1::2, :3] = choose(flip, planes.flip(2), planes)
        maps[..., 3:] = self.grid_xy
        last_click = flags = None
        if self.cfg.click_feedback:
            last_click = clicked_hand(u, echo)
            flags = decision_flags(u, last_click)
        options, mask = legal_masks(u, flags)
        even = even_hands(u)
        legal = choose(flip, mirror_tiles(mask, even), mask)
        timed = self.cfg.name == 'board_memento'
        frame = TimedBoardFrames if timed else BoardFrames
        clock = dict(screen_tick=u[:, 177], last_slot=echo[:, 0]) if timed else {}
        return frame(units=unit, effects=moving, traces=traces, maps=maps, occupancy=occupancy,
                           even=even, legal=legal, skills=options[:, 4:], direction=direction,
                           spell=((u[:, 176, None] >> shifts[12:16]) & 1).bool()
                           if self.cfg.name == 'board_tf_v2' or self.core is not None else None,
                           areas=areas, cover=cover, action_flags=flags,
                           **clock, **self._semantics(u, echo, flip, last_click))

    def forward(self, obs, state, prev_actions, reset_mask, enabled_aux=()):
        if obs.ndim != 3 or obs.shape[-1] != 3712 or obs.dtype not in (torch.int32, torch.uint32):
            raise ValueError('Expected [batch,time,3712] Board Player View observations')
        if reset_mask.shape != obs.shape[:2] or prev_actions.shape != (*reset_mask.shape, 7):
            raise ValueError('Incorrect recurrent sequence axes')
        if not self.enabled_aux.issuperset(enabled_aux):
            raise ValueError('Requested disabled auxiliary head')
        u = obs.flatten(0, 1).view(torch.int32)
        blank = (u[:, 0] == 0) & (u[:, 177] == 0)
        public = (u[:, 178] & (1 << 20)) != 0
        torch._assert_async((public & ((u[:, 187] == BOARD_VERSION) | blank)).all(),
                            'Expected native board Player View')
        # Reset blanks are WAIT-only. Suppress even malformed stale payloads.
        u = u.masked_fill(blank[:, None], 0)
        echo = prev_actions.masked_fill(reset_mask[..., None], 0)
        direction, aligned = _directions(u, echo, reset_mask, state['orientation'])
        entities = self.cfg.name == 'entity_memento'
        decode = self.core.frames if entities else self.decode
        frames = decode(u, aligned.flatten(0, 1), direction.flatten())
        numeric = precision(FP32 if self.mode == FP32 else BF16) if entities and obs.is_cuda else nullcontext()
        with numeric, torch.autocast(obs.device.type, enabled=obs.is_cuda and self.mode != FP32,
                                     dtype=torch.bfloat16, cache_enabled=False):
            if self.core is None:
                out, nxt = super().forward(frames, state, reset_mask, enabled_aux)
            else:
                internal = {k: state[k] for k in self.core_fields}
                out, nxt = self.core(frames, internal, reset_mask, enabled_aux)
                if (nxt.keys() != internal.keys() or any(
                        nxt[k].shape != x.shape or nxt[k].dtype != x.dtype or nxt[k].device != x.device
                        for k, x in internal.items())):
                    raise ValueError(f'Invalid recurrent state for {self.cfg.name}')
                nxt = dict(nxt)
        tile = out.tile_logits.flatten(0, 1)
        out.tile_logits = choose(frames.direction < 0, mirror_tiles(tile, frames.even), tile).view_as(out.tile_logits)
        nxt.update(orientation=direction[:, -1].clone(), echo=echo[:, -1].clone())
        flags = frames.action_flags
        output = GatedBoardOutput if self.cfg.name in ('board_memento', 'entity_memento') else BoardOutput
        return output(**vars(out), symmetric=direction == 0,
                      action_flags=None if flags is None else flags.view_as(reset_mask)), nxt
