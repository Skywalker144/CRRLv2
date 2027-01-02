"""Tensor input for board actors, after public filtering.

Frames are flattened in [player, time] order and already in the canonical
orientation. No engine packet or label is accepted by this module.
"""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class Marks:
    """One row per unit or painted point. Zero type means padding.

    site = 2 * (37 * row + col) + layer. Ground/air entries must already
    occupy different sites. Process/area contributions can overlap.
    Recent events and native processes use separate planes, site = 37 * row + col.
    """
    site: Tensor        # [N,K], long
    kind: Tensor        # [N,K], public entity type
    features: Tensor    # [N,K,40] units or [N,K,16] effects


@dataclass
class BoardFrames:
    units: Marks
    effects: Marks
    traces: Marks       # visible events ending within the last delayed observation window
    maps: Tensor        # [N,65,37,5], terrain/deployment, xy
    occupancy: Tensor   # [N,32,18,8], pre-assignment public densities
    card_id: Tensor     # [N,16], first eight are distinct base IDs
    copy_id: Tensor     # [N,16], public copied identities or zero
    attributes: Tensor  # [N,16,64], no absolute deck slot or hand slot
    components: Tensor  # [N,8,K,16 or 33], static composition, zero-padded
    valid: Tensor       # [N,16], semantic rows, global row 8 always valid
    xy: Tensor          # [N,16,2], true world position in player coordinates
    located: Tensor     # [N,16], whether xy is public and meaningful
    hand: Tensor        # [N,4], indices into the eight cards, -1 for gaps
    preview: Tensor     # [N], index into the eight cards, -1 if unavailable
    even: Tensor        # [N,4], even footprint for each displayed hand
    legal: Tensor       # [N,4,576], canonical placements after local exclusions
    skills: Tensor      # [N,2], available on the delayed frame
    direction: Tensor   # [N], 0 symmetric history, +1 original, -1 reflected

    areas: Marks | None = None    # [N,A] compact area identities, not per-pixel embeddings
    cover: Tensor | None = None   # [N,2405,A] spatial incidence matrix
    action_flags: Tensor | None = None  # [N] effective choices in physical slot order
    spell: Tensor | None = None         # [N,4] public displayed card flags

    def visible_cards(self):
        idx = torch.arange(8, device=self.hand.device)
        held = (self.hand[..., None] == idx).any(1)
        preview = self.preview[:, None] == idx
        return held, preview

    def tile_mask(self):
        idx = torch.arange(576, device=self.legal.device)
        allowed = (idx >= 18) & (idx % 18 != 0)
        present = (self.hand >= 0) & self.valid[:, :8].gather(1, self.hand.clamp_min(0))
        return self.legal & present[..., None] & (~self.even[..., None] | allowed)


@dataclass(kw_only=True)
class TimedBoardFrames(BoardFrames):
    screen_tick: Tensor
    last_slot: Tensor


def _paint(marks, values, layers=2):
    """Sum only co-located marks of the same layer, keeping gradients."""
    active = marks.kind != 0
    index = marks.site.masked_fill(~active, 0)[..., None]
    values = values.masked_fill(~active[..., None], 0)
    n, _, c = values.shape
    cells = values.new_zeros(n, 65*37*layers, c)
    cells.scatter_add_(1, index.expand_as(values), values)
    return cells.view(n, 65, 37, layers*c)


def motion(occupancy, previous, ready, reset, visible):
    """Both ends of a difference must be real frames from the same game."""
    x = occupancy.unflatten(0, reset.shape)
    before = torch.cat((previous[:, None], x[:, :-1]), 1)
    have_before = torch.cat((ready[:, None], visible[:, :-1]), 1)
    use = visible & have_before & ~reset
    delta = (x - before).masked_fill(~use[..., None, None, None], 0)
    last = x[:, -1].masked_fill(~visible[:, -1, None, None, None], 0)
    return delta.flatten(0, 1), last


def _patches(fine, delta):
    """Each 2x2 group of action cells owns 5x5 half-grid points, sharing its edges."""
    # unfold appends the two window axes after the feature dimension.
    window = fine.unfold(1, 5, 4).unfold(2, 5, 4).permute(0, 1, 2, 4, 5, 3)
    motion = delta.view(len(delta), 16, 2, 9, 2, 8).transpose(2, 3)
    return torch.cat((window.flatten(3), motion.flatten(3)), -1).flatten(1, 2)


def patch_masks(obs: BoardFrames):
    """Public occupancy, enemy bodies and enemy arrivals in overlapping 5x5 windows."""
    unit, moving, trace = obs.units, obs.effects, obs.traces
    # pack_board.hpp::board_unit. Age is already quantized to 1/127 by the wire.
    u = unit.features
    live = unit.kind != 0
    enemy = live & (u[..., 3] == 0) & (u[..., 5] == 0)
    new = enemy & ((u[..., 22] > .5) | ((u[..., 33] > .5) & (u[..., 32] <= 5/600)))

    def recent(mark):
        # _marks expresses elapsed ticks in hundredths, with a separate validity bit.
        x = mark.features
        return (mark.kind != 0) & (x[..., 0] == 0) & (x[..., 2] > .5) & (x[..., 1] <= .05)

    # Keep every window touching a shared edge or corner. Integer accumulation
    # is order independent for coincident marks and is safe under reflection.
    field = torch.zeros((len(live), 3, 65*37), device=u.device, dtype=torch.int32)

    def add(mark, site, body, arrival):
        valid = mark.kind != 0
        idx = site.masked_fill(~valid, 0)[:, None].expand(-1, 3, -1)
        field.scatter_add_(2, idx, torch.stack((valid, body, arrival), 1).int())

    add(unit, unit.site // 2, enemy, new)
    add(moving, moving.site if obs.areas is not None else moving.site // 2,
        torch.zeros_like(moving.kind, dtype=torch.bool), recent(moving))
    absent = torch.zeros_like(trace.kind, dtype=torch.bool)
    add(trace, trace.site, absent, absent)
    if obs.areas is not None:
        area = obs.areas
        arrival = recent(area)
        add(area, area.site, torch.zeros_like(arrival), arrival)
        cover = obs.cover & (area.kind != 0)[:, None]
        field[:, 0].add_(cover.any(-1))
        field[:, 2].add_((cover & arrival[:, None]).any(-1))
    windows = F.max_pool2d(field.view(-1, 3, 65, 37).float(), 5, stride=4)
    return windows.flatten(2).bool().unbind(1)


class BoardEncoder(nn.Module):
    """Shared local geometry and 16 semantic records for all trunks."""
    def __init__(self, *, patches=False, version=2, tf_v2=False):
        super().__init__()
        self.patches = patches
        self.version = version
        self.entity = nn.Embedding(1536, 32, padding_idx=0)
        self.effect = nn.Sequential(nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 32))
        self.effect_skip = nn.Linear(32, 8, bias=False)
        self.trace = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 11))
        self.card = nn.Embedding(256, 32, padding_idx=0)
        self.copy = nn.Linear(32, 32, bias=False)
        self.member = nn.Sequential(nn.Linear(33 if tf_v2 else 16, 32, bias=False), nn.SiLU(),
                                    nn.Linear(32, 64, bias=False))
        self.token = nn.Linear(96, 192)
        self.status = nn.Linear(2, 192, bias=False)
        self.position = nn.Linear(3, 192, bias=False)
        self.role = nn.Embedding(8, 192)
        # Deck rows share a role. Only the pending commands have queue ranks.
        self.register_buffer("roles", torch.tensor([0]*8 + [1, 2, 3, 3, 4, 5, 6, 7]))
        if version == 2:
            # Let the shared role and public status modulate, not dominate, identity.
            nn.init.normal_(self.role.weight, std=.12)
            nn.init.normal_(self.status.weight, std=.15)
            self.component_to_token = nn.Linear(64, 192, bias=False)
        if patches:
            width = 48 if tf_v2 else 32
            self.stem = nn.Linear(224, width)
            self.grid = nn.Linear(25*(width + 16) + 4*8, 192)
        else:
            self.stem = nn.Conv2d(224, 32, 1)
            self.local = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                       nn.Conv2d(32, 32, 3, padding=1))
            self.down = nn.Conv2d(48, 96, 3, stride=2)
            self.grid = nn.Linear(104, 192)
        self.event = nn.Linear(11, 32, bias=False)

    def _tokens(self, obs):
        identity = self.card(obs.card_id) + self.copy(self.card(obs.copy_id))
        components = obs.components.masked_fill(~obs.valid[:, :8, None, None], 0)
        members = self.member(components).sum(2)
        attrs = obs.attributes.masked_fill(~obs.valid[..., None], 0)
        if self.version == 1:
            rows = self.token(torch.cat((identity, attrs + F.pad(members, (0, 0, 0, 8))), -1))
        else:
            rows = self.token(torch.cat((identity, attrs), -1))
            rows = rows + F.pad(self.component_to_token(members), (0, 0, 0, 8))
        status = torch.stack(obs.visible_cards(), -1).to(rows.dtype)
        rows = rows + F.pad(self.status(status), (0, 0, 0, 8))
        rows = rows + self.role(self.roles).to(rows.dtype)
        located = (obs.valid & obs.located)[..., None]
        xy = obs.xy.masked_fill(~located, 0)
        pos = torch.cat((xy[..., :1]/9, xy[..., 1:]/16, located.float()), -1)
        # Bind status to identity before pooling. A purely linear sum would
        # give the CNN identical context for every four-card subset.
        rows = F.silu(rows + self.position(pos))
        return rows.masked_fill(~obs.valid[..., None], 0)

    def forward(self, obs, delta):
        def encode(marks):
            attrs = marks.features.masked_fill((marks.kind == 0)[..., None], 0)
            return torch.cat((self.entity(marks.kind), attrs), -1)

        # Bind each entity to its own team, age and geometry before summation.
        effects = self.effect(encode(obs.effects))
        trace = self.trace(encode(obs.traces)).masked_fill((obs.traces.kind == 0)[..., None], 0)
        dtype = effects.dtype
        if obs.areas is None:
            field = _paint(obs.effects, effects)
            skip = _paint(obs.effects, self.effect_skip(effects))
        else:
            # Encode each circle once. The shared MLP is evaluated before
            # overlapping areas are summed, keeping age, side and type bound.
            moving = torch.cat((effects, self.effect_skip(effects)), -1)
            moving = _paint(obs.effects, moving, layers=1)
            area = self.effect(encode(obs.areas))
            area = torch.cat((area, self.effect_skip(area)), -1)
            area = (obs.cover.to(dtype) @ area).unflatten(1, (65, 37))
            field = torch.cat((moving[..., :32], area[..., :32]), -1)
            skip = torch.cat((moving[..., 32:], area[..., 32:]), -1)
        x = torch.cat((_paint(obs.units, encode(obs.units).to(dtype)), field,
                       obs.maps.to(dtype), _paint(obs.traces, trace, layers=1)), -1)
        if self.patches:
            fine = torch.cat((F.silu(self.stem(x)), skip), -1)
            board = self.grid(_patches(fine, delta.to(fine.dtype)))
        else:
            fine = F.silu(self.stem(x.permute(0, 3, 1, 2)))
            fine = fine + self.local(fine)
            # Preserve both effect layers even when many units occupy the same site.
            fine = torch.cat((fine.permute(0, 2, 3, 1), skip), -1)
            grid = F.silu(self.down(fine.permute(0, 3, 1, 2))).permute(0, 2, 3, 1)
            board = self.grid(torch.cat((grid, delta.to(grid.dtype)), -1)).flatten(1, 2)
        # Do not average a single flash over the entire board. The local
        # pathway retains its location, the memory pathway sees its presence.
        events = self.event(trace.float().sum(1))
        return board, self._tokens(obs), fine, events
