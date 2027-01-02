"""Rows follow docs/networks/memento/ENTITY_TOKENS.md."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ...env._tables import CARD_ABILITY_OFFSET, _CRTBData, load_schema_v2
from ...env.schema import TABLES
from ..board_memento.encoder import _public_units
from ..board_player import _static_features
from ..recurrent_state import choose
from .frames import (ACTION, AREA, CARD, COMMAND, EVENT, GLOBAL, MEMORY, PROJECTILE, SKILL,
                     UNIT, elapsed, fields, gather, history, unpack_xy)


@dataclass
class Scene:
    valid: torch.Tensor
    xy: torch.Tensor
    located: torch.Tensor
    role: torch.Tensor
    hand: torch.Tensor
    card_id: torch.Tensor
    match: torch.Tensor
    paint: torch.Tensor
    own: torch.Tensor
    air: torch.Tensor
    radius: torch.Tensor

    def visible_cards(self):
        return self.match[:, :, :4].any(-1), self.match[:, :, 4]


def _ability_table():
    abilities = _CRTBData(TABLES).abilities
    props = torch.zeros(256, 2, dtype=torch.bool)
    for i, row in enumerate(load_schema_v2().v2_ability_to_table, CARD_ABILITY_OFFSET):
        ab = abilities[int(row)]
        props[i, 0] = bool(ab['resurrect_enemies'] or ab['resurrect_own'])
        props[i, 1] = ab['max_charges'] <= 0
    return props


def _form(identity, branch, high):
    return torch.where((identity == 124) & branch, 229 + high.long(), identity)


def _cards(obs, dyn, static):
    meta, hand, preview = dyn[:, 23], dyn[:, 1:5], dyn[:, 5:6]
    deck = (meta[:, 2:10]*256).round().long()
    base = (torch.cat((hand[..., 22], preview[..., 14]), 1)*256).round().long()
    valid = (obs.u[:, 1:6] & 65536) != 0
    match = (deck[:, :, None] == base[:, None]) & valid[:, None] & (base[:, None] != 0)
    held = match[:, :, :4].any(2)
    visible = held | match[..., 4]
    idx = match.int().argmax(2)
    shown = (obs.u[:, 1:6] & 65535).long().gather(1, idx)
    known = visible & (shown != 0)
    current = torch.where(known, shown, deck)
    h = gather(hand, idx.clamp_max(3)).masked_fill(~held[..., None], 0)
    p = preview.masked_fill(~match[:, :, 4:5], 0)
    resolved = h[..., 23].bool()
    cost_known = resolved | (match[..., 4] & known)
    copied = resolved & h[..., 13].bool()
    branch = resolved & h[..., 15].bool()
    form = _form(current, branch, h[..., 16].bool())
    bits = (obs.u[:, 176, None] >> idx) & 1
    spell = (obs.u[:, 176, None] >> (idx + 12)) & 1
    values = fields(
        meta[:, 10:18], held, match[..., 4], known,
        h[..., 0]*resolved + p[..., 1]*cost_known, cost_known, h[..., 1], h[..., 2], held,
        bits*held, obs.clicked.gather(1, idx.clamp_max(3)) & held,
        obs.options.gather(1, idx) & held, h[..., 5]+p[..., 4], h[..., 6]+p[..., 11],
        torch.where(held, spell, static[form, 3]), h[..., 8]+p[..., 6], h[..., 9]+p[..., 7],
        h[..., 10]+p[..., 8], h[..., 11], h[..., 12]+p[..., 9], h[..., 18]+p[..., 10],
        h[..., 20]+p[..., 12], h[..., 21]+p[..., 13], h[..., 13]+p[..., 15], h[..., 14]*copied,
        h[..., 24]*copied, h[..., 15], h[..., 16]*branch, resolved, copied, branch, cost_known)
    return deck, current*(current != deck), form, values, match


def _actions(records, lag):
    slot, tile, clicked, cost, shape, even, recorded, base, flags = records.unbind(-1)
    played = (slot >= 1) & (slot <= 4)
    click = (slot != 0) & recorded.bool()
    old = (lag > 0) & click
    copy, variant, high, evo = ((flags >> i) & 1 for i in range(4))
    values = fields(recorded, (slot == 0) & recorded.bool(), played, slot >= 5,
                    cost*.1, shape*.25*played, even, copy, variant, high*variant, evo,
                    base != 0, elapsed((lag+1)*.25)*click, click, (1-lag*.25)*old, old)
    form = _form(clicked.long(), variant.bool(), high.bool()) * played
    xy = torch.stack((tile % 18, tile // 18), -1)*1000 + 500*(1-even[..., None])
    return values, clicked, base*(base != clicked), form, xy, played, click


def _physical_values(objects, deploy):
    rows, role = objects.raw, objects.role
    a0, loc, radius, age, bits = rows[..., :5].unbind(-1)
    kind = (a0 & 65535).long()
    flag = ((a0 >> 16) & 1).bool()
    data = rows[..., 2:].contiguous().view(torch.uint8).float() / 127
    rider = data[..., 30] > 0
    deploy_time = deploy[kind]
    unit = torch.cat((torch.zeros_like(data[..., :3]), data[..., 3:32],
                      (elapsed(data[..., 32]*30)*data[..., 33])[..., None], data[..., 33:34],
                      data[..., 34:]*rider[..., None],
                      torch.stack((flag, (data[..., 32] >= 1) & data[..., 33].bool(),
                                   elapsed(deploy_time), deploy_time > 0, rider), -1)), -1)
    span = (age-1).clamp_min(0)
    known, saturated = age > 0, span >= 600
    duration = elapsed(span*.05)
    low = bits & 65535
    first, second, air, process, area = (((bits >> i) & 1).bool() for i in range(16, 21))
    moving = role == PROJECTILE
    ball = fields(flag, radius*.0002, duration, known, saturated,
                  moving & ~(first | second), moving & first, moving & second,
                  low*.0002*(moving & ~second), moving & ~second)
    birth = low + span
    recent = known & (birth < 5)
    event = fields(flag, first, second, ~(first | second), ~(air | process | area),
                   air, process, area, low*.2, duration, known, saturated, recent, birth*.2*recent)
    values = choose(role == UNIT, F.pad(unit, (0, 19)), choose(role == EVENT, event, ball))
    own = torch.where(role == UNIT, data[..., 3] > 0, flag)
    return values, kind, unpack_xy(loc), own, flag, torch.where(role == AREA, radius, 0)


def _assemble(semantic, physical):
    return torch.cat((semantic[:, :16], physical, semantic[:, 16:]), 1)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        static, members, ids = _static_features(tf_v2=True, with_ids=True)
        self.register_buffer('static', static.clone(), persistent=False)
        self.register_buffer('members', members.roll(-1, -1), persistent=False)
        self.register_buffer('part_ids', ids.clone(), persistent=False)
        self.register_buffer('deploy', _public_units()[0].clone(), persistent=False)
        self.register_buffer('ability', _ability_table(), persistent=False)
        self.register_buffer('towers', torch.tensor([1, 0, 2, 4, 3, 5]), persistent=False)
        self.register_buffer('lags', torch.tensor([[0, 4, 3, 2, 1]]), persistent=False)
        roles = [GLOBAL] + [CARD]*8 + [SKILL]*2 + [ACTION] + [COMMAND]*4 + [ACTION]*4
        self.register_buffer('roles', torch.tensor(roles), persistent=False)
        self.card = nn.Embedding(256, 32, padding_idx=0)
        self.object = nn.Embedding(1536, 32, padding_idx=0)
        self.project = nn.Parameter(torch.empty(9, 64, 64))
        self.part = nn.Linear(33, 32, bias=False)
        self.input = nn.Linear(192, 256, bias=False)
        self.position = nn.Linear(5, 256, bias=False)
        self.role = nn.Embedding(MEMORY+1, 256)
        self.norm = nn.RMSNorm(256, eps=1e-6)

    def semantics(self, obs, dyn, records):
        u, flip = obs.u, obs.direction < 0
        g, meta = dyn[:, 0], dyn[:, 23]
        towers = torch.stack((u[:, 179:185]*.0002, g[:, 16:22]), 1)
        towers = choose(flip, towers.index_select(2, self.towers), towers)
        glob = torch.cat((g[:, :1], g[:, 41:42], g[:, 1:5], g[:, 6:7],
                          u[:, 186:187]*.00001, g[:, 12:16], towers.flatten(1)), 1)
        glob = F.pad(glob, (0, 40))[:, None]
        deck, other, form, cards, match = _cards(obs, dyn, self.static)
        ability = (u[:, 9:11] & 65535).long()
        sk = dyn[:, 9:11]
        source = (sk[..., 24]*256).round().long()
        souls, unlimited = self.ability[ability].unbind(-1)
        seen = sk[..., 1].bool()
        has_souls = souls & seen
        charges = seen & sk[..., 25].bool()
        skills = fields(sk[..., 0], seen, source > 0, sk[..., 22], obs.options[:, 4:], sk[..., 3],
                        sk[..., 5], sk[..., 6], sk[..., 9]*seen, sk[..., 10]*seen, sk[..., 20]*seen,
                        sk[..., 11]*has_souls, has_souls, charges, unlimited,
                        sk[..., 26]*(charges & ~unlimited), sk[..., 27]*charges)
        acts, clicked, base, action_form, action_xy, played, click = _actions(records, self.lags)
        cmd = dyn[:, 11:15]
        pending = (u[:, 11:15] & 65535).long()
        commands = fields(cmd[..., 10], cmd[..., 4], cmd[..., 8], cmd[..., 9], cmd[..., 12])
        def join(global_, card, skill, action, command):
            return torch.cat((global_, card, skill, action[:, :1], command, action[:, 1:]), 1)
        values = join(glob, cards, skills, acts, commands)
        tower = (meta[:, :2]*256).round().long()
        main = join(tower[:, :1], deck, ability, clicked, pending)
        extra = join(tower[:, 1:], other, source, base, torch.zeros_like(pending))
        effect = join(torch.zeros_like(tower[:, :1]), form, torch.zeros_like(ability),
                      action_form, pending * (cmd[..., 10] == 0))
        active = ((u[:, 9:15] & 65536) != 0) & (dyn[:, 9:15, 0] != 0)
        valid = join(torch.ones_like(deck[:, :1], dtype=torch.bool), deck != 0,
                     active[:, :2], click, active[:, 2:])
        valid[:, 11] = True
        placed = (u[:, 336:342] != -1) & active
        coord = unpack_xy(u[:, 336:342], flip)
        xy = torch.cat((coord.new_zeros((len(u), 9, 2)), coord[:, :2],
                        action_xy[:, :1], coord[:, 2:], action_xy[:, 1:]), 1)
        located = torch.cat((torch.zeros_like(valid[:, :9]), placed[:, :2],
                             played[:, :1], placed[:, 2:], played[:, 1:]), 1)
        paint = torch.cat((played[:, :1], cmd[..., 10] == 0), 1)
        return values, main, extra, effect, valid, xy, located, deck, match, paint

    def forward(self, obs, state, reset):
        u = obs.u
        dyn = u[:, 384:1152].contiguous().view(torch.bfloat16).view(-1, 24, 64).float()
        objects, records, nxt = history(obs, dyn, state, reset)
        sem, main, extra, effect, sv, coord, sl, deck, match, paint = self.semantics(obs, dyn, records)
        phys, kind, point, own, air, radius = _physical_values(objects, self.deploy)
        parts = F.silu(self.part(self.members) + self.object(self.part_ids))
        composition = (parts * (self.part_ids[..., None] != 0)).sum(1)
        card = torch.cat((self.card(main), self.card(extra), self.static[effect], composition[effect]), -1)
        obj = F.pad(self.object(kind), (0, 96))
        role = _assemble(self.roles[None].expand(len(u), -1), objects.role)
        features = _assemble(sem, phys)
        projected = F.linear(features, self.project.flatten(0, 1)).unflatten(-1, (9, 64))
        numeric = projected.gather(2, role[..., None, None].expand(-1, -1, 1, 64)).squeeze(2)
        x = self.input(torch.cat((F.silu(numeric), _assemble(card, obj)), -1))
        valid = _assemble(sv, objects.valid)
        located = _assemble(sl, objects.valid) & valid
        xy = _assemble(coord, point).masked_fill(~located[..., None], 0)
        age = _assemble(F.pad(self.lags[:, 1:].expand(len(u), -1), (16, 0)), objects.history.long())
        pos = torch.stack(((xy[..., 0]/9000-1)*located, (xy[..., 1]/16000-1)*located,
                           located, age > 0, elapsed(age*.25)), -1)
        z = self.norm((x + self.position(pos)).float() + self.role(role))
        n = 16 + objects.current
        live = valid[:, :n] & (age[:, :n] == 0)
        hand = match[:, :, :4].int().argmax(1)
        scene = Scene(live, xy, located, role[:, :n], hand, deck, match, paint,
                      own[:, :n-16], air[:, :n-16], radius[:, :n-16])
        return z, valid, scene, nxt
