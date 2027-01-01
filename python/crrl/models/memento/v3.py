"""Memento v3. Read a single public frame, write memory, then decide.

The scene encoder has 20 semantic, 48 entity, 12 region and four summary
slots. The decision stack receives the original 80 contextual slots and two
GRU reads. Fine spatial features stay at the original action resolution.
"""
import torch
from torch.nn import functional as F

from ..apex_deploy import _xy
from ..legacy_v3 import field
from ..primitives import attention, rms
from ..spatial import splat_weights
from . import Actor as Memento, V2_WIDTH


def unified_shapes(base):
    p = {k: v for k, v in base.items() if not k.startswith(('1_entity/', '3_plan/'))}
    p.update({
        'grid32/input': (32, 32),  # current field 16, local 8 and density 8
        'memory/visual': (8, 128),
        'memory/cards': (192, 192), 'memory/entities': (128, 192),
        'memory/region': (12, 128), 'memory/board': (128, 192),
        'memory/summary': (4, 192),
        'memory/x': (4 * 192 + 128, 3 * V2_WIDTH),
        'memory/h': (V2_WIDTH, 3 * V2_WIDTH),
        'memory/bias': (3 * V2_WIDTH,), 'memory/planner': (V2_WIDTH, 2 * 192),
    })
    for stage in ('encode', 'decide'):
        for layer in range(2):
            s = f'3_plan/{stage}/{layer}/'
            p.update({s+'n1': (192,), s+'qkv': (192, 576), s+'o': (192, 192),
                      s+'n2': (192,), s+'gate_up': (192, 768), s+'down': (384, 192)})
        p[f'3_plan/{stage}/final_n'] = (192,)
    return p


def visible_features(headers, dynamic, static, now):
    """Elapsed time is relative to the delayed picture, never the submit tick.

    Age code 1 means freshly visible. Unknown matches have no clock. Estimate
    progress from the public duration and the elapsed visible ticks, never
    the engine's internal countdown. F[16] remains the actual visible flag.
    """
    code = (headers >> 19) & 4095
    known = code > 0
    ticks = (code - 1).clamp_min(0).float()
    nominal = (static[..., 13] * 100.).round()  # normalized by 5000 ms, one tick = 50 ms
    deploying = known & (dynamic[..., 16] > 0) & (nominal > 0)
    progress = (ticks / nominal.clamp_min(1)).clamp_max(1) * deploying
    xy, located = now
    x, y = xy.masked_fill(~located[..., None], 0.).unbind(-1)
    return torch.stack((x / 9, y / 32, located, known, (ticks / 5).clamp_max(1),
                        (ticks / 100).clamp_max(1), deploying, progress), -1)


def stack(x, mask, stage, p, lin, mode):
    for layer in range(2):
        k = f'3_plan/{stage}/{layer}/'
        qkv = lin(rms(x, p[k+'n1']), k+'qkv').chunk(3, -1)
        x = x + .5 * lin(attention(*qkv, mask, 4, mode), k+'o')
        gate, up = lin(rms(x, p[k+'n2']), k+'gate_up').chunk(2, -1)
        x = x + .5 * lin(F.silu(gate) * up, k+'down')
    return rms(x, p[f'3_plan/{stage}/final_n']).masked_fill(~mask[..., None], 0)


class Actor(Memento):
    history_width = V2_WIDTH
    visible_age = True
    memory_tasks = frozenset(('opp_deck', 'opp_cycle', 'opp_elixir', 'self_cycle'))

    def _scene(self, u, f, x, dv, locations, state, use, p, lin, embedding, last):
        # Project entities once. Attention over the unified sequence replaces
        # the old entity-only attention and the four standalone pooling queries.
        headers = u[:, 40:88]
        ev = ((headers & 65536) != 0) & dv[:, :1]
        ids = (headers & 65535).masked_fill(~ev, 0).long()
        now = _xy(u[:, 192:240], ev)
        dyn, static = f[:, 40:88], self.static[ids]
        e = lin(torch.cat((dyn, static, embedding(ids)), -1), '0_input/ent_in')
        e = e + lin(visible_features(headers, dyn, static, now), 'memory/visual')
        e = rms(e).masked_fill(~ev[..., None], 0)
        weights = splat_weights(*now)
        tag = field.tags(ids, dyn, ev, now[1])
        current = field.raster(tag, weights, lin(e, 'grid32/send'))
        fine, entities, regions = field.spatial(
            x, e, weights, locations, current, (), self.terrain, p, lin, self.mode)
        cards = rms(x[:, :20])
        tokens = torch.cat((
            cards + lin(cards, 'memory/cards'),
            lin(entities, 'memory/entities'),
            lin(rms(regions + p['memory/region']), 'memory/board'),
            p['memory/summary'].expand(len(x), -1, -1)), 1)
        valid = torch.cat((dv[:, :20], ev, dv[:, :1].expand(-1, 16)), 1)
        encoded = stack(tokens, valid, 'encode', p, lin, self.mode)
        return encoded[:, :80], valid[:, :80], encoded[:, 80:].flatten(1), fine, None, {}

    def _decision(self, x, dv, read, detail, p, lin):
        memory = rms(read.unflatten(-1, (2, 192)))
        tokens = torch.cat((x, memory), 1)
        valid = torch.cat((dv, dv[:, :1].expand(-1, 2)), 1)
        return stack(tokens, valid, 'decide', p, lin, self.mode)
