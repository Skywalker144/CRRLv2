"""Legacy v3 FP32 master layout. Based on ../_parameters.py, CR-Kata-v2 (MIT).
Copyright (c) 2026 chen-006. See THIRD_PARTY_NOTICES.md and LICENSE-MIT.upstream.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from .._parameters import AUX_DIMS, _actor_parameters

PROFILE = 'legacy_v3'
STATE = {
    'h_inv': ([160], torch.float32),
    'hist_tag': ([48], torch.int32),
    'hist_xy': ([48], torch.int32),
    'hist_val': ([48, 8], torch.float32),
    'last_card': ([4], torch.int32),
    'ready': ([], torch.bool),
    'echo': ([7], torch.int32),
    'orientation': ([], torch.int32),
}


@dataclass(frozen=True)
class Config:
    name: str = PROFILE
    n_dec = 21
    d_plan = 192
    plan_layers = 2
    plan_heads = 4
    plan_ff = 384
    d_ent = 128
    ent_layers = 2
    ent_heads = 4
    ent_ff = 256
    c_tile = 16


def public_shapes():
    p = _actor_parameters(Config(), None)
    for key in ('0_input/dec_slots', '4_heads/tile_film', '4_heads/tile_local'):
        del p[key]
    p.update({
        '0_input/role': (7, 192), '0_input/base': (128, 192), '0_input/flags': (16, 192),
        'grid32/send': (128, 16), 'grid32/geo': (12, 8), 'grid32/aux': (192, 8),
        'grid32/input': (48, 32), 'grid32/down': (32, 64), 'grid32/up': (64, 32),
        'grid32/d1/conv': (3, 2, 64, 64), 'grid32/d2/conv': (3, 2, 64, 64),
        'grid32/fine/conv': (3, 2, 32, 32), 'grid32/read': (32, 128),
        'grid32/coarse': (64, 128),
        'gru/inv/x': (576, 480), 'gru/inv/h': (160, 480), 'gru/inv/bias': (480,),
        'gru/planner': (160, 192),
        '4_heads/odd': (32, 16), '4_heads/even': (32, 16),
        '4_heads/global': (192, 192), '4_heads/query': (192, 16),
        '4_heads/opt_u_proj': (32, 192), '4_heads/opt_tval_proj': (8, 192),
    })
    return p


def initialize(seed, enabled, wait_bias_init, *, memory_tasks=(), history_width=160):
    rng = np.random.default_rng(seed)
    aux = np.random.Generator(np.random.PCG64(seed).jumped())
    params = {}

    def normal(gen, shape, sigma):
        values = gen.standard_normal(shape, dtype=np.float32) * np.float32(sigma)
        return torch.from_numpy(values)

    for key, shape in public_shapes().items():
        if key == '4_heads/wait_bias':
            w = torch.full(shape, float(wait_bias_init))
        elif key in ('4_heads/home_half', 'gru/planner', 'gru/inv/bias'):
            w = torch.zeros(shape)
        elif len(shape) == 1:
            w = torch.ones(shape)
        elif key == '0_input/role':
            w = normal(rng, shape, .35 / math.sqrt(192))
        elif key == '0_input/ids':
            w = normal(rng, shape, .5)
        else:
            half = (key.startswith(('grid32/', 'gru/')) or key.endswith(
                ('/o', '/so', '/co', '/down', '/pair_w')))
            scale = .25 if key == '4_heads/act_out' else .5 if half else 1.
            fan = 9 * shape[2] if key.endswith('/conv') else shape[0]
            w = normal(rng, shape, scale / math.sqrt(fan))
        params[key] = nn.Parameter(w)
    for name in sorted(enabled):
        width = history_width if name in memory_tasks else 192
        params['aux/' + name] = nn.Parameter(normal(aux, (width, AUX_DIMS[name]), .25 / math.sqrt(width)))
    return nn.ParameterDict(params)
