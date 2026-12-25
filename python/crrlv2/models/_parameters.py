"""FP32 master trees adapted from chen-006 train_cr/model.py and critic.py (MIT)."""
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

N_ECON, N_TVAL = 20, 4

@dataclass(frozen=True)
class ApexConfig:
    name: str = "rs_3m_gru"
    n_ent = 48
    n_dec = 16
    n_coarse = 12
    d_ent = 512
    ent_layers = 3
    ent_heads = 4
    ent_ff = 1024
    grid_c = 256
    d_plan = 512
    plan_layers = 2
    plan_heads = 4
    plan_ff = 1280
    c_tile = 32
    crit_n_tok = 80
    crit_d = 256
    crit_layers = 2
    crit_heads = 2
    crit_ff = 768
    crit_bro_blocks = 3
    crit_bro_w = 768
    crit_mode = "duallane"
    bf16_act = True


    def __post_init__(self):
        if self.name not in ("rs_3m_gru", "rs_10m_gru"):
            raise ValueError(self.name)
        d, tile, layers = (192, 16, 2) if self.name == "rs_3m_gru" else (352, 24, 3)
        for key, value in dict(d_ent=d, d_plan=d, ent_ff=2*d, plan_ff=5*d//2,
                               grid_c=64, c_tile=tile, ent_layers=layers).items():
            object.__setattr__(self, key, value)


AUX_DIMS = dict(value=51, opp_deck=124, opp_cycle=124*5, opp_elixir=21, self_cycle=6)
AUX_KEYS = frozenset('aux/'+key for key in AUX_DIMS)
WAIT_BIAS_INIT = 0.


def _actor_parameters(cfg: ApexConfig, rng: np.random.Generator | None, *, wait_bias_init=WAIT_BIAS_INIT):
    p: dict[str, Any] = {}

    def add(k: str, *shape: int, scale: float = 1.0):
        if rng is None:
            p[k] = shape
            return
        fan = math.prod(shape[:-1]) if len(shape) >= 2 else shape[0]
        p[k] = (rng.standard_normal(shape) * (scale / math.sqrt(max(fan, 1)))).astype(np.float32)

    def ones(k: str, *shape: int):
        p[k] = shape if rng is None else np.ones(shape, dtype=np.float32)

    def zeros(k: str, *shape: int):
        p[k] = shape if rng is None else np.zeros(shape, dtype=np.float32)

    add("0_input/ids", 2048, 64, scale=4.0)
    add("0_input/ent_in", 192, cfg.d_ent)
    add("0_input/dec_in", 192, cfg.d_plan)
    add("0_input/dec_slots", cfg.n_dec, cfg.d_plan, scale=0.35)

    add("1_entity/pair_w", 7, cfg.ent_layers * cfg.ent_heads, scale=0.5)
    for i in range(cfg.ent_layers):
        k = f"1_entity/{i}"
        ones(k + "/n1", cfg.d_ent)
        add(k + "/qkv", cfg.d_ent, 3 * cfg.d_ent)
        add(k + "/o", cfg.d_ent, cfg.d_ent, scale=0.5)
        ones(k + "/n2", cfg.d_ent)
        add(k + "/gate_up", cfg.d_ent, 2 * cfg.ent_ff)
        add(k + "/down", cfg.ent_ff, cfg.d_ent, scale=0.5)
    ones("1_entity/final_n", cfg.d_ent)

    add("3_plan/mem_kv", cfg.d_ent, 2 * cfg.d_plan)
    for i in range(cfg.plan_layers):
        k = f"3_plan/{i}"
        ones(k + "/n1", cfg.d_plan)
        add(k + "/sqkv", cfg.d_plan, 3 * cfg.d_plan)
        add(k + "/so", cfg.d_plan, cfg.d_plan, scale=0.5)
        ones(k + "/n2", cfg.d_plan)
        add(k + "/cq", cfg.d_plan, cfg.d_plan)
        add(k + "/co", cfg.d_plan, cfg.d_plan, scale=0.5)
        ones(k + "/n3", cfg.d_plan)
        add(k + "/gate_up", cfg.d_plan, 2 * cfg.plan_ff)
        add(k + "/down", cfg.plan_ff, cfg.d_plan, scale=0.5)
    ones("3_plan/final_n", cfg.d_plan)

    ct = cfg.c_tile
    add("4_heads/tile_film", cfg.d_plan, 3 * ct, scale=0.4)
    add("4_heads/tile_local", ct, ct)
    zeros("4_heads/home_half", 32, 9)

    # Unified 7-way action head [WAIT, hand0..3, abil0..1]
    add("4_heads/opt_u_proj", ct, cfg.d_plan, scale=0.5)
    add("4_heads/opt_tval_proj", 2, N_TVAL, cfg.d_plan, scale=0.5)
    add("4_heads/econ_proj", N_ECON, cfg.d_plan, scale=0.5)
    add("4_heads/wait_w1", 3 * cfg.d_plan, cfg.d_plan, scale=0.5)
    add("4_heads/wait_w2", cfg.d_plan, cfg.d_plan, scale=0.5)
    add("4_heads/act_compare", 2 * cfg.d_plan, cfg.d_plan)
    add("4_heads/act_out", cfg.d_plan, 1, scale=0.25)
    p["4_heads/wait_bias"] = (1,) if rng is None else np.array([wait_bias_init], dtype=np.float32)

    return p


def init_critic(cfg: ApexConfig, rng: np.random.Generator) -> dict[str, np.ndarray]:
    p: dict[str, np.ndarray] = {}

    def add(k: str, *shape: int, scale: float = 1.0):
        fan = math.prod(shape[:-1]) if len(shape) >= 2 else shape[0]
        p[k] = (rng.standard_normal(shape) * (scale / math.sqrt(max(fan, 1)))).astype(np.float32)

    def ones(k: str, *shape: int):
        p[k] = np.ones(shape, dtype=np.float32)

    dc = cfg.crit_d
    bw = cfg.crit_bro_w
    add("0_input/ids", 2048, 64, scale=4.0)
    add("0_input/tok_in", 192, dc)
    add("0_input/role_emb", 17, dc, scale=0.25)


    for i in range(cfg.crit_layers):
        k = f"1_enc/{i}"
        ones(k + "/n1", dc)
        add(k + "/qkv", dc, 3 * dc)
        add(k + "/o", dc, dc, scale=0.5)
        ones(k + "/n2", dc)
        add(k + "/gate_up", dc, 2 * cfg.crit_ff)
        add(k + "/down", cfg.crit_ff, dc, scale=0.5)
    # Shared lane projection, applied once before attention.
    ones("1_enc/lane_n", dc)
    add("1_enc/lane_proj", 4 * dc, dc, scale=0.8)
    ones("1_enc/final_n", dc)

    stem_in = 6 * dc
    add("2_bro/stem", stem_in, bw)
    for i in range(cfg.crit_bro_blocks):
        k = f"2_bro/{i}"
        ones(k + "/n1", bw)
        add(k + "/w1", bw, bw)
        ones(k + "/n2", bw)
        add(k + "/w2", bw, bw, scale=0.5)
    ones("2_bro/final_n", bw)
    add("3_out/heads", bw, 52, scale=0.25)
    return p
