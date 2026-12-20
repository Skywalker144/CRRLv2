"""FP32 master trees adapted from chen-006 train_cr/model.py and critic.py (MIT)."""
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

N_ECON, N_TVAL = 20, 4

@dataclass(frozen=True)
class ApexConfig:
    name: str = "apex_18m_7way"
    n_ent = 48
    n_dec = 24
    n_recent = 16
    n_aux_xy = 30
    n_coarse = 12
    d_ent = 512
    ent_layers = 3
    ent_heads = 4
    ent_ff = 1024
    grid_c = 256
    grid_blocks_per_ex = 1
    grid_ff_mult = 2
    d_plan = 512
    plan_layers = 2
    plan_heads = 4
    plan_ff = 1280
    c_tile = 32
    c_cf = 16
    use_fine_sym_dw = True
    cap_act = 8.0
    cap_tile = 10.0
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
        profiles = {
            "apex_6m": (288, 128, 24),
            "apex_10m": (352, 192, 24),
            "apex_18m": (512, 256, 32),
            "apex_18m_7way": (512, 256, 32),
        }
        if self.name not in profiles:
            raise ValueError(self.name)
        d, c, tile = profiles[self.name]
        for key, value in dict(d_ent=d, d_plan=d, ent_ff=2*d, plan_ff=5*d//2,
                               grid_c=c, c_tile=tile).items():
            object.__setattr__(self, key, value)
        if self.name == "apex_18m":
            object.__setattr__(self, "name", "apex_18m_7way")


AUX_KEYS = frozenset(("2_grid/aux_spatial_half", "4_heads/aux_val", "4_heads/aux_belief"))
WAIT_BIAS_INIT = 2.75
ALPHA_PHYS_INIT = np.array([
    [0.4, 0.8, 0.4, 0.0, -1.0, 0.0, 1.2, 0.6, 1.0, 0.0, 0.0, -1.5, 0.4, 0.0, 0.0, 0.0],
    [6.0, 6.0, 5.0, -3.5, 1.5, 2.5, 3.5, 1.5, 2.5, 3.5, 4.5, -2.0, 0.0, -3.5, 0.0, 0.0],
], dtype=np.float32)
def _actor_parameters(cfg: ApexConfig, rng: np.random.Generator | None, *, use_action_prior=True):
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
    add("0_input/rec_in", 192, cfg.d_ent)

    add("1_entity/pair_w", 12, cfg.ent_layers * cfg.ent_heads, scale=0.5)
    for i in range(cfg.ent_layers):
        k = f"1_entity/{i}"
        ones(k + "/n1", cfg.d_ent)
        add(k + "/qkv", cfg.d_ent, 3 * cfg.d_ent)
        add(k + "/o", cfg.d_ent, cfg.d_ent, scale=0.5)
        ones(k + "/n2", cfg.d_ent)
        add(k + "/gate_up", cfg.d_ent, 2 * cfg.ent_ff)
        add(k + "/down", cfg.ent_ff, cfg.d_ent, scale=0.5)
    ones("1_entity/final_n", cfg.d_ent)

    cg = cfg.grid_c
    ch = cg // 2
    add("2_grid/geo_in_half", 2 * (2 * 12), ch, scale=0.5)
    add("2_grid/aux_dec_send", cfg.d_plan, ch, scale=0.5)
    add("2_grid/aux_rec_send", cfg.d_ent, ch, scale=0.5)
    add("2_grid/aux_dec_get", ch, cfg.d_plan, scale=0.5)
    add("2_grid/aux_rec_get", ch, cfg.d_ent, scale=0.5)
    for ex in range(2):
        add(f"2_grid/ex{ex}_send", cfg.d_ent, ch)
        add(f"2_grid/ex{ex}_send20", cfg.d_ent, ch)
        add(f"2_grid/ex{ex}_get", ch, cfg.d_ent, scale=0.5)
        for bi in range(cfg.grid_blocks_per_ex):
            bk = f"2_grid/ex{ex}_b{bi}"
            ones(bk + "/n1_half", ch)
            add(bk + "/conv_half", 3, 3, cg, ch, scale=0.5)
            ones(bk + "/n2_half", ch)
            ff_h = (cg * cfg.grid_ff_mult) // 2
            add(bk + "/gate_half", cg, ff_h)
            add(bk + "/up_half", cg, ff_h)
            add(bk + "/down_half", 2 * ff_h, ch, scale=0.5)
        ones(f"2_grid/ex{ex}_lb_n_half", ch)
        add(f"2_grid/ex{ex}_lb_v4_same", 4, 4, scale=0.5)
        add(f"2_grid/ex{ex}_lb_v4_opp", 4, 4, scale=0.5)
        add(f"2_grid/ex{ex}_lb_own_half", cg, ch, scale=0.35)
        add(f"2_grid/ex{ex}_lb_opp_half", cg, ch, scale=0.35)
        add(f"2_grid/ex{ex}_lb_row_half", cg, ch, scale=0.35)
    ones("2_grid/final_n_half", ch)
    add("2_grid/coarse_proj", cg, cfg.d_ent)
    if rng is None:
        p["2_grid/up_half"] = (cg, 2 * cfg.c_tile)
    else:
        base = rng.standard_normal((cg, cfg.c_tile)) * (1.0 / math.sqrt(cg))
        n0, n1 = rng.standard_normal((2, cg, cfg.c_tile)) * (0.05 / math.sqrt(cg))
        p["2_grid/up_half"] = np.concatenate((base + n0, base + n1), axis=1).astype(np.float32)
    add("2_grid/aux_spatial_half", cg, 4, scale=0.25)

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
    if cfg.use_fine_sym_dw:
        add("4_heads/fine_sym_dw", 3, 2, 1, ct, scale=0.5)
    add("4_heads/tile_film", cfg.d_plan, 3 * ct, scale=0.4)
    add("4_heads/tile_local", ct, ct)
    add("4_heads/cf_proj", 2, cfg.c_cf, ct, scale=0.5)
    p["4_heads/alpha_phys"] = ALPHA_PHYS_INIT.shape if rng is None else ALPHA_PHYS_INIT.copy()
    zeros("4_heads/home_half", 32, 9)

    # Unified 7-way action head [WAIT, hand0..3, abil0..1]
    add("4_heads/opt_u_proj", ct, cfg.d_plan, scale=0.5)
    add("4_heads/opt_cf_proj", 2, 2 * cfg.c_cf, cfg.d_plan, scale=0.5)
    add("4_heads/opt_tval_proj", 2, N_TVAL, cfg.d_plan, scale=0.5)
    add("4_heads/econ_proj", N_ECON, cfg.d_plan, scale=0.5)
    add("4_heads/wait_w1", 3 * cfg.d_plan, cfg.d_plan, scale=0.5)
    add("4_heads/wait_w2", cfg.d_plan, cfg.d_plan, scale=0.5)
    add("4_heads/act_compare", 2 * cfg.d_plan, cfg.d_plan)
    add("4_heads/act_out", cfg.d_plan, 1, scale=0.25)
    p["4_heads/wait_bias"] = (1,) if rng is None else np.array([WAIT_BIAS_INIT if use_action_prior else 0.], dtype=np.float32)

    add("4_heads/aux_val", cfg.d_plan, 54, scale=0.25)
    add("4_heads/aux_belief", cfg.d_plan, 288, scale=0.25)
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
    add("3_out/heads", bw, 105, scale=0.25)
    return p
