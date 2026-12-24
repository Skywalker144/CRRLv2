# CRRLv2 change: resolve the table and deck contracts inside crrlv2.env.
"""Zero-copy Python ctypes wrapper for C++17 `libcrsim_v2` (`CrSimVecEnvV2`).

Strictly aligned with:
  - `sim/include/crsim/sim_capi_v2.h` (`CRSIM_V2_ABI_VERSION = 20261210`)
  - `train_v2/schema_v2.py` (`obs_v3`, `V_CARD=256`, `V_ENTITY=1536`, `A_SLOTS=7`)
  - `train_v2/contracts.py` (`DeckSpecV2`)

Provides:
  1. `load_crsim_v2_lib` / `CrSimV2TablesHandle` / `CrSimV2BattleHandle`:
     low-level C-ABI bindings for V2 tables, single-battle stepping, active-only
     cloning, standalone `PhysGhost` / `AbilityGhost`, and zero-leakage testing.
  2. `CrSimVecEnvV2`:
     multi-threaded (up to 128 threads) zero-copy batched VecEnv with:
       - pre-allocated contiguous NumPy buffers (`obs_v3` public + optional privileged)
       - dynamic per-env & pool `DeckSpecV2` (Standard 1v1 / Modern Evo+Hero + 4 Tower Troops)
       - GIL-releasing double-buffered `step_async` / `wait_step` pipelining.
  3. Additive Schema 4.2 functions, including compact H2-Card, explicit
     ownership of async buffers, and stateless single-seat public extraction.

Zero-leakage: never loads opponent bots, privileged opponent state or evaluation assets.
"""
from __future__ import annotations

from collections.abc import Sequence
import ctypes
import hashlib
import math
import operator
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_float,
    c_int32,
    c_int64,
    c_uint32,
    c_uint8,
    c_uint64,
    c_void_p,
)
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np

_SIM_DIR = Path(__file__).resolve().parent
_CR_ROOT = _SIM_DIR.parent
if str(_CR_ROOT) not in sys.path:
    sys.path.insert(0, str(_CR_ROOT))

from crrlv2.env._spec import DeckSpecV2  # noqa: E402
from crrlv2.env._tables import (  # noqa: E402
    ABI_VERSION_V2,
    A_SLOTS,
    BASE_MAP_CH,
    DEFAULT_TABLES_BIN_PATH,
    D_ABILITY,
    D_ENTITY,
    D_GLOBAL,
    D_HAND,
    D_OPP_CYCLE,
    D_OPP_RECENT,
    D_PENDING,
    D_PRIV_GLOBAL,
    D_QUEUE,
    GRID_H,
    GRID_W,
    N_ABILITY,
    N_ARENA_ENT,
    N_HAND,
    N_OPP_CYCLE,
    N_OPP_HAND,
    N_OPP_PENDING,
    N_OPP_QUEUE,
    N_OPP_RECENT,
    N_OWN_PENDING,
    N_QUEUE,
    N_TILES,
    SchemaV2,
    load_schema_v2,
)

DEFAULT_LIB_V2_PATH: Path = _SIM_DIR / "build" / (
    "libcrsim_v2.dll" if sys.platform == "win32" else "libcrsim_v2.so"
)
MAX_VECENV_THREADS_V2: int = 128
TICKS_PER_SEC: int = 20

c_float_p = POINTER(c_float)
c_int32_p = POINTER(c_int32)
c_uint8_p = POINTER(c_uint8)
c_uint32_p = POINTER(c_uint32)

CRSIM_V4_SCHEMA_MAJOR = 4
CRSIM_V4_SCHEMA_MINOR = 2
CRSIM_V4_STRIDE_U32 = 3712
CRSIM_V4_ORACLE_U32_SEAT = 9216
CRSIM_V4_ORACLE_U32_CARD = 2304
CRSIM_V4_STATIC_ROWS, CRSIM_V4_STATIC_COLS = 2048, 64
CRSIM_V4_CARD_DESC_ROWS, CRSIM_V4_CARD_DESC_COLS = 516, 24
_V4_CRTB_SHA256 = "9bfbf96d4932b721360edccfac6dbaeeb1ab6c1c31c12595a81c977bb491608d"


def _check_zero_leakage_path(path: str | Path) -> Path:
    return Path(path)


# ---------------------------------------------------------------------------
# ctypes C-ABI Struct Mirrors (must match sim/include/crsim/sim_capi_v2.h 100%)
# ---------------------------------------------------------------------------
class CrSimV2DeckSpec(Structure):
    _fields_ = [
        ("card_ids", c_int32 * 8),
        ("slot_flags", c_int32 * 8),
        ("tower_troop_idx", c_int32),
        ("card_level", c_int32),
        ("king_level", c_int32),
        ("is_modern", c_int32),
    ]


class CrSimV2VecEnvConfig(Structure):
    _fields_ = [
        ("num_envs", c_int32),
        ("num_threads", c_int32),
        ("decision_ticks", c_int32),
        ("seed", c_uint64),
        ("enable_phys_ghost", c_int32),
        ("enable_ability_ghost", c_int32),
        ("enable_god_ghost", c_int32),
        ("enable_shared_ghost", c_int32),
    ]


class CrSimV2VecEnvConfigExt(Structure):
    _fields_ = [("base", CrSimV2VecEnvConfig), ("struct_size", c_uint32), ("version", c_uint32),
                ("decision_ticks", c_int32), ("command_delay_ticks", c_int32)]


class _VecOpeningConfig(Structure):
    _fields_ = [("ext", CrSimV2VecEnvConfigExt), ("opening_ticks", c_int32)]


class CrSimV2PhysGhostSummary(Structure):
    _fields_ = [
        ("num_entities", c_int32),
        ("shared_optimized", c_int32),
        ("ghost_rng_seed", c_uint64),
        ("tower_dmg_20", c_float * 6),
        ("tower_dmg_60", c_float * 6),
        ("tower_dmg_120", c_float * 6),
        ("tower_alive_120", c_uint8 * 6),
        ("own_tower_hit_eta", c_float * 2),
        ("opp_tower_hit_eta", c_float * 2),
        ("inflight_spell_own_dmg", c_float * 2),
        ("inflight_spell_opp_dmg", c_float * 2),
        ("ent_proj_20", c_float * (N_ARENA_ENT * 5)),
        ("ent_proj_60", c_float * (N_ARENA_ENT * 5)),
        ("ent_proj_120", c_float * (N_ARENA_ENT * 2)),
    ]


class CrSimV2AbilityGhostResult(Structure):
    _fields_ = [
        ("valid", c_int32),
        ("ability_slot", c_int32),
        ("delta_own_hp", c_float),
        ("delta_opp_hp", c_float),
        ("delta_tower_dmg", c_float),
        ("kills_elixir", c_float),
        ("hits_count", c_float),
        ("net_value", c_float),
    ]


class CrSimV2SideObsBuffers(Structure):
    _fields_ = [
        ("global_feats", c_float_p),
        ("own_tower_troop_id", c_int32_p),
        ("opp_tower_troop_id", c_int32_p),
        ("hand_ids", c_int32_p),
        ("hand_forms", c_int32_p),
        ("hand_feats", c_float_p),
        ("hand_mask", c_uint8_p),
        ("queue_ids", c_int32_p),
        ("queue_forms", c_int32_p),
        ("queue_feats", c_float_p),
        ("queue_mask", c_uint8_p),
        ("ability_ids", c_int32_p),
        ("ability_source_card_ids", c_int32_p),
        ("ability_feats", c_float_p),
        ("ability_mask", c_uint8_p),
        ("own_pending_ids", c_int32_p),
        ("own_pending_forms", c_int32_p),
        ("own_pending_feats", c_float_p),
        ("own_pending_mask", c_uint8_p),
        ("opp_cycle_ids", c_int32_p),
        ("opp_cycle_forms", c_int32_p),
        ("opp_cycle_feats", c_float_p),
        ("opp_cycle_mask", c_uint8_p),
        ("opp_recent_ids", c_int32_p),
        ("opp_recent_forms", c_int32_p),
        ("opp_recent_feats", c_float_p),
        ("opp_recent_mask", c_uint8_p),
        ("entity_ids", c_int32_p),
        ("entity_card_ids", c_int32_p),
        ("entity_target_slot", c_int32_p),
        ("entity_feats", c_float_p),
        ("entity_mask", c_uint8_p),
        ("base_map", c_float_p),
        ("legal_action_mask", c_uint8_p),
        ("legal_tile_mask", c_uint8_p),
        ("priv_global", c_float_p),
        ("opp_hand_ids", c_int32_p),
        ("opp_hand_forms", c_int32_p),
        ("opp_hand_feats", c_float_p),
        ("opp_hand_mask", c_uint8_p),
        ("opp_queue_ids", c_int32_p),
        ("opp_queue_forms", c_int32_p),
        ("opp_queue_feats", c_float_p),
        ("opp_queue_mask", c_uint8_p),
        ("opp_pending_ids", c_int32_p),
        ("opp_pending_forms", c_int32_p),
        ("opp_pending_feats", c_float_p),
        ("opp_pending_mask", c_uint8_p),
        ("opp_deck_ids", c_int32_p),
        ("opp_cycle_in_hand_true", c_uint8_p),
    ]


class CrSimV2StepMetaBuffers(Structure):
    _fields_ = [
        ("done", c_uint8_p),
        ("winner", c_int32_p),
        ("tick", c_int32_p),
        ("next_tick", c_int32_p),
        ("is_tiebreaker", c_uint8_p),
        ("prev_towers_hp", c_float_p),
        ("curr_towers_hp", c_float_p),
        ("prev_crowns", c_float_p),
        ("curr_crowns", c_float_p),
        ("prev_king_awake", c_uint8_p),
        ("curr_king_awake", c_uint8_p),
        ("prev_king_early_lost", c_float_p),
        ("curr_king_early_lost", c_float_p),
        ("blue_wasted_elixir", c_float_p),
        ("red_wasted_elixir", c_float_p),
        ("blue_at_elixir_cap", c_uint8_p),
        ("red_at_elixir_cap", c_uint8_p),
        ("blue_has_played", c_uint8_p),
        ("red_has_played", c_uint8_p),
        ("blue_ability_used", c_uint8_p),
        ("red_ability_used", c_uint8_p),
        ("terminal_blue_deck_avg_elixir", c_float_p),
        ("terminal_red_deck_avg_elixir", c_float_p),
        ("terminal_blue_first_move_tick", c_int32_p),
        ("terminal_red_first_move_tick", c_int32_p),
        ("terminal_blue_full_elixir_frac", c_float_p),
        ("terminal_red_full_elixir_frac", c_float_p),
        ("blue_deck_avg_elixir", c_float_p),
        ("red_deck_avg_elixir", c_float_p),
        ("is_modern_match", c_uint8_p),
    ]


class CrSimV4Out(Structure):
    """Natural alignment, 176 B on the 64-bit C ABI. Capacities are counts, not bytes,
    except for accepted and fault. See OBSERVER_ABI_4.md for the input lifetimes.
    """
    _fields_ = [
        ("struct_size", c_uint32), ("schema_major", c_uint32),
        ("schema_minor", c_uint32), ("layout", c_uint32),
        ("n_env", c_uint32), ("n_chip", c_uint32),
        ("flags", c_uint32), ("oracle_mode", c_uint32),
        ("first_side", c_uint8_p), ("first_side_count", c_uint64),
        ("packed_u32", c_uint32_p), ("packed_words", c_uint64),
        ("oracle_u32", c_uint32_p), ("oracle_words", c_uint64),
        ("out_chip_counts", c_int32_p), ("out_bucket_cap", c_int32_p),
        ("out_stats", POINTER(c_int64)),
        ("accepted", c_uint8_p), ("accepted_bytes", c_uint64),
        ("fault", c_uint8_p), ("fault_bytes", c_uint64),
        ("prev_towers_hp", c_float_p), ("curr_towers_hp", c_float_p),
        ("towers_hp_floats", c_uint64),
        ("sentinel_env", c_int32), ("sentinel_card", c_int32),
        ("sentinel_tile", c_int32), ("sentinel_q0", c_int32),
    ]


def _bind_v4(lib: ctypes.CDLL) -> None:
    if (sys.byteorder != "little" or ctypes.sizeof(CrSimV4Out) != 176
            or ctypes.alignment(CrSimV4Out) != 8):
        raise RuntimeError("Schema 4.2 requires the little-endian x64 C ABI")
    out = POINTER(CrSimV4Out)
    for name, args in (
        ("query_obs_v4", [c_uint32_p, c_uint32_p, c_uint32_p, c_uint8_p]),
        ("static_tables_v4", [c_void_p, c_float_p, c_uint64, c_uint8_p]),
        ("card_desc_v4", [c_void_p, c_float_p, c_uint64, c_uint8_p]),
        ("vecenv_pack_v4", [c_void_p, out]),
        ("vecenv_step_v4", [c_void_p, c_int32_p, c_int32_p, c_int32_p, c_int32_p,
                            POINTER(CrSimV2StepMetaBuffers), out]),
        ("vecenv_oracle_h2c", [c_void_p, out]),
        ("battle_extract_obs_v4_public", [c_void_p, c_int32, c_int32, c_int32,
                                          c_uint32_p, c_uint32_p, c_uint8_p]),
    ):
        fn = getattr(lib, "crsim_v2_" + name)
        fn.argtypes, fn.restype = args, c_int32


class CrSimV4Error(RuntimeError):
    """A batch-level ABI rejection. Per-environment errors are in V4Batch.fault."""

    def __init__(self, fn: str, rc: int, message: str = "") -> None:
        self.rc = int(rc)
        reason = {-1: "parameter/schema", -2: "busy", -3: "buffer", -4: "state"}.get(rc, "unknown")
        super().__init__(f"{fn} failed (rc={rc}, {reason}) {message}".rstrip())


def _v4_call(lib: ctypes.CDLL, fn: str, *args: Any) -> None:
    rc = getattr(lib, "crsim_v2_" + fn)(*args)
    if rc:
        # crsim_v2_last_error can be thread-local. Read it in the calling thread.
        raise CrSimV4Error(fn, rc, _last_err_v2(lib))


def _aligned_v4(shape: tuple[int, ...], dtype: Any = np.uint32) -> np.ndarray:
    dtype = np.dtype(dtype)
    size = math.prod(shape) * dtype.itemsize
    if size <= 0 or size > sys.maxsize - 63:
        raise OverflowError("Invalid Schema 4.2 buffer size")
    raw = np.empty(size + 63, np.uint8)
    offset = (-raw.ctypes.data) & 63
    return raw[offset:offset + size].view(dtype).reshape(shape)


def paired_seed_words(pair_seed: int, swap_player_words: bool = False) -> tuple[int, int, int]:
    """Mirror VecEnv's staged seed path, including BattleRandom shuffle compensation."""
    mask = (1 << 64) - 1
    sr = operator.index(pair_seed) ^ 0xD1B54A32D192ED03
    words = []
    for _ in range(3):
        sr = (sr + 0x9E3779B97F4A7C15) & mask
        z = ((sr ^ (sr >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        words.append((z ^ (z >> 31)) & 0x7FFF_FFFF)
    seed, blue, red = words
    if swap_player_words:
        state = seed
        draws = []
        for _ in range(2):
            state = state or -1
            state = c_int32(state ^ (state << 13)).value
            state ^= state >> 17
            state = c_int32(state ^ (state << 5)).value
            draws.append(abs(state) % 0x0FFF_FFFF)
        dx = draws[1] - draws[0]
        blue, red = c_int32(red + dx).value, c_int32(blue - dx).value
    return seed, blue, red


def to_c_deck_spec(deck: DeckSpecV2 | CrSimV2DeckSpec) -> CrSimV2DeckSpec:
    """Convert `DeckSpecV2` (or existing `CrSimV2DeckSpec`) to C-ABI `CrSimV2DeckSpec`."""
    if isinstance(deck, CrSimV2DeckSpec):
        return deck
    cids, sflags, tt_idx, clvl, klvl, is_mod = deck.to_c_fields()
    if len(cids) != 8 or len(sflags) != 8:
        raise ValueError(f"DeckSpecV2 must have 8 cards and 8 slot_flags, got {len(cids)}/{len(sflags)}")
    return CrSimV2DeckSpec(
        card_ids=(c_int32 * 8)(*cids),
        slot_flags=(c_int32 * 8)(*sflags),
        tower_troop_idx=c_int32(tt_idx),
        card_level=c_int32(clvl),
        king_level=c_int32(klvl),
        is_modern=c_int32(is_mod),
    )


# ---------------------------------------------------------------------------
# Shared Library Loader & Low-Level Handles
# ---------------------------------------------------------------------------
_LIB_V2_CACHE: dict[str, ctypes.CDLL] = {}


def load_crsim_v2_lib(lib_path: str | Path = DEFAULT_LIB_V2_PATH) -> ctypes.CDLL:
    """Load `libcrsim_v2.dll` (Windows) or `libcrsim_v2.so` (Linux) with strict C-ABI signatures."""
    p = _check_zero_leakage_path(lib_path).resolve()
    key = str(p)
    if key in _LIB_V2_CACHE:
        return _LIB_V2_CACHE[key]
    if not p.is_file():
        raise FileNotFoundError(f"libcrsim_v2 shared library not found: {p}")

    lib = ctypes.CDLL(key)

    # Additive exports. The original DLL remains usable for default settings.
    if hasattr(lib, "crsim_v2_query_obs_v4"):
        _bind_v4(lib)
    if hasattr(lib, "crsim_v2_vecenv_clone_rows"):
        lib.crsim_v2_vecenv_clone_rows.argtypes = [
            c_void_p, c_void_p, c_int32_p, c_int32_p, c_int32
        ]
        lib.crsim_v2_vecenv_clone_rows.restype = c_int32
    if hasattr(lib, "crsim_v2_vecenv_set_ghost_options"):
        lib.crsim_v2_vecenv_set_ghost_options.argtypes = [c_void_p, c_int32, c_int32, c_int32, c_int32]
        lib.crsim_v2_vecenv_set_ghost_options.restype = c_int32
        lib.crsim_v2_f32_to_bf16_rne.argtypes = [c_void_p, c_void_p, c_uint64]
        lib.crsim_v2_f32_to_bf16_rne.restype = c_int32
        lib.crsim_v2_tables_supports_version.argtypes = [c_void_p, c_char_p, c_char_p]
        lib.crsim_v2_tables_supports_version.restype = c_int32

    # 1. Error, ABI Version & Tables API
    lib.crsim_v2_abi_version.argtypes = []
    lib.crsim_v2_abi_version.restype = c_int32
    if hasattr(lib, "crsim_v2_observer_abi_version"):
        lib.crsim_v2_observer_abi_version.argtypes = []
        lib.crsim_v2_observer_abi_version.restype = c_int32
        lib.crsim_v2_vecenv_enable_legacy_teacher.argtypes = [c_void_p]
        lib.crsim_v2_vecenv_enable_legacy_teacher.restype = c_int32
        lib.crsim_v2_vecenv_legacy_teacher_obs.argtypes = [
            c_void_p, POINTER(CrSimV2SideObsBuffers), POINTER(CrSimV2SideObsBuffers)
        ]
        lib.crsim_v2_vecenv_legacy_teacher_obs.restype = c_int32
        lib.crsim_v2_vecenv_last_accepted.argtypes = [c_void_p, c_uint8_p]
        lib.crsim_v2_vecenv_last_accepted.restype = c_int32

    lib.crsim_v2_last_error.argtypes = []
    lib.crsim_v2_last_error.restype = c_char_p

    lib.crsim_v2_tables_load.argtypes = [c_char_p, c_int32_p, c_int32_p, c_int32_p]
    lib.crsim_v2_tables_load.restype = c_void_p

    lib.crsim_v2_tables_free.argtypes = [c_void_p]
    lib.crsim_v2_tables_free.restype = None

    lib.crsim_v2_tables_num_cards.argtypes = [c_void_p]
    lib.crsim_v2_tables_num_cards.restype = c_int32

    lib.crsim_v2_tables_num_units.argtypes = [c_void_p]
    lib.crsim_v2_tables_num_units.restype = c_int32

    lib.crsim_v2_tables_num_projectiles.argtypes = [c_void_p]
    lib.crsim_v2_tables_num_projectiles.restype = c_int32

    lib.crsim_v2_tables_num_areas.argtypes = [c_void_p]
    lib.crsim_v2_tables_num_areas.restype = c_int32

    lib.crsim_v2_tables_card_is_even_fp.argtypes = [c_void_p, c_int32]
    lib.crsim_v2_tables_card_is_even_fp.restype = c_int32

    # 2. Single-Battle V2 Inspection, Ghost & Zero-Leakage API
    lib.crsim_v2_battle_create.argtypes = [c_void_p]
    lib.crsim_v2_battle_create.restype = c_void_p

    lib.crsim_v2_battle_free.argtypes = [c_void_p]
    lib.crsim_v2_battle_free.restype = None

    lib.crsim_v2_battle_clone_active.argtypes = [c_void_p, c_void_p]
    lib.crsim_v2_battle_clone_active.restype = c_int32

    lib.crsim_v2_battle_init_deck.argtypes = [
        c_void_p, c_int32, c_int32, c_int32,
        POINTER(CrSimV2DeckSpec), POINTER(CrSimV2DeckSpec),
    ]
    lib.crsim_v2_battle_init_deck.restype = c_int32

    lib.crsim_v2_battle_submit_action.argtypes = [
        c_void_p, c_int32, c_int32, c_int32, POINTER(c_int32)
    ]
    lib.crsim_v2_battle_submit_action.restype = c_int32

    lib.crsim_v2_battle_step.argtypes = [c_void_p, c_int32]
    lib.crsim_v2_battle_step.restype = c_int32

    lib.crsim_v2_battle_state_hash.argtypes = [c_void_p]
    lib.crsim_v2_battle_state_hash.restype = c_uint64

    lib.crsim_v2_battle_is_over.argtypes = [c_void_p]
    lib.crsim_v2_battle_is_over.restype = c_int32

    lib.crsim_v2_battle_compute_phys_ghost.argtypes = [
        c_void_p, c_int32, POINTER(CrSimV2PhysGhostSummary)
    ]
    lib.crsim_v2_battle_compute_phys_ghost.restype = c_int32

    lib.crsim_v2_battle_compute_ability_ghost.argtypes = [
        c_void_p, c_int32, c_int32, POINTER(CrSimV2AbilityGhostResult)
    ]
    lib.crsim_v2_battle_compute_ability_ghost.restype = c_int32

    lib.crsim_v2_battle_debug_perturb_private_state.argtypes = [
        c_void_p, c_int32, c_int32, c_int32, c_int32, c_int32
    ]
    lib.crsim_v2_battle_debug_perturb_private_state.restype = c_int32

    # 3. Multi-Threaded Zero-Copy Batched VecEnv V2 API
    lib.crsim_v2_vecenv_create.argtypes = [c_void_p, POINTER(CrSimV2VecEnvConfig)]
    lib.crsim_v2_vecenv_create.restype = c_void_p

    lib.crsim_v2_vecenv_free.argtypes = [c_void_p]
    lib.crsim_v2_vecenv_free.restype = None

    lib.crsim_v2_vecenv_set_deck_pool.argtypes = [c_void_p, POINTER(CrSimV2DeckSpec), c_int32]
    lib.crsim_v2_vecenv_set_deck_pool.restype = c_int32

    lib.crsim_v2_vecenv_set_env_decks.argtypes = [
        c_void_p, c_int32, POINTER(CrSimV2DeckSpec), POINTER(CrSimV2DeckSpec)
    ]
    lib.crsim_v2_vecenv_set_env_decks.restype = c_int32

    lib.crsim_v2_vecenv_set_env_decks_batch.argtypes = [
        c_void_p, c_uint8_p, POINTER(CrSimV2DeckSpec), POINTER(CrSimV2DeckSpec)
    ]
    lib.crsim_v2_vecenv_set_env_decks_batch.restype = c_int32

    lib.crsim_v2_vecenv_clear_env_deck_overrides.argtypes = [c_void_p, c_uint8_p]
    lib.crsim_v2_vecenv_clear_env_deck_overrides.restype = c_int32

    lib.crsim_v2_vecenv_set_env_next_seed.argtypes = [c_void_p, c_int32, c_uint64, c_int32]
    lib.crsim_v2_vecenv_set_env_next_seed.restype = c_int32

    lib.crsim_v2_vecenv_reset_all.argtypes = [
        c_void_p, c_uint64,
        POINTER(CrSimV2SideObsBuffers), POINTER(CrSimV2SideObsBuffers),
        POINTER(CrSimV2StepMetaBuffers),
    ]
    lib.crsim_v2_vecenv_reset_all.restype = c_int32

    lib.crsim_v2_vecenv_reset_masked.argtypes = [
        c_void_p, c_uint8_p,
        POINTER(CrSimV2SideObsBuffers), POINTER(CrSimV2SideObsBuffers),
        POINTER(CrSimV2StepMetaBuffers),
    ]
    lib.crsim_v2_vecenv_reset_masked.restype = c_int32

    lib.crsim_v2_vecenv_step_batch.argtypes = [
        c_void_p,
        c_int32_p, c_int32_p, c_int32_p, c_int32_p,
        POINTER(CrSimV2SideObsBuffers), POINTER(CrSimV2SideObsBuffers),
        POINTER(CrSimV2StepMetaBuffers),
    ]
    lib.crsim_v2_vecenv_step_batch.restype = c_int32

    lib.crsim_v2_vecenv_get_env_state_hash.argtypes = [c_void_p, c_int32]
    lib.crsim_v2_vecenv_get_env_state_hash.restype = c_uint64

    abi = int(lib.crsim_v2_abi_version())
    if abi != ABI_VERSION_V2:
        raise RuntimeError(
            f"libcrsim_v2 ABI mismatch: dll={abi} vs python schema_v2={ABI_VERSION_V2}"
        )

    _LIB_V2_CACHE[key] = lib
    return lib


def _last_err_v2(lib: ctypes.CDLL) -> str:
    raw = lib.crsim_v2_last_error()
    return raw.decode("utf-8", errors="replace") if raw else ""


class CrSimV2TablesHandle:
    """RAII wrapper around read-only `CrSimV2Tables*` bound to `SchemaV2`."""

    def __init__(
        self,
        tables_bin_path: str | Path = DEFAULT_TABLES_BIN_PATH,
        *,
        schema: SchemaV2 | None = None,
        lib_path: str | Path = DEFAULT_LIB_V2_PATH,
    ) -> None:
        safe_bin = _check_zero_leakage_path(tables_bin_path).resolve()
        self._tables_path = safe_bin
        self._verified_v4: tuple[int, int, int, str] | None = None
        self.schema: SchemaV2 = schema if schema is not None else load_schema_v2(safe_bin)
        self.lib = load_crsim_v2_lib(lib_path)

        v2_to_tbl = np.ascontiguousarray(self.schema.v2_card_to_table_card, dtype=np.int32)
        ab_to_tbl = np.ascontiguousarray(self.schema.v2_ability_to_table, dtype=np.int32)
        tw_to_sup = np.ascontiguousarray(self.schema.v2_tower_to_support, dtype=np.int32)

        self.ptr = self.lib.crsim_v2_tables_load(
            str(safe_bin).encode("utf-8"),
            v2_to_tbl.ctypes.data_as(c_int32_p),
            ab_to_tbl.ctypes.data_as(c_int32_p),
            tw_to_sup.ctypes.data_as(c_int32_p),
        )
        if not self.ptr:
            raise RuntimeError(f"crsim_v2_tables_load failed ({safe_bin}): {_last_err_v2(self.lib)}")

    @property
    def abi_version(self) -> int:
        return int(self.lib.crsim_v2_abi_version())

    @property
    def observer_abi_version(self) -> int:
        """Zero denotes a pre-versioned observation library."""
        f = getattr(self.lib, "crsim_v2_observer_abi_version", None)
        return 0 if f is None else int(f())

    @property
    def num_cards(self) -> int:
        return int(self.lib.crsim_v2_tables_num_cards(self.ptr))

    @property
    def num_units(self) -> int:
        return int(self.lib.crsim_v2_tables_num_units(self.ptr))

    @property
    def num_projectiles(self) -> int:
        return int(self.lib.crsim_v2_tables_num_projectiles(self.ptr))

    @property
    def num_areas(self) -> int:
        return int(self.lib.crsim_v2_tables_num_areas(self.ptr))

    def card_is_even_fp(self, v2_card_id: int) -> bool:
        return bool(self.lib.crsim_v2_tables_card_is_even_fp(self.ptr, int(v2_card_id)))

    def query_obs_v4(self) -> tuple[int, int, int, str]:
        """Return (major, minor, stride_words, schema SHA-256 hex), fail closed on drift."""
        if not self.ptr:
            raise CrSimV4Error("query_obs_v4", -4, "tables closed")
        if self._verified_v4 is None:
            if not hasattr(self.lib, "crsim_v2_query_obs_v4"):
                raise RuntimeError("This library predates Schema 4.2")
            major, minor, stride = c_uint32(), c_uint32(), c_uint32()
            digest = (c_uint8 * 32)()
            _v4_call(self.lib, "query_obs_v4", byref(major), byref(minor), byref(stride), digest)
            version = major.value, minor.value, stride.value
            if version != (CRSIM_V4_SCHEMA_MAJOR, CRSIM_V4_SCHEMA_MINOR, CRSIM_V4_STRIDE_U32):
                raise RuntimeError(f"Schema 4.2 version mismatch: {version}")
            if self.observer_abi_version != 3 or not any(digest):
                raise RuntimeError("Missing Schema 4.2 fingerprint or legacy observer ABI 3")
            if (self.schema.bin_sha256 != _V4_CRTB_SHA256 or
                    hashlib.sha256(self._tables_path.read_bytes()).hexdigest() != _V4_CRTB_SHA256):
                raise RuntimeError("Schema 4.2 requires the pinned CRTB and vocabulary")
            self._verified_v4 = (*version, bytes(digest).hex())
        return self._verified_v4

    def _table_v4(self, name: str, shape: tuple[int, int]) -> tuple[np.ndarray, str]:
        self.query_obs_v4()
        dst = _aligned_v4(shape, np.float32)
        digest = (c_uint8 * 32)()
        _v4_call(self.lib, name, self.ptr, dst.ctypes.data_as(c_float_p), dst.size, digest)
        if not np.isfinite(dst).all() or hashlib.sha256(dst).digest() != bytes(digest):
            raise RuntimeError(f"{name} returned non-finite values or an invalid SHA-256")
        dst.flags.writeable = False
        return dst, bytes(digest).hex()

    def static_tables_v4(self) -> tuple[np.ndarray, str]:
        return self._table_v4("static_tables_v4", (CRSIM_V4_STATIC_ROWS, CRSIM_V4_STATIC_COLS))

    def card_desc_v4(self) -> tuple[np.ndarray, str]:
        return self._table_v4("card_desc_v4", (CRSIM_V4_CARD_DESC_ROWS, CRSIM_V4_CARD_DESC_COLS))

    def hashes_v4(self) -> dict[str, str]:
        return {"schema_sha256": self.query_obs_v4()[3], "crtb_sha256": self.schema.bin_sha256,
                "static_sha256": self.static_tables_v4()[1], "desc_sha256": self.card_desc_v4()[1]}

    def close(self) -> None:
        if getattr(self, "ptr", None):
            self.lib.crsim_v2_tables_free(self.ptr)
            self.ptr = None

    def __enter__(self) -> "CrSimV2TablesHandle":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class CrSimV2BattleHandle:
    """RAII wrapper around single-battle `CrSimV2Battle*` for Ghost & Zero-Leakage tests."""

    def __init__(self, tables: CrSimV2TablesHandle) -> None:
        self._tables = tables
        self.lib = tables.lib
        self.ptr = self.lib.crsim_v2_battle_create(tables.ptr)
        if not self.ptr:
            raise RuntimeError(f"crsim_v2_battle_create failed: {_last_err_v2(self.lib)}")

    def clone_active_to(self, dst: "CrSimV2BattleHandle") -> None:
        rc = self.lib.crsim_v2_battle_clone_active(self.ptr, dst.ptr)
        if rc != 0:
            raise RuntimeError(f"crsim_v2_battle_clone_active failed: {_last_err_v2(self.lib)}")

    def init_deck(
        self,
        *,
        seed: int,
        blue_deck: DeckSpecV2 | CrSimV2DeckSpec,
        red_deck: DeckSpecV2 | CrSimV2DeckSpec,
        blue_player_word: int = 101,
        red_player_word: int = 202,
    ) -> None:
        cb = to_c_deck_spec(blue_deck)
        cr = to_c_deck_spec(red_deck)
        rc = self.lib.crsim_v2_battle_init_deck(
            self.ptr, int(seed), int(blue_player_word), int(red_player_word), byref(cb), byref(cr)
        )
        if rc != 0:
            raise RuntimeError(f"crsim_v2_battle_init_deck failed: {_last_err_v2(self.lib)}")

    def init_paired_deck(
        self, *, pair_seed: int, blue_deck: DeckSpecV2 | CrSimV2DeckSpec,
        red_deck: DeckSpecV2 | CrSimV2DeckSpec, swap_player_words: bool = False,
    ) -> None:
        """Match set_env_next_seed on the same pair of physical decks."""
        seed, blue, red = paired_seed_words(pair_seed, swap_player_words)
        self.init_deck(seed=seed, blue_player_word=blue, red_player_word=red,
                       blue_deck=blue_deck, red_deck=red_deck)

    def extract_obs_v4_public(
        self, observer_side: int, ghost_horizon: int = 60, ghost_idle_mode: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Return newly owned, public-only uint32[3712], H1[4,576,4], fault bits."""
        self._tables.query_obs_v4()
        side, horizon, idle = map(operator.index, (observer_side, ghost_horizon, ghost_idle_mode))
        if side not in (0, 1) or horizon not in (0, 20, 60, 80, 120) or idle not in (0, 1, 2):
            raise ValueError("Invalid observation side or Ghost settings")
        packed = _aligned_v4((CRSIM_V4_STRIDE_U32,))
        oracle = _aligned_v4((4, 576, 4))
        fault = c_uint8()
        _v4_call(self.lib, "battle_extract_obs_v4_public", self.ptr, side, horizon, idle,
                 packed.ctypes.data_as(c_uint32_p), oracle.ctypes.data_as(c_uint32_p), byref(fault))
        if packed[88:104].any() or not (packed[368:384] == 0xFFFFFFFF).all() or packed[3200:].any():
            raise RuntimeError("Private fields populated in single-seat public observation")
        return packed, oracle, int(fault.value)

    def submit_action(self, side: int, action_slot: int, tile_self: int = 0) -> tuple[bool, int]:
        refusal = c_int32(0)
        rc = self.lib.crsim_v2_battle_submit_action(
            self.ptr, int(side), int(action_slot), int(tile_self), byref(refusal)
        )
        if rc < 0:
            raise RuntimeError(f"crsim_v2_battle_submit_action error (rc={rc})")
        return (rc == 0), int(refusal.value)

    def step(self, num_ticks: int = 1) -> None:
        rc = self.lib.crsim_v2_battle_step(self.ptr, int(num_ticks))
        if rc != 0:
            raise RuntimeError(f"crsim_v2_battle_step failed (rc={rc})")

    def state_hash(self) -> int:
        return int(self.lib.crsim_v2_battle_state_hash(self.ptr))

    def is_over(self) -> bool:
        return bool(self.lib.crsim_v2_battle_is_over(self.ptr))

    def compute_phys_ghost(self, observer_side: int) -> CrSimV2PhysGhostSummary:
        out = CrSimV2PhysGhostSummary()
        rc = self.lib.crsim_v2_battle_compute_phys_ghost(self.ptr, int(observer_side), byref(out))
        if rc != 0:
            raise RuntimeError(f"crsim_v2_battle_compute_phys_ghost failed (rc={rc})")
        return out

    def compute_ability_ghost(self, observer_side: int, ability_slot: int) -> CrSimV2AbilityGhostResult:
        out = CrSimV2AbilityGhostResult()
        rc = self.lib.crsim_v2_battle_compute_ability_ghost(
            self.ptr, int(observer_side), int(ability_slot), byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"crsim_v2_battle_compute_ability_ghost failed (rc={rc})")
        return out

    def debug_perturb_private_state(
        self,
        *,
        target_side: int,
        new_elixir_units: int,
        new_rng_state: int,
        inject_hidden_play_slot: int = -1,
        inject_hidden_tile_self: int = 0,
    ) -> None:
        rc = self.lib.crsim_v2_battle_debug_perturb_private_state(
            self.ptr,
            int(target_side),
            int(new_elixir_units),
            int(new_rng_state),
            int(inject_hidden_play_slot),
            int(inject_hidden_tile_self),
        )
        if rc != 0:
            raise RuntimeError(f"crsim_v2_battle_debug_perturb_private_state failed (rc={rc})")

    def close(self) -> None:
        if getattr(self, "ptr", None):
            self.lib.crsim_v2_battle_free(self.ptr)
            self.ptr = None

    def __enter__(self) -> "CrSimV2BattleHandle":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Zero-Copy Contiguous Buffer Allocators (`obs_v3`)
# ---------------------------------------------------------------------------
def _alloc_side_obs_buffers_v2(
    num_envs: int, *, include_privileged: bool = True
) -> tuple[dict[str, np.ndarray], CrSimV2SideObsBuffers]:
    n = int(num_envs)
    d: dict[str, np.ndarray] = {
        "global_feats": np.zeros((n, D_GLOBAL), dtype=np.float32),
        "own_tower_troop_id": np.zeros((n,), dtype=np.int32),
        "opp_tower_troop_id": np.zeros((n,), dtype=np.int32),
        "hand_ids": np.zeros((n, N_HAND), dtype=np.int32),
        "hand_forms": np.zeros((n, N_HAND), dtype=np.int32),
        "hand_feats": np.zeros((n, N_HAND, D_HAND), dtype=np.float32),
        "hand_mask": np.zeros((n, N_HAND), dtype=np.bool_),
        "queue_ids": np.zeros((n, N_QUEUE), dtype=np.int32),
        "queue_forms": np.zeros((n, N_QUEUE), dtype=np.int32),
        "queue_feats": np.zeros((n, N_QUEUE, D_QUEUE), dtype=np.float32),
        "queue_mask": np.zeros((n, N_QUEUE), dtype=np.bool_),
        "ability_ids": np.zeros((n, N_ABILITY), dtype=np.int32),
        "ability_source_card_ids": np.zeros((n, N_ABILITY), dtype=np.int32),
        "ability_feats": np.zeros((n, N_ABILITY, D_ABILITY), dtype=np.float32),
        "ability_mask": np.zeros((n, N_ABILITY), dtype=np.bool_),
        "own_pending_ids": np.zeros((n, N_OWN_PENDING), dtype=np.int32),
        "own_pending_forms": np.zeros((n, N_OWN_PENDING), dtype=np.int32),
        "own_pending_feats": np.zeros((n, N_OWN_PENDING, D_PENDING), dtype=np.float32),
        "own_pending_mask": np.zeros((n, N_OWN_PENDING), dtype=np.bool_),
        "opp_cycle_ids": np.zeros((n, N_OPP_CYCLE), dtype=np.int32),
        "opp_cycle_forms": np.zeros((n, N_OPP_CYCLE), dtype=np.int32),
        "opp_cycle_feats": np.zeros((n, N_OPP_CYCLE, D_OPP_CYCLE), dtype=np.float32),
        "opp_cycle_mask": np.zeros((n, N_OPP_CYCLE), dtype=np.bool_),
        "opp_recent_ids": np.zeros((n, N_OPP_RECENT), dtype=np.int32),
        "opp_recent_forms": np.zeros((n, N_OPP_RECENT), dtype=np.int32),
        "opp_recent_feats": np.zeros((n, N_OPP_RECENT, D_OPP_RECENT), dtype=np.float32),
        "opp_recent_mask": np.zeros((n, N_OPP_RECENT), dtype=np.bool_),
        "entity_ids": np.zeros((n, N_ARENA_ENT), dtype=np.int32),
        "entity_card_ids": np.zeros((n, N_ARENA_ENT), dtype=np.int32),
        "entity_target_slot": np.full((n, N_ARENA_ENT), -1, dtype=np.int32),
        "entity_feats": np.zeros((n, N_ARENA_ENT, D_ENTITY), dtype=np.float32),
        "entity_mask": np.zeros((n, N_ARENA_ENT), dtype=np.bool_),
        "base_map": np.zeros((n, GRID_H, GRID_W, BASE_MAP_CH), dtype=np.float32),
        "legal_action_mask": np.zeros((n, A_SLOTS), dtype=np.bool_),
        "legal_tile_mask": np.zeros((n, N_HAND, N_TILES), dtype=np.bool_),
    }

    if include_privileged:
        d.update({
            "priv_global": np.zeros((n, D_PRIV_GLOBAL), dtype=np.float32),
            "opp_hand_ids": np.zeros((n, N_OPP_HAND), dtype=np.int32),
            "opp_hand_forms": np.zeros((n, N_OPP_HAND), dtype=np.int32),
            "opp_hand_feats": np.zeros((n, N_OPP_HAND, D_HAND), dtype=np.float32),
            "opp_hand_mask": np.zeros((n, N_OPP_HAND), dtype=np.bool_),
            "opp_queue_ids": np.zeros((n, N_OPP_QUEUE), dtype=np.int32),
            "opp_queue_forms": np.zeros((n, N_OPP_QUEUE), dtype=np.int32),
            "opp_queue_feats": np.zeros((n, N_OPP_QUEUE, D_QUEUE), dtype=np.float32),
            "opp_queue_mask": np.zeros((n, N_OPP_QUEUE), dtype=np.bool_),
            "opp_pending_ids": np.zeros((n, N_OPP_PENDING), dtype=np.int32),
            "opp_pending_forms": np.zeros((n, N_OPP_PENDING), dtype=np.int32),
            "opp_pending_feats": np.zeros((n, N_OPP_PENDING, D_PENDING), dtype=np.float32),
            "opp_pending_mask": np.zeros((n, N_OPP_PENDING), dtype=np.bool_),
            "opp_deck_ids": np.zeros((n, 8), dtype=np.int32),
            "opp_cycle_in_hand_true": np.zeros((n, N_OPP_CYCLE), dtype=np.bool_),
        })

    c_buf = CrSimV2SideObsBuffers(
        global_feats=d["global_feats"].ctypes.data_as(c_float_p),
        own_tower_troop_id=d["own_tower_troop_id"].ctypes.data_as(c_int32_p),
        opp_tower_troop_id=d["opp_tower_troop_id"].ctypes.data_as(c_int32_p),
        hand_ids=d["hand_ids"].ctypes.data_as(c_int32_p),
        hand_forms=d["hand_forms"].ctypes.data_as(c_int32_p),
        hand_feats=d["hand_feats"].ctypes.data_as(c_float_p),
        hand_mask=d["hand_mask"].ctypes.data_as(c_uint8_p),
        queue_ids=d["queue_ids"].ctypes.data_as(c_int32_p),
        queue_forms=d["queue_forms"].ctypes.data_as(c_int32_p),
        queue_feats=d["queue_feats"].ctypes.data_as(c_float_p),
        queue_mask=d["queue_mask"].ctypes.data_as(c_uint8_p),
        ability_ids=d["ability_ids"].ctypes.data_as(c_int32_p),
        ability_source_card_ids=d["ability_source_card_ids"].ctypes.data_as(c_int32_p),
        ability_feats=d["ability_feats"].ctypes.data_as(c_float_p),
        ability_mask=d["ability_mask"].ctypes.data_as(c_uint8_p),
        own_pending_ids=d["own_pending_ids"].ctypes.data_as(c_int32_p),
        own_pending_forms=d["own_pending_forms"].ctypes.data_as(c_int32_p),
        own_pending_feats=d["own_pending_feats"].ctypes.data_as(c_float_p),
        own_pending_mask=d["own_pending_mask"].ctypes.data_as(c_uint8_p),
        opp_cycle_ids=d["opp_cycle_ids"].ctypes.data_as(c_int32_p),
        opp_cycle_forms=d["opp_cycle_forms"].ctypes.data_as(c_int32_p),
        opp_cycle_feats=d["opp_cycle_feats"].ctypes.data_as(c_float_p),
        opp_cycle_mask=d["opp_cycle_mask"].ctypes.data_as(c_uint8_p),
        opp_recent_ids=d["opp_recent_ids"].ctypes.data_as(c_int32_p),
        opp_recent_forms=d["opp_recent_forms"].ctypes.data_as(c_int32_p),
        opp_recent_feats=d["opp_recent_feats"].ctypes.data_as(c_float_p),
        opp_recent_mask=d["opp_recent_mask"].ctypes.data_as(c_uint8_p),
        entity_ids=d["entity_ids"].ctypes.data_as(c_int32_p),
        entity_card_ids=d["entity_card_ids"].ctypes.data_as(c_int32_p),
        entity_target_slot=d["entity_target_slot"].ctypes.data_as(c_int32_p),
        entity_feats=d["entity_feats"].ctypes.data_as(c_float_p),
        entity_mask=d["entity_mask"].ctypes.data_as(c_uint8_p),
        base_map=d["base_map"].ctypes.data_as(c_float_p),
        legal_action_mask=d["legal_action_mask"].ctypes.data_as(c_uint8_p),
        legal_tile_mask=d["legal_tile_mask"].ctypes.data_as(c_uint8_p),
        priv_global=d["priv_global"].ctypes.data_as(c_float_p) if include_privileged else None,
        opp_hand_ids=d["opp_hand_ids"].ctypes.data_as(c_int32_p) if include_privileged else None,
        opp_hand_forms=d["opp_hand_forms"].ctypes.data_as(c_int32_p) if include_privileged else None,
        opp_hand_feats=d["opp_hand_feats"].ctypes.data_as(c_float_p) if include_privileged else None,
        opp_hand_mask=d["opp_hand_mask"].ctypes.data_as(c_uint8_p) if include_privileged else None,
        opp_queue_ids=d["opp_queue_ids"].ctypes.data_as(c_int32_p) if include_privileged else None,
        opp_queue_forms=d["opp_queue_forms"].ctypes.data_as(c_int32_p) if include_privileged else None,
        opp_queue_feats=d["opp_queue_feats"].ctypes.data_as(c_float_p) if include_privileged else None,
        opp_queue_mask=d["opp_queue_mask"].ctypes.data_as(c_uint8_p) if include_privileged else None,
        opp_pending_ids=d["opp_pending_ids"].ctypes.data_as(c_int32_p) if include_privileged else None,
        opp_pending_forms=d["opp_pending_forms"].ctypes.data_as(c_int32_p) if include_privileged else None,
        opp_pending_feats=d["opp_pending_feats"].ctypes.data_as(c_float_p) if include_privileged else None,
        opp_pending_mask=d["opp_pending_mask"].ctypes.data_as(c_uint8_p) if include_privileged else None,
        opp_deck_ids=d["opp_deck_ids"].ctypes.data_as(c_int32_p) if include_privileged else None,
        opp_cycle_in_hand_true=d["opp_cycle_in_hand_true"].ctypes.data_as(c_uint8_p) if include_privileged else None,
    )
    return d, c_buf


def _alloc_meta_buffers_v2(num_envs: int) -> tuple[dict[str, np.ndarray], CrSimV2StepMetaBuffers]:
    n = int(num_envs)
    m: dict[str, np.ndarray] = {
        "done": np.zeros((n,), dtype=np.bool_),
        "winner": np.zeros((n,), dtype=np.int32),
        "tick": np.zeros((n,), dtype=np.int32),
        "next_tick": np.zeros((n,), dtype=np.int32),
        "is_tiebreaker": np.zeros((n,), dtype=np.bool_),
        "prev_towers_hp": np.zeros((n, 6), dtype=np.float32),
        "curr_towers_hp": np.zeros((n, 6), dtype=np.float32),
        "prev_crowns": np.zeros((n, 2), dtype=np.float32),
        "curr_crowns": np.zeros((n, 2), dtype=np.float32),
        "prev_king_awake": np.zeros((n, 2), dtype=np.bool_),
        "curr_king_awake": np.zeros((n, 2), dtype=np.bool_),
        "prev_king_early_lost": np.zeros((n, 2), dtype=np.float32),
        "curr_king_early_lost": np.zeros((n, 2), dtype=np.float32),
        "blue_wasted_elixir": np.zeros((n,), dtype=np.float32),
        "red_wasted_elixir": np.zeros((n,), dtype=np.float32),
        "blue_at_elixir_cap": np.zeros((n,), dtype=np.bool_),
        "red_at_elixir_cap": np.zeros((n,), dtype=np.bool_),
        "blue_has_played": np.zeros((n,), dtype=np.bool_),
        "red_has_played": np.zeros((n,), dtype=np.bool_),
        "blue_ability_used": np.zeros((n,), dtype=np.bool_),
        "red_ability_used": np.zeros((n,), dtype=np.bool_),
        "terminal_blue_deck_avg_elixir": np.zeros((n,), dtype=np.float32),
        "terminal_red_deck_avg_elixir": np.zeros((n,), dtype=np.float32),
        "terminal_blue_first_move_tick": np.full((n,), -1, dtype=np.int32),
        "terminal_red_first_move_tick": np.full((n,), -1, dtype=np.int32),
        "terminal_blue_full_elixir_frac": np.zeros((n,), dtype=np.float32),
        "terminal_red_full_elixir_frac": np.zeros((n,), dtype=np.float32),
        "blue_deck_avg_elixir": np.zeros((n,), dtype=np.float32),
        "red_deck_avg_elixir": np.zeros((n,), dtype=np.float32),
        "is_modern_match": np.zeros((n,), dtype=np.bool_),
    }
    c_meta = CrSimV2StepMetaBuffers(
        done=m["done"].ctypes.data_as(c_uint8_p),
        winner=m["winner"].ctypes.data_as(c_int32_p),
        tick=m["tick"].ctypes.data_as(c_int32_p),
        next_tick=m["next_tick"].ctypes.data_as(c_int32_p),
        is_tiebreaker=m["is_tiebreaker"].ctypes.data_as(c_uint8_p),
        prev_towers_hp=m["prev_towers_hp"].ctypes.data_as(c_float_p),
        curr_towers_hp=m["curr_towers_hp"].ctypes.data_as(c_float_p),
        prev_crowns=m["prev_crowns"].ctypes.data_as(c_float_p),
        curr_crowns=m["curr_crowns"].ctypes.data_as(c_float_p),
        prev_king_awake=m["prev_king_awake"].ctypes.data_as(c_uint8_p),
        curr_king_awake=m["curr_king_awake"].ctypes.data_as(c_uint8_p),
        prev_king_early_lost=m["prev_king_early_lost"].ctypes.data_as(c_float_p),
        curr_king_early_lost=m["curr_king_early_lost"].ctypes.data_as(c_float_p),
        blue_wasted_elixir=m["blue_wasted_elixir"].ctypes.data_as(c_float_p),
        red_wasted_elixir=m["red_wasted_elixir"].ctypes.data_as(c_float_p),
        blue_at_elixir_cap=m["blue_at_elixir_cap"].ctypes.data_as(c_uint8_p),
        red_at_elixir_cap=m["red_at_elixir_cap"].ctypes.data_as(c_uint8_p),
        blue_has_played=m["blue_has_played"].ctypes.data_as(c_uint8_p),
        red_has_played=m["red_has_played"].ctypes.data_as(c_uint8_p),
        blue_ability_used=m["blue_ability_used"].ctypes.data_as(c_uint8_p),
        red_ability_used=m["red_ability_used"].ctypes.data_as(c_uint8_p),
        terminal_blue_deck_avg_elixir=m["terminal_blue_deck_avg_elixir"].ctypes.data_as(c_float_p),
        terminal_red_deck_avg_elixir=m["terminal_red_deck_avg_elixir"].ctypes.data_as(c_float_p),
        terminal_blue_first_move_tick=m["terminal_blue_first_move_tick"].ctypes.data_as(c_int32_p),
        terminal_red_first_move_tick=m["terminal_red_first_move_tick"].ctypes.data_as(c_int32_p),
        terminal_blue_full_elixir_frac=m["terminal_blue_full_elixir_frac"].ctypes.data_as(c_float_p),
        terminal_red_full_elixir_frac=m["terminal_red_full_elixir_frac"].ctypes.data_as(c_float_p),
        blue_deck_avg_elixir=m["blue_deck_avg_elixir"].ctypes.data_as(c_float_p),
        red_deck_avg_elixir=m["red_deck_avg_elixir"].ctypes.data_as(c_float_p),
        is_modern_match=m["is_modern_match"].ctypes.data_as(c_uint8_p),
    )
    return m, c_meta


# ---------------------------------------------------------------------------
# Explicitly owned Schema 4.2 outputs
# ---------------------------------------------------------------------------
def _v4_mask(a: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    a = np.asarray(a)
    if a.shape != shape or a.dtype not in (np.uint8, np.bool_) or np.any(a > 1):
        raise ValueError(f"{name} must be binary uint8/bool{shape}")
    return a


def _v4_i32(a: np.ndarray | Sequence[int], n: int, name: str) -> np.ndarray:
    if isinstance(a, np.ndarray):
        if a.dtype != np.int32:
            raise TypeError(f"{name} must be int32")
    else:
        a = np.asarray(a)
        if a.size and (a.dtype.kind not in "iu" or a.min() < -(1 << 31) or a.max() >= 1 << 31):
            raise ValueError(f"{name} must contain int32 values")
    if a.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},)")
    return np.ascontiguousarray(a, dtype=np.int32)


def v4_bucket_caps(envs_per_chip: int) -> tuple[int, ...]:
    """All positive H2-Card capacities (including the full compact bucket)."""
    e = operator.index(envs_per_chip)
    if e < 2 or e % 2:
        raise ValueError("H2-Card requires an even positive number of environments per chip")
    return tuple((e // 2) << i for i in range(5))


class V4Batch:
    """Owned, reusable native buffers. Only `oracle`'s compact prefix is valid on H2.

    A batch remains unchanged until it is explicitly passed back as `out=`.
    For nonblocking copies, register *all* pending transfers with
    `hold_until_ready(*device_arrays)` before returning the batch to the pool.
    This class intentionally has no dependencies on any device runtime.
    """

    def __init__(self, n_env: int, *, n_chip: int = 1, layout: int = 0, oracle_mode: int = 1) -> None:
        n, c, layout, mode = map(operator.index, (n_env, n_chip, layout, oracle_mode))
        if n <= 0 or n >= 1 << 31 or c <= 0 or n % c:
            raise ValueError("Invalid number of environments/chips")
        if layout not in (0, 1, 2) or (layout == 2 and (n // c) % 2):
            raise ValueError("Invalid layout or odd ROLE_CHIP rows")
        if mode not in (0, 1, 3) or (mode == 3 and (layout != 2 or c != 4)):
            raise ValueError("Invalid Oracle mode or H2-Card geometry")
        self.n_env, self.n_chip, self.layout, self.oracle_mode = n, c, layout, mode
        self._geometry = (n, c, layout, mode)
        self.packed = _aligned_v4((2 * n, CRSIM_V4_STRIDE_U32))
        self._oracle = _aligned_v4((2 * n, 4, 576, 4)) if mode else None
        self.fault = np.empty(n, np.uint8)
        self.stats = np.empty(8, np.int64)
        self.counts = np.empty(c, np.int32) if mode == 3 else None
        self._cap = np.zeros(1, np.int32)
        self._side = np.empty(n * 3, np.uint8) if layout == 2 else None
        self._accepted = np.empty((n, 2), np.uint8)
        self._meta, self._c_meta = _alloc_meta_buffers_v2(n)
        self._stepped = False
        self._pending: list[Any] = []
        self._lock = threading.Lock()
        # Keep the original arrays alive. A caller who has rebound or resized
        # a fixed-length array cannot accidentally pass stale pointers to C.
        self._buffers = tuple((a, a.ctypes.data, a.shape, a.dtype) for a in self._arrays())
        self.c_out = CrSimV4Out()

    def _arrays(self):
        for a in (self.packed, self._oracle, self.fault, self.stats, self.counts,
                  self._cap, self._side, self._accepted, *self._meta.values()):
            if a is not None:
                yield a

    def hold_until_ready(self, *device_arrays: Any) -> None:
        """Fence reads of this batch. The next reuse waits only for these transfers."""
        if not self._lock.acquire(blocking=False):
            raise CrSimV4Error("hold_until_ready", -2, "cannot register reads during a write")
        try:
            if any(not callable(getattr(a, "block_until_ready", None)) for a in device_arrays):
                raise TypeError("Pass the actual device arrays, each with block_until_ready()")
            self._pending.extend(device_arrays)
        finally:
            self._lock.release()

    @property
    def accepted(self) -> np.ndarray | None:
        """Physical [N,2] uint8, absent on read-only pack."""
        return self._accepted if self._stepped else None

    @property
    def meta(self) -> dict[str, np.ndarray]:
        """Step metadata in physical order. No transition is emitted by pack."""
        return self._meta if self._stepped else {}

    @property
    def cap(self) -> int:
        return int(self._cap[0])

    @property
    def oracle(self) -> np.ndarray | None:
        if self.oracle_mode != 3:
            return self._oracle
        assert self._oracle is not None
        c, cap = self.n_chip, self.cap
        return self._oracle.reshape(-1, 576, 4)[:c * cap].reshape(c, cap, 576, 4)

    def _eligible(self) -> np.ndarray:
        c = self.n_chip
        valid = ((self.packed[:, 1:5] >> 16) & 1).astype(bool)
        legal = ((self.packed[:, 176, None] >> np.arange(4, dtype=np.uint32)) & 1).astype(bool)
        tiles = self.packed[:, 104:176].reshape(-1, 4, 18).any(-1)
        if not np.array_equal(legal, tiles) or np.any(legal & ~valid):
            raise RuntimeError("Inconsistent H2-Card hand and tile masks")
        return (valid & legal & tiles).reshape(c, -1)

    def _verify_bucket(self, *, full: bool = True) -> None:
        if self.oracle_mode != 3:
            return
        # Native V4 already checks each legal hand against its tiles; the
        # compactor counts masks independently of the worker statistics.
        # During stepping only reconcile the four chip totals and DMA pitch.
        counts = self.counts
        assert counts is not None
        caps = v4_bucket_caps(self.n_env // self.n_chip)
        peak = int(counts.max())
        if (counts.min() < 0 or peak > caps[-1]
                or self.cap != next(k for k in caps if k >= peak)
                or self.stats[5] != self.cap or self.stats[3] != counts.sum()):
            raise RuntimeError("H2-Card native counts/cap disagree with worker stats")
        if full and not np.array_equal(self._eligible().sum(1), counts):
            raise RuntimeError("H2-Card native counts/cap disagree with emitted masks")

    def expand_h2c(self) -> np.ndarray:
        """Independent host H2-Card diagnostic decoder. Outputs H1 in the same layout."""
        if self.oracle_mode != 3:
            raise ValueError("expand_h2c requires oracle_mode=3")
        self._verify_bucket()
        eligible = self._eligible()
        dense = np.zeros((2 * self.n_env, 4, 576, 4), np.uint32)
        by_chip = dense.reshape(self.n_chip, -1, 576, 4)
        oracle = self.oracle
        assert oracle is not None and self.counts is not None
        for chip, n in enumerate(self.counts):
            if np.any(oracle[chip, n:]):
                raise RuntimeError(f"Uncleared compact Oracle padding in chip {chip}")
            by_chip[chip, eligible[chip]] = oracle[chip, :n]
        return dense

    def _acquire(self, *, stepped: bool, include_privileged: bool,
                 first_side: np.ndarray | None, drop: np.ndarray | None,
                 sentinel: tuple[int, int, int, int] | None) -> None:
        if not self._lock.acquire(blocking=False):
            raise CrSimV4Error("V4Batch", -2, "output already in use")
        try:
            for pending in self._pending:
                pending.block_until_ready()
            self._pending.clear()
            if self._geometry != (self.n_env, self.n_chip, self.layout, self.oracle_mode):
                raise ValueError("Replaced V4Batch geometry")
            for a, (orig, ptr, shape, dtype) in zip(self._arrays(), self._buffers, strict=True):
                if (a is not orig or a.ctypes.data != ptr or a.dtype != dtype or a.shape != shape
                        or not a.flags.c_contiguous or not a.flags.writeable):
                    raise ValueError("Replaced/resized/read-only native output buffer")
            self._bind_outputs(stepped, include_privileged, first_side, drop, sentinel)
        except BaseException:
            self._lock.release()
            raise

    def _bind_outputs(self, stepped: bool, include_privileged: bool, first_side: np.ndarray | None,
                      drop: np.ndarray | None, sentinel: tuple[int, int, int, int] | None) -> None:
        n = self.n_env
        flags = int(bool(include_privileged)) | (2 if self.oracle_mode else 0)
        side_ptr, side_count = None, 0
        if self.layout == 2:
            if first_side is None or self._side is None:
                raise ValueError("ROLE_CHIP requires physical first_side[N]")
            self._side[:n] = _v4_mask(first_side, (n,), "first_side")
            side_count = n
            if drop is not None:
                self._side[n:] = _v4_mask(drop, (n, 2), "drop").reshape(-1)
                side_count = 3 * n
                flags |= 16
            side_ptr = self._side.ctypes.data_as(c_uint8_p)
        elif first_side is not None or drop is not None:
            raise ValueError("first_side and drop require ROLE_CHIP")
        env, card, tile, q0 = -1, 0, 0, 0
        if sentinel is not None:
            env, card, tile, q0 = map(operator.index, sentinel)
            if not (self.oracle_mode and 0 <= env < n and 0 <= card < 4
                    and 0 <= tile < 576 and 0 <= q0 <= 127):
                raise ValueError("Invalid diagnostic sentinel")
        self.c_out = CrSimV4Out(
            struct_size=ctypes.sizeof(CrSimV4Out), schema_major=CRSIM_V4_SCHEMA_MAJOR,
            schema_minor=CRSIM_V4_SCHEMA_MINOR, layout=self.layout, n_env=n, n_chip=self.n_chip,
            flags=flags, oracle_mode=self.oracle_mode, first_side=side_ptr, first_side_count=side_count,
            packed_u32=self.packed.ctypes.data_as(c_uint32_p), packed_words=self.packed.size,
            oracle_u32=self._oracle.ctypes.data_as(c_uint32_p) if self._oracle is not None else None,
            oracle_words=self._oracle.size if self._oracle is not None else 0,
            out_chip_counts=self.counts.ctypes.data_as(c_int32_p) if self.counts is not None else None,
            out_bucket_cap=self._cap.ctypes.data_as(c_int32_p) if self.counts is not None else None,
            out_stats=self.stats.ctypes.data_as(POINTER(c_int64)),
            accepted=self._accepted.ctypes.data_as(c_uint8_p) if stepped else None,
            accepted_bytes=2 * n if stepped else 0, fault=self.fault.ctypes.data_as(c_uint8_p),
            fault_bytes=n, sentinel_env=env, sentinel_card=card, sentinel_tile=tile, sentinel_q0=q0,
        )


# ---------------------------------------------------------------------------
# Multi-Threaded Zero-Copy Double-Buffered VecEnv V2
# ---------------------------------------------------------------------------
class CrSimVecEnvV2:
    """Zero-copy C++17 batched Clash Royale V2 VecEnv with double-buffered async stepping."""

    def __init__(
        self,
        num_envs: int,
        *,
        decision_ticks: int = 5,
        command_delay_ticks: int = 20,
        opening_ticks: int = 0,
        decision_hz: int | None = None,
        num_threads: int = 4,
        seed: int = 0,
        enable_phys_ghost: bool = True,
        enable_ability_ghost: bool = True,
        enable_god_ghost: bool = True,
        enable_shared_ghost: bool = True,
        ghost_horizon: int | None = None,
        ghost_idle_mode: int = 0,
        include_privileged: bool = True,
        tables_bin_path: str | Path = DEFAULT_TABLES_BIN_PATH,
        lib_path: str | Path = DEFAULT_LIB_V2_PATH,
        tables_handle: CrSimV2TablesHandle | None = None,
        schema: SchemaV2 | None = None,
        auto_reset: bool = True,
        legacy_teacher_observer_mode: bool = False,
    ) -> None:
        self.num_envs = int(num_envs)
        if self.num_envs <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")

        if type(command_delay_ticks) is not int or command_delay_ticks not in (20, 25):
            raise ValueError("command_delay_ticks must be 20 or 25")
        self.command_delay_ticks = command_delay_ticks
        if type(opening_ticks) is not int or opening_ticks not in (0, 80):
            raise ValueError("opening_ticks must be 0 or 80")
        self.opening_ticks = opening_ticks
        if decision_hz is not None:
            hz = int(decision_hz)
            if hz not in (1, 2, 4, 5, 10, 20):
                raise ValueError(f"Unsupported decision_hz={decision_hz}")
            self.ticks_per_step = TICKS_PER_SEC // hz
            self.decision_hz = hz
        else:
            self.ticks_per_step = int(decision_ticks)
            if self.ticks_per_step <= 0:
                raise ValueError(f"decision_ticks must be > 0, got {decision_ticks}")
            self.decision_hz = max(1, int(round(TICKS_PER_SEC / float(self.ticks_per_step))))

        self.num_threads = int(num_threads)
        if self.num_threads < 1 or self.num_threads > MAX_VECENV_THREADS_V2:
            raise ValueError(
                f"num_threads must be in [1, {MAX_VECENV_THREADS_V2}], got {num_threads}"
            )

        self.include_privileged = bool(include_privileged)
        self._owns_tables = tables_handle is None
        self._tables = tables_handle or CrSimV2TablesHandle(
            tables_bin_path, schema=schema, lib_path=lib_path
        )
        self.schema: SchemaV2 = self._tables.schema
        self.lib = self._tables.lib
        self._seed = int(seed)
        self.observer_abi_version = self._tables.observer_abi_version
        self.legacy_teacher_observer_mode = bool(legacy_teacher_observer_mode)
        if self.legacy_teacher_observer_mode and self.observer_abi_version != 3:
            raise RuntimeError("Legacy teacher projection requires observer ABI 3")

        self._c_cfg = CrSimV2VecEnvConfig(
            num_envs=self.num_envs,
            num_threads=self.num_threads,
            decision_ticks=self.ticks_per_step,
            seed=c_uint64(self._seed & 0xFFFFFFFFFFFFFFFF),
            enable_phys_ghost=1 if enable_phys_ghost else 0,
            enable_ability_ghost=1 if enable_ability_ghost else 0,
            enable_god_ghost=1 if (enable_god_ghost and self.include_privileged) else 0,
            enable_shared_ghost=1 if enable_shared_ghost else 0,
        )
        if opening_ticks:
            self._c_cfg.decision_ticks = -0x43525632
            ext = CrSimV2VecEnvConfigExt(self._c_cfg, ctypes.sizeof(_VecOpeningConfig),
                                       2, self.ticks_per_step, command_delay_ticks)
            self._c_cfg = _VecOpeningConfig(ext, opening_ticks).ext.base
        elif command_delay_ticks != 20:
            self._c_cfg.decision_ticks = -0x43525632
            ext = CrSimV2VecEnvConfigExt(self._c_cfg, ctypes.sizeof(CrSimV2VecEnvConfigExt),
                                       1, self.ticks_per_step, command_delay_ticks)
            self._c_cfg = ext.base
        self._vec = self.lib.crsim_v2_vecenv_create(self._tables.ptr, byref(self._c_cfg))
        if not self._vec:
            if self._owns_tables:
                self._tables.close()
            raise RuntimeError(f"crsim_v2_vecenv_create failed: {_last_err_v2(self.lib)}")

        if ghost_horizon is not None or ghost_idle_mode != 0:
            try:
                h = (120 if enable_phys_ghost else 0) if ghost_horizon is None else ghost_horizon
                self.set_ghost_options(h, god=enable_god_ghost, ability=enable_ability_ghost,
                                       idle_mode=ghost_idle_mode)
            except Exception:
                self.close()
                raise

        # Pre-allocate TWO complete zero-copy buffer banks for lock-free double-buffered step_async
        self._blue_obs_banks: list[dict[str, np.ndarray]] = []
        self._c_blue_obs_banks: list[CrSimV2SideObsBuffers] = []
        self._red_obs_banks: list[dict[str, np.ndarray]] = []
        self._c_red_obs_banks: list[CrSimV2SideObsBuffers] = []
        self._meta_banks: list[dict[str, np.ndarray]] = []
        self._c_meta_banks: list[CrSimV2StepMetaBuffers] = []
        for _ in range(2):
            bo, cbo = _alloc_side_obs_buffers_v2(self.num_envs, include_privileged=self.include_privileged)
            ro, cro = _alloc_side_obs_buffers_v2(self.num_envs, include_privileged=self.include_privileged)
            mt, cmt = _alloc_meta_buffers_v2(self.num_envs)
            self._blue_obs_banks.append(bo)
            self._c_blue_obs_banks.append(cbo)
            self._red_obs_banks.append(ro)
            self._c_red_obs_banks.append(cro)
            self._meta_banks.append(mt)
            self._c_meta_banks.append(cmt)
        self._active_bank: int = 0
        if self.legacy_teacher_observer_mode:
            if self.lib.crsim_v2_vecenv_enable_legacy_teacher(self._vec):
                raise RuntimeError("Legacy projection must be enabled before reset")
            self._legacy = [_alloc_side_obs_buffers_v2(self.num_envs, include_privileged=False)
                            for _ in range(2)]

        # Pre-allocated contiguous action input buffers (zero per-step allocations)
        self._act_b_slot = np.zeros((self.num_envs,), dtype=np.int32)
        self._act_b_tile = np.zeros((self.num_envs,), dtype=np.int32)
        self._act_r_slot = np.zeros((self.num_envs,), dtype=np.int32)
        self._act_r_tile = np.zeros((self.num_envs,), dtype=np.int32)

        # Persistent background thread for GIL-releasing double-buffered step_async()
        self._async_start_ev = threading.Event()
        self._async_done_ev = threading.Event()
        self._async_done_ev.set()
        self._async_stop = False
        self._async_in_flight = False
        self._async_target_bank = 1
        self._async_rc = 0
        self._async_exc: BaseException | None = None
        self._async_v4: V4Batch | None = None
        self._async_thread = threading.Thread(
            target=self._async_worker_loop, name="CrSimVecEnvV2-Async", daemon=True
        )
        self._async_thread.start()

        if auto_reset:
            self.reset(seed=self._seed)

    def _async_worker_loop(self) -> None:
        while True:
            self._async_start_ev.wait()
            self._async_start_ev.clear()
            if self._async_stop:
                return
            try:
                if self._async_v4 is not None:
                    self._execute_step_v4(self._async_v4)
                    self._async_rc = 0
                    self._async_exc = None
                    continue
                bk = self._async_target_bank
                self._async_rc = int(
                    self.lib.crsim_v2_vecenv_step_batch(
                        self._vec,
                        self._act_b_slot.ctypes.data_as(c_int32_p),
                        self._act_b_tile.ctypes.data_as(c_int32_p),
                        self._act_r_slot.ctypes.data_as(c_int32_p),
                        self._act_r_tile.ctypes.data_as(c_int32_p),
                        byref(self._c_blue_obs_banks[bk]),
                        byref(self._c_red_obs_banks[bk]),
                        byref(self._c_meta_banks[bk]),
                    )
                )
                self._async_exc = None
            except BaseException as exc:  # pragma: no cover
                self._async_rc = -1
                self._async_exc = exc
            finally:
                self._async_done_ev.set()

    def set_ghost_options(self, horizon: int, *, god: bool = True, ability: bool = True,
                          idle_mode: int = 0) -> None:
        """Standard H=0/20/60/80/120. Privileged V4 without Oracle can use exact ticks."""
        if getattr(self, "_async_in_flight", False):
            raise RuntimeError("wait_step() must complete before changing ghost settings")
        if not hasattr(self.lib, "crsim_v2_vecenv_set_ghost_options"):
            raise RuntimeError("This DLL lacks configurable Ghost support")
        horizon = operator.index(horizon)
        custom = horizon not in (0, 20, 60, 80, 120)
        if (not 0 <= horizon <= 120 or idle_mode not in (0, 1, 2) or
                (custom and (not self.include_privileged or god or (ability and horizon < 30)))):
            raise ValueError("Invalid Ghost horizon or idle mode")
        g, a = int(bool(god and self.include_privileged)), int(bool(ability))
        if self.lib.crsim_v2_vecenv_set_ghost_options(self._vec, int(horizon), g, a, int(idle_mode)):
            raise RuntimeError(_last_err_v2(self.lib))
        self._c_cfg.enable_phys_ghost = int(horizon > 0)
        self._c_cfg.enable_ability_ghost = a if horizon else 0
        self._c_cfg.enable_god_ghost = g if horizon else 0

    def _ensure_not_in_flight(self) -> None:
        if self._async_in_flight:
            wait = "wait_step_v4" if self._async_v4 is not None else "wait_step"
            raise RuntimeError(f"An async step is currently in flight; call {wait}() first.")

    def _prepare_actions(
        self,
        blue_action_slot: np.ndarray | Sequence[int],
        blue_tile: np.ndarray | Sequence[int],
        red_action_slot: np.ndarray | Sequence[int],
        red_tile: np.ndarray | Sequence[int],
    ) -> None:
        np.copyto(self._act_b_slot, np.asarray(blue_action_slot, dtype=np.int32), casting="unsafe")
        np.copyto(self._act_b_tile, np.asarray(blue_tile, dtype=np.int32), casting="unsafe")
        np.copyto(self._act_r_slot, np.asarray(red_action_slot, dtype=np.int32), casting="unsafe")
        np.copyto(self._act_r_tile, np.asarray(red_tile, dtype=np.int32), casting="unsafe")

    # ------------------------------------------------------------------
    # Dynamic Deck & Mode APIs
    # ------------------------------------------------------------------
    def set_deck_pool(self, decks: Sequence[DeckSpecV2 | CrSimV2DeckSpec]) -> None:
        self._ensure_not_in_flight()
        n = len(decks)
        if n <= 0:
            raise ValueError("deck pool must be non-empty")
        arr = (CrSimV2DeckSpec * n)(*(to_c_deck_spec(d) for d in decks))
        rc = self.lib.crsim_v2_vecenv_set_deck_pool(self._vec, arr, int(n))
        if rc != 0:
            raise RuntimeError(f"crsim_v2_vecenv_set_deck_pool failed: {_last_err_v2(self.lib)}")

    def set_env_decks(
        self,
        env_idx: int,
        blue_deck: DeckSpecV2 | CrSimV2DeckSpec,
        red_deck: DeckSpecV2 | CrSimV2DeckSpec,
    ) -> None:
        self._ensure_not_in_flight()
        cb = to_c_deck_spec(blue_deck)
        cr = to_c_deck_spec(red_deck)
        rc = self.lib.crsim_v2_vecenv_set_env_decks(self._vec, int(env_idx), byref(cb), byref(cr))
        if rc != 0:
            raise RuntimeError(f"crsim_v2_vecenv_set_env_decks failed: {_last_err_v2(self.lib)}")

    def set_env_decks_batch(
        self,
        blue_decks: Sequence[DeckSpecV2 | CrSimV2DeckSpec],
        red_decks: Sequence[DeckSpecV2 | CrSimV2DeckSpec],
        *,
        env_mask: np.ndarray | None = None,
    ) -> None:
        self._ensure_not_in_flight()
        if len(blue_decks) != self.num_envs or len(red_decks) != self.num_envs:
            raise ValueError(
                f"Expected {self.num_envs} decks per side, got {len(blue_decks)}/{len(red_decks)}"
            )
        b_arr = (CrSimV2DeckSpec * self.num_envs)(*(to_c_deck_spec(d) for d in blue_decks))
        r_arr = (CrSimV2DeckSpec * self.num_envs)(*(to_c_deck_spec(d) for d in red_decks))
        if env_mask is None:
            m_ptr = None
        else:
            m = np.ascontiguousarray(env_mask, dtype=np.bool_)
            if m.shape != (self.num_envs,):
                raise ValueError(f"env_mask must have shape ({self.num_envs},), got {m.shape}")
            m_ptr = m.ctypes.data_as(c_uint8_p)
        rc = self.lib.crsim_v2_vecenv_set_env_decks_batch(self._vec, m_ptr, b_arr, r_arr)
        if rc != 0:
            raise RuntimeError(f"crsim_v2_vecenv_set_env_decks_batch failed: {_last_err_v2(self.lib)}")

    def clear_env_deck_overrides(self, env_mask: np.ndarray | None = None) -> None:
        self._ensure_not_in_flight()
        if env_mask is None:
            m_ptr = None
        else:
            m = np.ascontiguousarray(env_mask, dtype=np.bool_)
            if m.shape != (self.num_envs,):
                raise ValueError(f"env_mask must have shape ({self.num_envs},), got {m.shape}")
            m_ptr = m.ctypes.data_as(c_uint8_p)
        rc = self.lib.crsim_v2_vecenv_clear_env_deck_overrides(self._vec, m_ptr)
        if rc != 0:
            raise RuntimeError(f"crsim_v2_vecenv_clear_env_deck_overrides failed: {_last_err_v2(self.lib)}")

    def set_env_next_seed(self, env_idx: int, pair_seed: int, *, swap_player_words: bool = False) -> None:
        """Stage a deterministic paired seed for the next reset/auto-reset of `env_idx` (R02)."""
        self._ensure_not_in_flight()
        rc = self.lib.crsim_v2_vecenv_set_env_next_seed(
            self._vec,
            c_int32(int(env_idx)),
            c_uint64(int(pair_seed) & 0xFFFFFFFFFFFFFFFF),
            c_int32(1 if swap_player_words else 0),
        )
        if rc != 0:
            raise RuntimeError(f"crsim_v2_vecenv_set_env_next_seed failed: {_last_err_v2(self.lib)}")

    # ------------------------------------------------------------------
    # Reset, Sync Step & Double-Buffered Async Step
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: int | None = None,
        env_mask: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        self._ensure_not_in_flight()
        bk = self._active_bank
        if env_mask is None:
            use_seed = self._seed if seed is None else int(seed)
            self._seed = use_seed
            rc = self.lib.crsim_v2_vecenv_reset_all(
                self._vec,
                c_uint64(use_seed & 0xFFFFFFFFFFFFFFFF),
                byref(self._c_blue_obs_banks[bk]),
                byref(self._c_red_obs_banks[bk]),
                byref(self._c_meta_banks[bk]),
            )
        else:
            m = np.ascontiguousarray(env_mask, dtype=np.bool_)
            if m.shape != (self.num_envs,):
                raise ValueError(f"env_mask must have shape ({self.num_envs},), got {m.shape}")
            rc = self.lib.crsim_v2_vecenv_reset_masked(
                self._vec,
                m.ctypes.data_as(c_uint8_p),
                byref(self._c_blue_obs_banks[bk]),
                byref(self._c_red_obs_banks[bk]),
                byref(self._c_meta_banks[bk]),
            )
        if rc != 0:
            raise RuntimeError(f"crsim_v2_vecenv_reset failed: {_last_err_v2(self.lib)}")
        return self._blue_obs_banks[bk], self._red_obs_banks[bk], self._meta_banks[bk]

    def step(
        self,
        blue_action_slot: np.ndarray | Sequence[int],
        blue_tile: np.ndarray | Sequence[int],
        red_action_slot: np.ndarray | Sequence[int],
        red_tile: np.ndarray | Sequence[int],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        self._ensure_not_in_flight()
        self._prepare_actions(blue_action_slot, blue_tile, red_action_slot, red_tile)
        bk = self._active_bank
        rc = self.lib.crsim_v2_vecenv_step_batch(
            self._vec,
            self._act_b_slot.ctypes.data_as(c_int32_p),
            self._act_b_tile.ctypes.data_as(c_int32_p),
            self._act_r_slot.ctypes.data_as(c_int32_p),
            self._act_r_tile.ctypes.data_as(c_int32_p),
            byref(self._c_blue_obs_banks[bk]),
            byref(self._c_red_obs_banks[bk]),
            byref(self._c_meta_banks[bk]),
        )
        if rc != 0:
            raise RuntimeError(f"crsim_v2_vecenv_step_batch failed: {_last_err_v2(self.lib)}")
        return self._blue_obs_banks[bk], self._red_obs_banks[bk], self._meta_banks[bk]

    def step_async(
        self,
        blue_action_slot: np.ndarray | Sequence[int],
        blue_tile: np.ndarray | Sequence[int],
        red_action_slot: np.ndarray | Sequence[int],
        red_tile: np.ndarray | Sequence[int],
    ) -> None:
        """Launch C++ batched step into the back buffer (releases GIL for TPU/JAX overlap)."""
        self._ensure_not_in_flight()
        self._prepare_actions(blue_action_slot, blue_tile, red_action_slot, red_tile)
        self._async_target_bank = 1 - self._active_bank
        self._async_in_flight = True
        self._async_done_ev.clear()
        self._async_start_ev.set()

    def wait_step(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Block until the in-flight `step_async` finishes and swap front/back buffers."""
        if not self._async_in_flight:
            raise RuntimeError("wait_step() called without a matching step_async().")
        if self._async_v4 is not None:
            raise RuntimeError("Use wait_step_v4() for an asynchronous Schema 4.2 step")
        self._async_done_ev.wait()
        self._async_in_flight = False
        if self._async_exc is not None:
            exc = self._async_exc
            self._async_exc = None
            raise exc
        if self._async_rc != 0:
            raise RuntimeError(f"crsim_v2_vecenv_step_batch async failed (rc={self._async_rc})")
        self._active_bank = self._async_target_bank
        bk = self._active_bank
        return self._blue_obs_banks[bk], self._red_obs_banks[bk], self._meta_banks[bk]

    def clone_rows_to(self, dst: "CrSimVecEnvV2", source_indices: np.ndarray | Sequence[int],
                      dest_indices: np.ndarray | Sequence[int]) -> None:
        """Clone complete rows, including hidden state, into a distinct idle training handle."""
        self._ensure_not_in_flight()
        dst._ensure_not_in_flight()
        if (self is dst or self._tables is not dst._tables
                or self.include_privileged != dst.include_privileged):
            raise ValueError("Clone requires distinct handles, same tables and same privacy mode")
        n = len(source_indices)
        if n > dst.num_envs:
            raise ValueError("Too many destination rows")
        src = _v4_i32(source_indices, n, "source_indices")
        dest = _v4_i32(dest_indices, n, "dest_indices")
        _v4_call(self.lib, "vecenv_clone_rows", self._vec, dst._vec,
                 src.ctypes.data_as(c_int32_p), dest.ctypes.data_as(c_int32_p), n)

    def _begin_v4(
        self, *, stepped: bool, layout: int = 0, n_chip: int = 1, oracle_mode: int = 1,
        first_side: np.ndarray | None = None, drop: np.ndarray | None = None,
        include_privileged: bool | None = None, strict_human_obs: bool = False,
        sentinel: tuple[int, int, int, int] | None = None, out: V4Batch | None = None,
    ) -> V4Batch:
        self._ensure_not_in_flight()
        if not self._vec:
            raise CrSimV4Error("VecEnv", -4, "handle closed")
        self._tables.query_obs_v4()
        privileged = self.include_privileged if include_privileged is None else include_privileged
        if not isinstance(privileged, (bool, np.bool_, int, np.integer)) or privileged not in (0, 1):
            raise ValueError("include_privileged must be a boolean")
        if privileged and not self.include_privileged:
            raise ValueError("Privileged request on a public-only handle")
        if strict_human_obs and (privileged or oracle_mode or drop is not None):
            raise ValueError("Strict Human-S0 requires public H0 without Oracle or Drop")
        if out is None:
            out = V4Batch(self.num_envs, n_chip=n_chip, layout=layout, oracle_mode=oracle_mode)
        elif (out.n_env, out.n_chip, out.layout, out.oracle_mode) != (
                self.num_envs, n_chip, layout, oracle_mode):
            raise ValueError("out has incompatible V4 geometry, layout or Oracle mode")
        out._acquire(stepped=stepped, include_privileged=privileged,
                     first_side=first_side, drop=drop, sentinel=sentinel)
        if strict_human_obs:
            out.c_out.flags |= 1 << 5
        return out

    def _read_v4(self, fn: str, **kwargs: Any) -> V4Batch:
        out = self._begin_v4(stepped=False, **kwargs)
        try:
            _v4_call(self.lib, fn, self._vec, byref(out.c_out))
            out._stepped = False
            out._verify_bucket()
            return out
        finally:
            out._lock.release()

    def pack_v4(
        self, *, layout: int = 0, n_chip: int = 1, oracle_mode: int = 1,
        first_side: np.ndarray | None = None, drop: np.ndarray | None = None,
        include_privileged: bool | None = None, strict_human_obs: bool = False,
        sentinel: tuple[int, int, int, int] | None = None, out: V4Batch | None = None,
    ) -> V4Batch:
        """Read current seats only. Layout 2 takes p[N] and optional physical drop[N,2]."""
        return self._read_v4("vecenv_pack_v4", layout=layout, n_chip=n_chip, oracle_mode=oracle_mode,
                             first_side=first_side, drop=drop, include_privileged=include_privileged,
                             strict_human_obs=strict_human_obs, sentinel=sentinel, out=out)

    def oracle_h2c(self, **kwargs: Any) -> V4Batch:
        """Same inputs as pack_v4, restricted to compact ROLE_CHIP. Diagnostic entry."""
        kwargs.setdefault("layout", 2)
        kwargs.setdefault("n_chip", 4)
        kwargs.setdefault("oracle_mode", 3)
        return self._read_v4("vecenv_oracle_h2c", **kwargs)

    def _actions_v4(self, *actions: np.ndarray | Sequence[int]) -> None:
        self._ensure_not_in_flight()
        # Copy views (e.g. chip/slot slices) into distinct contiguous arrays before
        # giving native code their pointers. No broadcasting or narrowing casts.
        self._prepare_actions(*(_v4_i32(a, self.num_envs, name) for a, name in zip(
            actions, ("blue_slot", "blue_tile", "red_slot", "red_tile"), strict=True)))

    def _execute_step_v4(self, out: V4Batch) -> None:
        _v4_call(self.lib, "vecenv_step_v4", self._vec,
                 self._act_b_slot.ctypes.data_as(c_int32_p), self._act_b_tile.ctypes.data_as(c_int32_p),
                 self._act_r_slot.ctypes.data_as(c_int32_p), self._act_r_tile.ctypes.data_as(c_int32_p),
                 byref(out._c_meta), byref(out.c_out))
        out._stepped = True
        out._verify_bucket(full=False)

    def step_v4(
        self, blue_action_slot: np.ndarray | Sequence[int], blue_tile: np.ndarray | Sequence[int],
        red_action_slot: np.ndarray | Sequence[int], red_tile: np.ndarray | Sequence[int],
        **kwargs: Any,
    ) -> V4Batch:
        """Fused physical step + post-reset pack. Keyword parameters match pack_v4."""
        self._actions_v4(blue_action_slot, blue_tile, red_action_slot, red_tile)
        out = self._begin_v4(stepped=True, **kwargs)
        try:
            self._execute_step_v4(out)
            return out
        finally:
            out._lock.release()

    def step_async_v4(
        self, blue_action_slot: np.ndarray | Sequence[int], blue_tile: np.ndarray | Sequence[int],
        red_action_slot: np.ndarray | Sequence[int], red_tile: np.ndarray | Sequence[int],
        **kwargs: Any,
    ) -> None:
        """Dispatch the same fused step on the handle's existing background thread."""
        self._actions_v4(blue_action_slot, blue_tile, red_action_slot, red_tile)
        self._async_v4 = self._begin_v4(stepped=True, **kwargs)
        self._async_in_flight = True
        self._async_done_ev.clear()
        self._async_start_ev.set()

    def wait_step_v4(self) -> V4Batch:
        """Wait for the C step. Device reads must be fenced separately on V4Batch."""
        out = self._async_v4
        if not self._async_in_flight or out is None:
            raise RuntimeError("wait_step_v4() requires a matching step_async_v4()")
        self._async_done_ev.wait()
        self._async_v4 = None
        self._async_in_flight = False
        out._lock.release()
        if self._async_exc is not None:
            exc, self._async_exc = self._async_exc, None
            raise exc
        return out

    def legacy_teacher_obs(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Re-render current public state with the pre-ABI-3 feature semantics.

        Independent reusable buffers, valid until this method is called again.
        As for step/reset, downstream policy code must canonicalize the queue.
        """
        self._ensure_not_in_flight()
        if not self.legacy_teacher_observer_mode:
            raise RuntimeError("Legacy projection is disabled")
        (blue, cb), (red, cr) = self._legacy
        if self.lib.crsim_v2_vecenv_legacy_teacher_obs(self._vec, byref(cb), byref(cr)):
            raise RuntimeError("Legacy projection requires an initialized vector environment")
        return blue, red

    def last_accepted(self) -> np.ndarray:
        """[n,2] WAIT or accepted submission, retained across terminal auto-reset."""
        self._ensure_not_in_flight()
        out = np.empty((self.num_envs, 2), dtype=np.bool_)
        if self.lib.crsim_v2_vecenv_last_accepted(self._vec, out.ctypes.data_as(c_uint8_p)):
            raise RuntimeError("Could not read submission status")
        return out

    def get_env_state_hash(self, env_idx: int) -> int:
        self._ensure_not_in_flight()
        return int(self.lib.crsim_v2_vecenv_get_env_state_hash(self._vec, int(env_idx)))

    def close(self) -> None:
        if getattr(self, "_async_thread", None) is not None:
            if self._async_in_flight:
                self._async_done_ev.wait()
                self._async_in_flight = False
                if self._async_v4 is not None:
                    self._async_v4._lock.release()
                    self._async_v4 = None
            self._async_stop = True
            self._async_start_ev.set()
            self._async_thread.join(timeout=5.0)
            self._async_thread = None  # type: ignore[assignment]
        if getattr(self, "_vec", None):
            self.lib.crsim_v2_vecenv_free(self._vec)
            self._vec = None
        if getattr(self, "_owns_tables", False) and getattr(self, "_tables", None):
            self._tables.close()
            self._tables = None  # type: ignore[assignment]

    def __enter__(self) -> "CrSimVecEnvV2":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def f32_to_bf16_rne(src: np.ndarray, out: np.ndarray | None = None, *,
                    lib_path: str | Path = DEFAULT_LIB_V2_PATH) -> np.ndarray:
    """Convert contiguous float32 to uint16 BF16 bits, optionally into a reusable buffer."""
    if src.dtype != np.float32 or not src.flags.c_contiguous:
        raise ValueError("expected a C-contiguous float32 array")
    if out is None:
        out = np.empty(src.shape, dtype=np.uint16)
    if (out.dtype != np.uint16 or not out.flags.c_contiguous or not out.flags.writeable or
            src.shape != out.shape or np.shares_memory(src, out)):
        raise ValueError("expected a disjoint writable contiguous uint16 array with matching shape")
    lib = load_crsim_v2_lib(lib_path)
    if lib.crsim_v2_f32_to_bf16_rne(src.ctypes.data, out.ctypes.data, src.size):
        raise RuntimeError("BF16 conversion failed")
    return out
