"""Single-Source Schema V2 & Exact Symmetry Contract (`train_v2/schema_v2.py`).

Byte-for-byte aligned with `sim/include/crsim/sim_capi_v2.h` (`CRSIM_V2_ABI_VERSION = 20261210`).
Directly parses `sim/build/tables_17.456.261210.bin` (CRTB v1 binary format, zero external
JSON dependency on Cloud TPU VMs) to produce:
  - Full zero-collision vocabularies (128-MXU aligned):
      * `V_CARD = 256` (0=PAD, 1..124 base playable cards, 125..170 46 active Evos,
        171..189 19 Heroes [18 active + GiantBuffer_hero], 190..224 35 active Abilities,
        225..228 4 Tower Troops, 229..255 reserved)
      * `V_ENTITY = 1536` (0=PAD, 1..764 UnitRow, 765..1148 ProjectileRow,
        1149..1447 AreaEffectRow, 1448..1535 reserved)
  - `X_static_card [256, 64]` & `X_static_ent [1536, 64]` (float32) including L11 scaled
    combat stats + compressed 122-class `ActionClassType` mechanism fingerprints
  - `card_mech_multihot [256, 128]` (float32) full 122-class ActionClassType multi-hot
  - `card_field_props` lookup tables for TPU on-chip `CardField[4, 32, 18, 8]`
  - Dynamic slot resolution helpers for `Mirror` and `MergeMaiden` (Spirit Empress)
  - 7-slot action space (`Gate(2) / Option(6) / Tile(576)`) & exact X-mirror symmetry
    (including even-footprint `18 - tx` for `Tesla`, `Tesla_EV1`, `GoblinDrill`, `GoblinDrill_EV1`)
  - Deterministic SHA-256 fingerprint (`schema_sha256`)

Zero-leakage: never loads opponent bots, privileged opponent state or evaluation assets.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Frozen ABI & Layout Constants (MUST match sim/include/crsim/sim_capi_v2.h 100%)
# ---------------------------------------------------------------------------
ABI_VERSION_V2: int = 20261210
SCHEMA_VERSION_V2: str = "cr_v2_flagship_1.0"
TABLE_VERSION_V2: str = "17.456.261210"

DEFAULT_TABLES_BIN_PATH: Path = (
    Path(__file__).resolve().parents[3] / "sim" / "build" / "tables_17.456.261210.bin"
)

# Vocabularies (MXU 128-aligned)
V_CARD: int = 256
V_ENTITY: int = 1536
N_BASE_CARDS: int = 124
N_STANDARD_CARDS: int = 113
N_CHAMPION_CARDS: int = 9
N_EVO_CARDS: int = 46
N_HERO_SLOTS: int = 19
N_ACTIVE_HERO_CARDS: int = 18
N_ABILITIES: int = 35
N_TOWER_TROOPS: int = 4
N_ACTION_CLASSES: int = 123  # ActionClassType 0..122 (122 non-unknown classes)
D_MECH_MULTIHOT: int = 128   # 128-aligned

CARD_BASE_OFFSET: int = 1
CARD_EVO_OFFSET: int = 125
CARD_HERO_OFFSET: int = 171
CARD_ABILITY_OFFSET: int = 190
CARD_TOWER_OFFSET: int = 225

ENT_UNIT_OFFSET: int = 1
ENT_PROJ_OFFSET: int = 765
ENT_AOE_OFFSET: int = 1149

# Card forms
FORM_BASIC: int = 0
FORM_EVO: int = 1
FORM_HERO: int = 2
FORM_MIRRORED: int = 3
N_CARD_FORMS: int = 4

# Deck slot flags (match crsim::SLOT_FLAG_*)
SLOT_FLAG_BASIC: int = 0
SLOT_FLAG_EVO: int = 1
SLOT_FLAG_HERO: int = 2

# Static prior dimensions
D_STATIC_CARD: int = 64
D_STATIC_ENT: int = 64

# Token counts (T_ACTOR = 64, T_STRAT = 24, T_CRITIC = 80)
N_GLOBAL: int = 1
N_HAND: int = 4
N_QUEUE: int = 4
N_ABILITY: int = 2
N_OWN_PENDING: int = 4
N_OPP_CYCLE: int = 8
N_OPP_RECENT: int = 16
N_OPP_HIST_TOKENS: int = 12  # 8 unique FIFO cycle + 4 latest chronological events
N_TOWERS: int = 6            # [own_L, own_R, own_K, opp_L, opp_R, opp_K]
N_NON_TOWER_ENT: int = 31
N_ARENA_ENT: int = 37        # 6 towers + 31 non-tower entities
T_ACTOR: int = 64            # 1 + 4 + 4 + 2 + 4 + 12 + 37 = 64
T_STRAT: int = 24            # 1 Global + 2 Mem + 4 Hand + 4 Queue + 2 Abil + 8 OppCycle + 3 Lane/Threat
N_OPP_HAND: int = 4
N_OPP_QUEUE: int = 4
N_OPP_PENDING: int = 4
N_PRIV_MACRO: int = 4
T_CRITIC: int = 80           # 64 + 16 = 80

# Action space: 7 slots (0=WAIT, 1..4=HAND[0..3], 5..6=ABILITY[0..1]), Gate(2)/Option(6)/Tile(576)
A_SLOTS: int = 7
A_GATE: int = 2              # 0=WAIT, 1=ACT
A_OPTIONS: int = 6           # 0..3=HAND[0..3], 4..5=ABILITY[0..1]
GRID_H: int = 32
GRID_W: int = 18
N_TILES: int = GRID_H * GRID_W  # 576
BASE_MAP_CH: int = 12
CARD_FIELD_CH: int = 8

# Feature dimensions per obs_v3 buffer (exact match to sim_capi_v2.h)
D_GLOBAL: int = 64
D_HAND: int = 20
D_QUEUE: int = 12
D_ABILITY: int = 24
D_PENDING: int = 12
D_OPP_CYCLE: int = 16
D_OPP_RECENT: int = 8
D_ENTITY: int = 56
D_PRIV_GLOBAL: int = 24

# ---------------------------------------------------------------------------
# Canonical Feature Column Constants (Single Source of Truth = sim_capi_v2.cpp)
# ---------------------------------------------------------------------------
# entity_feats (D=56) — verified against sim/src/sim_capi_v2.cpp:2605-2731
EF_IS_OWN: int = 0
EF_X: int = 1
EF_Y: int = 2
EF_VX: int = 3
EF_VY: int = 4
EF_HP_REL: int = 5
EF_HP_SYMLOG: int = 6
EF_SHIELD_REL: int = 7
EF_SHIELD_SYMLOG: int = 8
EF_IS_UNIT: int = 9              # 1.0 for ALL CharacterSlots (troops + towers + buildings)
EF_IS_PROJ: int = 10             # 1.0 for Projectile
EF_IS_AOE: int = 11              # 1.0 for AreaEffect
EF_IS_TOWER: int = 12            # 1.0 for Crown/King Tower
EF_IS_BUILDING_OR_TOWER: int = 13  # 1.0 for c.is_tower || c.building
EF_IS_AIR: int = 14
EF_HAS_SHIELD: int = 15
EF_DEPLOYING: int = 16
EF_CHARGING: int = 17
EF_FROZEN: int = 18
EF_SLOWED: int = 19
EF_RAGED: int = 20
EF_STUNNED: int = 21
EF_INVISIBLE: int = 22
EF_ATTACKING: int = 23
EF_TGT_TOWER: int = 24
EF_ACTIVE: int = 25
EF_DEPLOY_CD: int = 26
EF_ATK_TIMER: int = 27
EF_HAS_TARGET: int = 28
EF_DMG_SYMLOG: int = 29          # symlog10(damage)
EF_RANGE: int = 30               # range / 12000.0
EF_SPEED: int = 31               # unit speed / 150.0 or proj speed / 1200.0
EF_SPLASH: int = 32              # splash or aoe/proj radius / 5000.0
EF_LIFETIME_FRAC: int = 33       # building or aoe remaining life fraction
EF_ATTACKS_AIR: int = 34         # c.is_tower || u.attacks_air (or proj/aoe hits air)
EF_TGT_BLDG_ONLY: int = 35       # u.target_only_buildings
EF_AIM_X: int = 36
EF_AIM_Y: int = 37
EF_G20_X: int = 38
EF_G20_Y: int = 39
EF_G20_HP: int = 40
EF_G20_ALIVE: int = 41
EF_G20_TGT_TOWER: int = 42
EF_G60_X: int = 43
EF_G60_Y: int = 44
EF_G60_HP: int = 45
EF_G60_ALIVE: int = 46
EF_G60_TGT_TOWER: int = 47
EF_G120_ALIVE: int = 48
EF_G120_HP: int = 49
EF_IS_CHAMP: int = 50
EF_IS_CLONE: int = 51
EF_Z_NORM: int = 52
EF_ATK_COUNT: int = 53
EF_MASS_NORM: int = 54
EF_BUFF_COUNT: int = 55

# global_feats (D=64) — verified against sim/src/sim_capi_v2.cpp:2733-2780
GF_TIME_LEFT: int = 0
GF_RATE_MULT: int = 1
GF_OVERTIME: int = 2
GF_TIEBREAK: int = 3
GF_OWN_ELIXIR: int = 4           # total elixir * 0.1
GF_FREE_ELIXIR: int = 5          # free (unpromised) elixir * 0.1
GF_PROMISED_ELIXIR: int = 6
GF_OPP_ELX_LO: int = 7
GF_OPP_ELX_EST: int = 8
GF_OPP_ELX_HI: int = 9
GF_OPP_ELX_SPAN: int = 10
GF_ELX_DIFF: int = 11
GF_OWN_CROWNS: int = 12          # own_crowns / 3.0
GF_OPP_CROWNS: int = 13          # opp_crowns / 3.0
GF_OWN_KING_AWAKE: int = 14      # own_k_awake
GF_OPP_KING_AWAKE: int = 15      # opp_k_awake
GF_TW_REL_HP_START: int = 16     # [16..22)
GF_TW_ABS_HP_START: int = 22     # [22..28)
GF_TICK_NORM: int = 54
GF_IS_MODERN: int = 55
GF_OWN_HAS_PLAYED: int = 56
GF_OPP_HAS_PLAYED: int = 57      # strictly causal public observation (F04)

# pending_feats (D=12) — verified against sim/src/sim_capi_v2.cpp:2244-2254
PF_EXISTS: int = 0
PF_X: int = 1
PF_Y: int = 2
PF_TIME_REM: int = 3
PF_COST_NORM: int = 4

# PhysGhost / AbilityGhost horizons
GHOST_T1: int = 20
GHOST_T2: int = 60
GHOST_T3: int = 120
ABILITY_GHOST_T: int = 30

# Token slices inside T_ACTOR = 64
TOKEN_SLICES_V2: dict[str, tuple[int, int]] = {
    "global": (0, 1),
    "hand": (1, 5),
    "queue": (5, 9),
    "ability": (9, 11),
    "own_pending": (11, 15),
    "opp_hist": (15, 27),
    "opp_cycle": (15, 23),
    "opp_recent4": (23, 27),
    "arena": (27, 64),
    "towers": (27, 33),
    "non_tower_entities": (33, 64),
}

# Exact X-mirror swap pairs & coordinate feature indices
GLOBAL_SWAP_PAIRS: tuple[tuple[int, int], ...] = (
    (16, 17), (19, 20),  # current tower rel HP L<->R
    (22, 23), (25, 26),  # current tower abs HP L<->R
    (28, 29), (31, 32),  # PhysGhost t+20 tower dmg L<->R
    (34, 35), (37, 38),  # PhysGhost t+60 tower dmg L<->R
    (40, 41), (43, 44),  # PhysGhost t+120 tower dmg L<->R
    (46, 47), (48, 49),  # own/opp tower hit ETA L<->R
    (50, 51), (52, 53),  # inflight spell tower dmg L<->R
)
PRIV_GLOBAL_SWAP_PAIRS: tuple[tuple[int, int], ...] = (
    (8, 9), (11, 12),    # GodGhost t+20 tower dmg delta L<->R
    (14, 15), (17, 18),  # GodGhost t+60 tower dmg delta L<->R
)
TOWER_SWAP_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (3, 4))

# Precomputed NumPy index arrays & modified-key set for fast X-mirroring
GLOBAL_SWAP_A: np.ndarray = np.array([a for a, _ in GLOBAL_SWAP_PAIRS], dtype=np.intp)
GLOBAL_SWAP_B: np.ndarray = np.array([b for _, b in GLOBAL_SWAP_PAIRS], dtype=np.intp)
PRIV_GLOBAL_SWAP_A: np.ndarray = np.array([a for a, _ in PRIV_GLOBAL_SWAP_PAIRS], dtype=np.intp)
PRIV_GLOBAL_SWAP_B: np.ndarray = np.array([b for _, b in PRIV_GLOBAL_SWAP_PAIRS], dtype=np.intp)
TOWER_SWAP_A: np.ndarray = np.array([a for a, _ in TOWER_SWAP_PAIRS], dtype=np.intp)
TOWER_SWAP_B: np.ndarray = np.array([b for _, b in TOWER_SWAP_PAIRS], dtype=np.intp)
MIRROR_MODIFIED_OBS_KEYS: frozenset[str] = frozenset(
    {
        "global_feats",
        "ability_feats",
        "own_pending_feats",
        "opp_cycle_feats",
        "opp_recent_feats",
        "entity_feats",
        "entity_ids",
        "entity_card_ids",
        "entity_mask",
        "entity_target_slot",
        "base_map",
        "legal_tile_mask",
        "priv_global",
        "opp_pending_feats",
    }
)

# Coordinate indices inside feature arrays
ENTITY_X_INDICES: tuple[int, ...] = (1, 36, 38, 43)  # x_norm, aim_x_norm, x20_norm, x60_norm
ENTITY_NEGATE_INDICES: tuple[int, ...] = (3,)        # vx_norm
ABILITY_X_IDX: int = 7
PENDING_X_IDX: int = 1
OPP_CYCLE_X_IDX: int = 5
OPP_RECENT_X_IDX: int = 1
PRIV_GLOBAL_INFLIGHT_X_IDX: int = 22

# Canonical 113 standard cards (IDs 1..113, exact V1 order)
STANDARD_113_NAMES: tuple[str, ...] = (
    "AngryBarbarians", "Archer", "Assassin", "AxeMan", "BabyDragon",
    "Balloon", "Barbarians", "Bats", "BattleHealer", "BattleRam",
    "Berserker", "BlowdartGoblin", "Bomber", "Bowler", "DarkPrince",
    "DarkWitch", "DartBarrell", "ElectroDragon", "ElectroGiant", "ElectroSpirit",
    "ElectroWizard", "EliteArcher", "ElixirGolem", "FireSpirits", "Firecracker",
    "Fisherman", "Ghost", "Giant", "GiantBuffer", "GiantSkeleton",
    "GoblinDemolisher", "GoblinGang", "GoblinGiant", "GoblinMachine", "Goblins",
    "Golem", "HogRider", "Hunter", "IceGolemite", "IceSpirits",
    "IceWizard", "InfernoDragon", "Knight", "LavaHound", "MegaKnight",
    "MegaMinion", "Miner", "MiniPekka", "MiniSparkys", "MinionGiant",
    "MinionHorde", "Minions", "MovingCannon", "Musketeer", "Pekka",
    "Phoenix", "Prince", "Princess", "RageBarbarian", "RamRider",
    "Rascals", "Ronin", "RoyalGiant", "RoyalHogs", "RoyalRecruits",
    "SkeletonArmy", "SkeletonBalloon", "SkeletonDragons", "SkeletonWarriors", "Skeletons",
    "SpearGoblins", "SuspiciousBush", "ThreeMusketeers", "Valkyrie", "Wallbreakers",
    "Witch", "WitchMother", "Wizard", "ZapMachine", "BarbarianHut",
    "BombTower", "Cannon", "Elixir Collector", "FirespiritHut", "GoblinCage",
    "GoblinDrill", "GoblinHut", "InfernoTower", "Mortar", "Tesla",
    "Tombstone", "Xbow", "Arrows", "BarbLog", "Clone",
    "DarkMagic", "Earthquake", "Fireball", "Freeze", "GoblinBarrel",
    "GoblinCurse", "Graveyard", "Heal", "Lightning", "Log",
    "Poison", "Rage", "Rocket", "RoyalDelivery", "Snowball",
    "Tornado", "Vines", "Zap",
)

# 9 Champions (IDs 114..122) + Mirror (123) + MergeMaiden (124)
CHAMPION_9_NAMES: tuple[str, ...] = (
    "ArcherQueen", "BarbarianKing", "BossBandit", "Goblinstein",
    "GoldenKnight", "LittlePrince", "MightyMiner", "Monk", "SkeletonKing",
)
SPECIAL_2_NAMES: tuple[str, ...] = ("Mirror", "MergeMaiden")
BASE_124_NAMES: tuple[str, ...] = STANDARD_113_NAMES + CHAMPION_9_NAMES + SPECIAL_2_NAMES

MIRROR_V2_ID: int = 123
MERGE_MAIDEN_V2_ID: int = 124
CHAMPION_V2_IDS: frozenset[int] = frozenset(range(114, 123))

TOWER_TROOP_4_NAMES: tuple[str, ...] = (
    "King_PrincessTowers",
    "King_CannonTowers",
    "King_KnifeTowers",
    "King_ChefTowers",
)

# Exact tile mirror permutation indices (ODD: 17-tx, EVEN: 18-tx with col=0 invalid)
ODD_MIRROR_X_IDX: np.ndarray = np.arange(GRID_W - 1, -1, -1, dtype=np.int32)
EVEN_MIRROR_X_IDX: np.ndarray = np.array([0] + list(range(GRID_W - 1, 0, -1)), dtype=np.int32)
_TY = np.arange(GRID_H, dtype=np.int32)[:, None]
_TX = np.arange(GRID_W, dtype=np.int32)[None, :]
ODD_MIRROR_FLAT_IDX: np.ndarray = (_TY * GRID_W + ODD_MIRROR_X_IDX[None, :]).reshape(-1)
EVEN_MIRROR_FLAT_IDX: np.ndarray = (_TY * GRID_W + EVEN_MIRROR_X_IDX[None, :]).reshape(-1)
EVEN_VALID_COL_MASK: np.ndarray = (_TX > 0).repeat(GRID_H, axis=0).reshape(-1)


# ---------------------------------------------------------------------------
# Pure-Python CRTB v1 Binary Parser (100% aligned with sim/include/crsim/data_tables.hpp)
# ---------------------------------------------------------------------------
def _symlog10(x: float) -> float:
    return math.copysign(math.log1p(abs(x)) * 0.1, x) if x != 0.0 else 0.0


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _deterministic_mech_proj_matrix() -> np.ndarray:
    """Fixed deterministic orthogonal-like projection [128, 16] for ActionClassType fingerprint."""
    rng = np.random.default_rng(20261210)
    raw = rng.standard_normal((D_MECH_MULTIHOT, 16)).astype(np.float64)
    q, _ = np.linalg.qr(raw)
    return q.astype(np.float32)


_MECH_PROJ_128_TO_16: np.ndarray = _deterministic_mech_proj_matrix()


class _CRTBData:
    """Parsed in-memory view of `tables_17.456.261210.bin`."""

    def __init__(self, bin_path: Path) -> None:
        raw = bin_path.read_bytes()
        self.bin_sha256 = hashlib.sha256(raw).hexdigest()
        hdr = struct.unpack_from("<4s9I6I", raw, 0)
        if hdr[0] != b"CRTB" or hdr[1] != 1:
            raise ValueError(f"Invalid CRTB header in {bin_path}: magic={hdr[0]!r}, ver={hdr[1]}")
        nsec = hdr[2]
        self.character_count = int(hdr[6])
        self.building_count = int(hdr[7])

        secs: dict[int, tuple[int, int, int]] = {}
        for i in range(nsec):
            sid, esz, ecnt, off = struct.unpack_from("<4I", raw, 64 + i * 16)
            secs[int(sid)] = (int(esz), int(ecnt), int(off))

        sblob_off, sblob_cnt = secs[1][2], secs[1][1]
        self._sblob = raw[sblob_off : sblob_off + sblob_cnt]
        soff_cnt, soff_off = secs[2][1], secs[2][2]
        self._soffs = struct.unpack_from(f"<{soff_cnt}I", raw, soff_off)
        self.int_pool = struct.unpack_from(f"<{secs[3][1]}i", raw, secs[3][2])
        self.id_pool = struct.unpack_from(f"<{secs[4][1]}i", raw, secs[4][2])

        # Parse rarities (SEC 9, 28B = <7i)
        self.rarities: list[dict[str, Any]] = []
        r_esz, r_cnt, r_off = secs[9]
        for i in range(r_cnt):
            v = struct.unpack_from("<7i", raw, r_off + i * r_esz)
            mults = self.int_pool[v[5] : v[5] + v[6]] if v[6] > 0 else ()
            self.rarities.append({
                "name": self.gstr(v[0]),
                "relative_level": v[2],
                "tourn_idx": v[4],
                "mults": mults,
            })

        # Parse damage_types (SEC 15, 40B = <7iI6B2x)
        self.damage_types: list[dict[str, Any]] = []
        if 15 in secs:
            dt_esz, dt_cnt, dt_off = secs[15]
            for i in range(dt_cnt):
                v = struct.unpack_from("<7iI6B2x", raw, dt_off + i * dt_esz)
                self.damage_types.append({
                    "name": self.gstr(v[0]),
                    "row_index": v[1],
                    "base_damage": v[2],
                    "tower_damage": v[3],
                    "building_damage": v[4],
                    "enable_level_scaling": v[9],
                })

        # Parse filters (SEC 17, 88B = <2Q10i32B)
        self.filters: list[dict[str, Any]] = []
        if 17 in secs:
            fl_esz, fl_cnt, fl_off = secs[17]
            for i in range(fl_cnt):
                v = struct.unpack_from("<2Q10i32B", raw, fl_off + i * fl_esz)
                bv = v[12:44]
                self.filters.append({
                    "name": self.gstr(v[2]),
                    "match_team_own": bv[0],
                    "match_team_enemy": bv[1],
                    "match_type_characters": bv[2],
                    "match_type_buildings": bv[3],
                    "match_towers": bv[7],
                    "filter_buildings": bv[11],
                    "filter_towers": bv[12],
                    "filter_flying": bv[14],
                })

        # Parse buffs (SEC 19, 200B = <2Q40i24B)
        self.buffs: list[dict[str, Any]] = []
        b_esz, b_cnt, b_off = secs[19]
        for i in range(b_cnt):
            v = struct.unpack_from("<2Q40i24B", raw, b_off + i * b_esz)
            iv = v[2:42]
            bv = v[42:66]
            self.buffs.append({
                "name": self.gstr(iv[0]),
                "rarity_id": iv[2],
                "speed_mult": iv[3],
                "hit_speed_mult": iv[4],
                "dmg_mult": iv[5],
                "hit_frequency": iv[7],
                "dps": iv[8],
                "damage_type_id": iv[9],
                "ct_dmg_per_hit": iv[11],
                "ct_dmg_pct": iv[12],
                "heal_ps": iv[24],
                "dmg_red": iv[27],
                "on_start_act": iv[31],
                "on_rem_act": iv[32],
                "no_effect_to_crown_towers": bv[5],
                "ignore_buildings": bv[6],
                "invisible": bv[11],
                "clone_buff": bv[16],
            })

        # Parse projectiles (SEC 20, 212B = <47i24B)
        self.projectiles: list[dict[str, Any]] = []
        p_esz, p_cnt, p_off = secs[20]
        for i in range(p_cnt):
            v = struct.unpack_from("<47i24B", raw, p_off + i * p_esz)
            iv = v[:47]
            bv = v[47:]
            self.projectiles.append({
                "row_index": i,
                "name": self.gstr(iv[0]),
                "rarity_id": iv[2],
                "speed": iv[3],
                "damage": iv[7],
                "ct_dmg_pct": iv[8],
                "radius": iv[10],
                "proj_radius": iv[12],
                "proj_radius_y": iv[13],
                "proj_range": iv[14],
                "min_distance": iv[16],
                "pushback": iv[17],
                "spawn_unit_id": iv[18],
                "spawn_count": iv[19],
                "spawn_proj_id": iv[22],
                "on_start_act": iv[24],
                "target_buff_id": iv[26],
                "buff_time_ms": iv[27],
                "chained_hit_count": iv[33],
                "on_hit_act": iv[36],
                "on_reach_act": iv[37],
                "spawn_aoe_id": iv[38],
                "drag_back_speed": iv[39],
                "homing": bv[0],
                "aoe_to_air": bv[1],
                "aoe_to_ground": bv[2],
            })

        # Parse area effects (SEC 21, 164B = <34i28B)
        self.area_effects: list[dict[str, Any]] = []
        ae_esz, ae_cnt, ae_off = secs[21]
        for i in range(ae_cnt):
            v = struct.unpack_from("<34i28B", raw, ae_off + i * ae_esz)
            iv = v[:34]
            bv = v[34:]
            self.area_effects.append({
                "row_index": i,
                "name": self.gstr(iv[0]),
                "rarity_id": iv[2],
                "life_ms": iv[3],
                "radius": iv[4],
                "max_radius": iv[5],
                "hit_speed_ms": iv[6],
                "hit_speed_offset_ms": iv[7],
                "damage": iv[8],
                "ct_dmg_pct": iv[9],
                "pushback": iv[10],
                "max_targets": iv[11],
                "on_start_act": iv[12],
                "on_end_act": iv[13],
                "buff_id": iv[14],
                "buff_time_ms": iv[15],
                "spawn_aoe_id": iv[16],
                "proj_id": iv[17],
                "on_hit_act": iv[19],
                "on_hit_self_act": iv[20],
                "spawn_unit_id": iv[21],
                "spawn_max_count": iv[25],
                "damage_type_id": iv[31],
                "filter_id": iv[32],
                "typed_damage_id": iv[33],
                "hits_air": bv[0],
                "hits_ground": bv[1],
                "only_enemies": bv[2],
                "ignore_buildings": bv[3],
                "only_own": bv[9],
                "cloning": bv[14],
                "deflects_proj": bv[19],
                "filter_hits": bv[25],
            })

        # Parse abilities (SEC 22, 112B = <2Q21i12B)
        self.abilities: list[dict[str, Any]] = []
        ab_esz, ab_cnt, ab_off = secs[22]
        for i in range(ab_cnt):
            v = struct.unpack_from("<2Q21i12B", raw, ab_off + i * ab_esz)
            iv = v[2:23]
            bv = v[23:]
            self.abilities.append({
                "row_index": i,
                "name": self.gstr(iv[0]),
                "cast_time_ms": iv[2],
                "trigger_delay_ms": iv[3],
                "on_act_id": iv[4],
                "buff_id": iv[5],
                "buff_time_ms": iv[6],
                "mana_cost": iv[7],
                "cooldown_ms": iv[9],
                "max_charges": iv[10],
                "dash_range": iv[11],
                "spawn_unit_id": iv[13],
                "aoe_id": iv[14],
                "duration_ms": iv[15],
                "resurrect_base": iv[16],
                "spawn_limit": iv[17],
                "champion": bv[1],
                "switch_lanes": bv[4],
                "resurrect_enemies": bv[5],
                "resurrect_own": bv[6],
            })

        # Parse units (SEC 24, 616B = <2Q138i48B)
        self.units: list[dict[str, Any]] = []
        u_esz, u_cnt, u_off = secs[24]
        for i in range(u_cnt):
            v = struct.unpack_from("<2Q138i48B", raw, u_off + i * u_esz)
            iv = v[2:140]
            bv = v[140:]
            self.units.append({
                "row_index": i,
                "name": self.gstr(iv[0]),
                "rarity_id": iv[4],
                "speed": iv[5],
                "range": iv[7],
                "sight_range": iv[8],
                "collision_radius": iv[9],
                "mass": iv[10],
                "hit_speed_ms": iv[12],
                "load_time_ms": iv[13],
                "deploy_time_ms": iv[14],
                "hitpoints": iv[15],
                "shield_hitpoints": iv[16],
                "damage": iv[17],
                "damage_special": iv[18],
                "ct_dmg_pct": iv[19],
                "projectile_id": iv[20],
                "area_damage_radius": iv[26],
                "flying_height": iv[30],
                "morph_unit_id": iv[32],
                "tile_size_override": iv[36],
                "attack_push_back": iv[39],
                "action_ids": (iv[40], iv[41], iv[42], iv[43], iv[63], iv[64], iv[65], iv[66], iv[67], iv[68], iv[69], iv[126], iv[127]),
                "death_damage": iv[44],
                "death_damage_radius": iv[45],
                "death_spawn_unit_id": iv[47],
                "death_spawn_count": iv[48],
                "death_aoe_id": iv[53],
                "ability_id": iv[56],
                "life_time_ms": iv[57],
                "spawn_unit_id": iv[73],
                "spawn_number": iv[76],
                "mana_collect_amount": iv[81],
                "mana_on_death_opp": iv[83],
                "charge_range": iv[91],
                "jump_height": iv[93],
                "kamikaze_time_ms": iv[95],
                "multiple_targets": iv[96],
                "buff_on_damage_id": iv[97],
                "dash_max_range": iv[108],
                "dash_damage": iv[109],
                "aoe_on_hit_id": iv[123],
                "hide_time_ms": iv[124],
                "attacks_ground": bv[1],
                "attacks_air": bv[2],
                "air": bv[3],
                "building": bv[4],
                "king": bv[6],
                "summoner_tower": bv[7],
                "champion": bv[18],
                "target_only_buildings": bv[19],
                "jump_enabled": bv[27],
                "kamikaze": bv[28],
                "target_only_troops": bv[33],
                "hides_when_not_attacking": bv[40],
            })

        # Parse card_listed_units (SEC 25, 16B = <4i)
        self.listed_units = [
            struct.unpack_from("<4i", raw, secs[25][2] + i * secs[25][0])
            for i in range(secs[25][1])
        ]

        # Parse variant options (SEC 26, 20B = <5i)
        self.variant_options = [
            struct.unpack_from("<5i", raw, secs[26][2] + i * secs[26][0])
            for i in range(secs[26][1])
        ]

        # Parse cards (SEC 27, 176B = <40i16B)
        self.cards: list[dict[str, Any]] = []
        self.card_by_name: dict[str, int] = {}
        c_esz, c_cnt, c_off = secs[27]
        for i in range(c_cnt):
            v = struct.unpack_from("<40i16B", raw, c_off + i * c_esz)
            iv = v[:40]
            bv = v[40:]
            nm = self.gstr(iv[0])
            c = {
                "row_index": i,
                "name": nm,
                "table_kind": iv[1],
                "rarity_id": iv[4],
                "form": iv[5],
                "mana_cost": iv[6],
                "dark_elixir_cost": iv[8],
                "vo_off": iv[9],
                "vo_cnt": iv[10],
                "evo_off": iv[11],
                "evo_cnt": iv[12],
                "base_card_id": iv[13],
                "link_champ_uid": iv[14],
                "champ_uid": iv[15],
                "unit_id": iv[18],
                "count": iv[19],
                "secondary_unit_id": iv[20],
                "secondary_count": iv[21],
                "deploy_delay_ms": iv[24],
                "proj_id": iv[29],
                "aoe_id": iv[30],
                "search_unit_id": iv[31],
                "radius": iv[32],
                "multiple_projectiles": iv[33],
                "projectile_waves": iv[34],
                "listed_off": iv[37],
                "listed_cnt": iv[38],
                "on_exec_act": iv[39],
                "is_spell": bv[0],
                "names_character": bv[1],
                "is_mirror": bv[4],
                "is_variant": bv[6],
                "can_deploy_enemy": bv[8],
                "can_place_bldg": bv[9],
                "can_place_water": bv[10],
                "spell_as_deploy": bv[13],
            }
            self.cards.append(c)
            if nm:
                self.card_by_name[nm] = i

        # Parse support cards (SEC 35, 20B = <5i)
        self.support_cards: list[dict[str, Any]] = []
        sc_esz, sc_cnt, sc_off = secs[35]
        for i in range(sc_cnt):
            v = struct.unpack_from("<5i", raw, sc_off + i * sc_esz)
            self.support_cards.append({
                "row_index": i,
                "name": self.gstr(v[0]),
                "spawn_group_id": v[3],
                "summoner_action_id": v[4],
            })

        # Parse action_fields (SEC 36, 32B = <QIiiiB7x)
        self.action_fields: list[tuple[str, int, int, int]] = []  # (key_name, ftype, val_a, val_b)
        if 36 in secs:
            af_esz, af_cnt, af_off = secs[36]
            for i in range(af_cnt):
                v = struct.unpack_from("<QIiiiB7x", raw, af_off + i * af_esz)
                self.action_fields.append((self.gstr(v[2]), int(v[5]), int(v[3]), int(v[4])))

        # Parse actions (SEC 37, 96B = <2Q17i5B7x) for 122-class ActionClassType traversal & spell damage resolution
        self.actions: list[tuple[int, int, int, int, int, int]] = []  # (class_type, next_act, sub_off, sub_cnt, fld_off, fld_cnt)
        act_esz, act_cnt, act_off = secs[37]
        for i in range(act_cnt):
            v = struct.unpack_from("<2Q17i5B7x", raw, act_off + i * act_esz)
            iv = v[2:19]
            self.actions.append((iv[3], iv[7], iv[11], iv[12], iv[15], iv[16]))

    def gstr(self, sid: int) -> str:
        if sid < 0 or sid + 1 >= len(self._soffs):
            return ""
        return self._sblob[self._soffs[sid] : self._soffs[sid + 1]].decode("utf-8", errors="replace")

    def level11_mult_pct(self, rarity_id: int) -> int:
        """Exact integer tournament-standard L11 power multiplier in percent (matches C++ LevelScaling::scale).

        Verified against sim/src/combat_target.cpp:910-946:
        PackedLevel::from_level(11, rarity) yields steps = rarity.tournament_level_index,
        and LevelScaling::scale indexes rarity_multiplier(rarity_id, steps - 1) (100 when steps == 0).
        Common=256, Rare=212, Epic=160, Legendary=121, Champion=100.
        """
        if 0 <= rarity_id < len(self.rarities):
            r = self.rarities[rarity_id]
            idx = int(r["tourn_idx"])
            mults = r["mults"]
            if idx <= 0:
                return 100
            if 0 <= idx - 1 < len(mults):
                return int(mults[idx - 1])
        return 100

    def level11_mult(self, rarity_id: int) -> float:
        """Tournament-standard L11 power multiplier (divided by 100.0)."""
        return float(self.level11_mult_pct(rarity_id)) / 100.0

    def scale_l11_int(self, base_val: int, rarity_id: int) -> int:
        """Exact integer L11 scaling matching C++ `base * mult // 100`."""
        if base_val <= 0:
            return 0
        return (int(base_val) * self.level11_mult_pct(rarity_id)) // 100

    def apply_ct_pct_int(self, scaled_dmg: int, ct_dmg_pct: int) -> int:
        """Exact integer crown tower reduction matching C++ Projectile/AreaEffect damage."""
        if scaled_dmg <= 0:
            return 0
        if ct_dmg_pct == 0:
            return scaled_dmg
        if ct_dmg_pct < 0:
            return max(0, scaled_dmg - (scaled_dmg * (-int(ct_dmg_pct))) // 100)
        return (scaled_dmg * int(ct_dmg_pct)) // 100

    def resolve_damage_type_l11(self, dt_id: int, rarity_id: int) -> tuple[float, float]:
        """Resolve `(unit_dmg_l11, crown_tower_dmg_l11)` for a `DamageTypeRow`."""
        if not (0 <= dt_id < len(self.damage_types)):
            return 0.0, 0.0
        dt = self.damage_types[dt_id]
        raw_u = max(0, int(dt["base_damage"]))
        raw_tw = int(dt["tower_damage"]) if int(dt["tower_damage"]) >= 0 else raw_u
        if dt["enable_level_scaling"]:
            u_d = self.scale_l11_int(raw_u, rarity_id)
            tw_d = self.scale_l11_int(raw_tw, rarity_id)
        else:
            u_d = raw_u
            tw_d = raw_tw
        return float(u_d), float(tw_d)

    def resolve_buff_l11_damage(self, buff_id: int, duration_ms: int) -> tuple[float, float]:
        """Resolve total `(unit_dmg_l11, ct_dmg_l11)` dealt by a damaging buff over `duration_ms`."""
        if not (0 <= buff_id < len(self.buffs)):
            return 0.0, 0.0
        bf = self.buffs[buff_id]
        hf = int(bf["hit_frequency"])
        n_hits = max(1, int(duration_ms) // hf) if (hf > 0 and duration_ms > 0) else 1
        dt_id = int(bf["damage_type_id"])
        if 0 <= dt_id < len(self.damage_types):
            u_per, tw_per = self.resolve_damage_type_l11(dt_id, int(bf["rarity_id"]))
            if bf["no_effect_to_crown_towers"]:
                tw_per = 0.0
            return u_per * float(n_hits), tw_per * float(n_hits)
        if int(bf["dps"]) > 0:
            u_per = float(self.scale_l11_int(int(bf["dps"]), int(bf["rarity_id"])))
            tw_per = 0.0 if bf["no_effect_to_crown_towers"] else float(
                self.apply_ct_pct_int(int(u_per), int(bf["ct_dmg_pct"]))
            )
            dur_s = max(1.0, float(duration_ms) / 1000.0) if duration_ms > 0 else 1.0
            return u_per * dur_s, tw_per * dur_s
        return 0.0, 0.0

    def resolve_aoe_hits_air_ground(self, ae: dict[str, Any]) -> tuple[float, float]:
        """Determine `(hits_air, hits_ground)` for an AreaEffectRow, honoring Client-17 FilterRow."""
        ha = float(ae["hits_air"])
        hg = float(ae["hits_ground"])
        if ae.get("filter_hits", 0) and 0 <= int(ae.get("filter_id", -1)) < len(self.filters):
            flt = self.filters[int(ae["filter_id"])]
            can_hit_units = bool(flt["match_type_characters"] or flt["match_team_enemy"])
            if can_hit_units:
                if flt["filter_flying"] == 0:
                    ha = 1.0
                hg = 1.0
        return ha, hg

    def resolve_aoe_l11_damage(
        self,
        ae_id: int,
        _visited_aoe: set[int] | None = None,
        _depth: int = 0,
    ) -> tuple[float, float, float]:
        """Resolve total `(unit_dmg_l11, crown_tower_dmg_l11, hits_air)` for any AreaEffectRow.

        Handles all Client-17 spell damage schemas purely from CRTB tables:
          - Direct `AreaEffectRow.damage`
          - `AreaEffectRow.typed_damage_id` / `damage_type_id` (`Zap`, `Zap_EV1`, `Freeze`, `RageDamage`)
          - `AreaEffectRow.projectile_id` (`Lightning`, `RoyalDelivery`)
          - `AreaEffectRow.buff_id` -> `BuffRow.damage_type_id` (`Poison`, `Earthquake`, `Tornado`)
          - `AreaEffectRow.spawn_aoe_id` (`Rage` -> `RageDamage`)
          - `on_start_act` / `on_hit_act` action graph (`Zap_EV1` pulse 2, `GoblinCurse`, `Vines`, `DarkMagic`/Void)
        """
        if not (0 <= ae_id < len(self.area_effects)) or _depth > 5:
            return 0.0, 0.0, 0.0
        visited = set() if _visited_aoe is None else _visited_aoe
        if ae_id in visited:
            return 0.0, 0.0, 0.0
        visited.add(ae_id)

        ae = self.area_effects[ae_id]
        ha, _ = self.resolve_aoe_hits_air_ground(ae)
        u_dmg = 0.0
        ct_dmg = 0.0

        # 1. Direct AreaEffectRow.damage
        if int(ae["damage"]) > 0:
            hs = int(ae["hit_speed_ms"])
            ticks_hit = max(1, int(ae["life_ms"]) // hs) if (hs > 0 and int(ae["life_ms"]) > 0) else 1
            d1 = self.scale_l11_int(int(ae["damage"]), int(ae["rarity_id"]))
            ct1 = self.apply_ct_pct_int(d1, int(ae["ct_dmg_pct"]))
            u_dmg += float(d1 * ticks_hit)
            ct_dmg += float(ct1 * ticks_hit)

        # 2. Typed DamageTypeRow (Zap, Zap_EV1, Freeze, RageDamage)
        dt_id = int(ae["typed_damage_id"]) if int(ae["typed_damage_id"]) >= 0 else int(ae["damage_type_id"])
        if dt_id >= 0:
            du, dct = self.resolve_damage_type_l11(dt_id, int(ae["rarity_id"]))
            u_dmg += du
            ct_dmg += dct

        # 3. Sub-projectile spawned by AOE (Lightning, RoyalDelivery)
        pid = int(ae["proj_id"])
        if 0 <= pid < len(self.projectiles):
            pr = self.projectiles[pid]
            if int(pr["damage"]) > 0:
                d1 = self.scale_l11_int(int(pr["damage"]), int(pr["rarity_id"]))
                ct1 = self.apply_ct_pct_int(d1, int(pr["ct_dmg_pct"]))
                u_dmg += float(d1)
                ct_dmg += float(ct1)
                if pr["aoe_to_air"]:
                    ha = 1.0

        # 4. Damaging buff attached to AOE (Poison, Earthquake, Tornado)
        bid = int(ae["buff_id"])
        if 0 <= bid < len(self.buffs):
            dur_ms = int(ae["life_ms"]) if int(ae["life_ms"]) > 0 else int(ae["buff_time_ms"])
            du, dct = self.resolve_buff_l11_damage(bid, dur_ms)
            u_dmg += du
            ct_dmg += dct

        # 5. Child spawn_aoe_id (e.g. Rage -> RageDamage)
        sp_ae = int(ae["spawn_aoe_id"])
        if 0 <= sp_ae < len(self.area_effects) and sp_ae not in visited:
            du, dct, ha2 = self.resolve_aoe_l11_damage(sp_ae, visited, _depth + 1)
            u_dmg += du
            ct_dmg += dct
            ha = max(ha, ha2)

        # 6. Action graph traversal (on_start_act & on_hit_act: Zap_EV1, GoblinCurse, Vines, DarkMagic)
        act_visited: set[int] = set()

        def _walk_action(aid: int, parent_life_ms: int, depth_a: int) -> tuple[float, float, float]:
            if not (0 <= aid < len(self.actions)) or aid in act_visited or depth_a > 6:
                return 0.0, 0.0, 0.0
            act_visited.add(aid)
            ctype, nxt, sub_off, sub_cnt, fld_off, fld_cnt = self.actions[aid]
            flds = self.action_fields[fld_off : fld_off + fld_cnt]
            fld_map: dict[str, tuple[int, int, int]] = {k: (ft, va, vb) for k, ft, va, vb in flds}

            au, act, aha = 0.0, 0.0, 0.0

            # ACT_LASER_BALL (56): DarkMagic / Void
            if ctype == 56:
                first_delay = fld_map["FirstHitDelay"][1] if "FirstHitDelay" in fld_map else 0
                hf = fld_map["HitFrequency"][1] if "HitFrequency" in fld_map else 1000
                n_hits = max(1, (parent_life_ms - first_delay) // max(1, hf)) if parent_life_ms > first_delay else 1
                if "HitFilter" in fld_map:
                    hf_id = fld_map["HitFilter"][1]
                    if 0 <= hf_id < len(self.filters) and self.filters[hf_id]["filter_flying"] == 0:
                        aha = 1.0
                if "OnDetectedUnitActionList" in fld_map:
                    _, lst_off, lst_cnt = fld_map["OnDetectedUnitActionList"]
                    # First action in OnDetectedUnitActionList is single-target (exact for tower / isolated troop)
                    if lst_cnt > 0:
                        sub_aid = self.id_pool[lst_off]
                        bu, bct, bha = _walk_action(sub_aid, 0, depth_a + 1)
                        au += bu * float(n_hits)
                        act += bct * float(n_hits)
                        aha = max(aha, bha)
                return au, act, aha

            # ACT_SPAWN (102): spawns AOE (AFT_AOE_REF=18), Buff (AFT_BUFF_REF=12), or Projectile (AFT_PROJ_REF=17)
            if ctype == 102 and "SpawnData" in fld_map:
                ft, va, _ = fld_map["SpawnData"]
                sp_time = fld_map["SpawnTime"][1] if "SpawnTime" in fld_map else parent_life_ms
                if ft == 18 and 0 <= va < len(self.area_effects) and va not in visited:
                    du, dct, ha2 = self.resolve_aoe_l11_damage(va, visited, _depth + 1)
                    au += du
                    act += dct
                    aha = max(aha, ha2)
                elif ft == 12 and 0 <= va < len(self.buffs):
                    dur = max(sp_time, parent_life_ms) if (sp_time > 0 or parent_life_ms > 0) else 0
                    du, dct = self.resolve_buff_l11_damage(va, dur)
                    au += du
                    act += dct
                elif ft == 17 and 0 <= va < len(self.projectiles):
                    pr = self.projectiles[va]
                    d1 = self.scale_l11_int(int(pr["damage"]), int(pr["rarity_id"]))
                    ct1 = self.apply_ct_pct_int(d1, int(pr["ct_dmg_pct"]))
                    au += float(d1)
                    act += float(ct1)
                    if pr["aoe_to_air"]:
                        aha = 1.0

            # ACT_TAKE_DAMAGE (109) or direct DamageType field (AFT_DAMAGE_TYPE=10)
            for _, ft, va, _ in flds:
                if ft == 10 and 0 <= va < len(self.damage_types):
                    du, dct = self.resolve_damage_type_l11(va, int(ae["rarity_id"]))
                    au += du
                    act += dct

            # ACT_SELECT (90): mutually exclusive conditional branches -> take first valid branch (not sum!)
            if ctype == 90:
                for k in range(sub_cnt):
                    sa = self.id_pool[sub_off + k]
                    su, sct, sha = _walk_action(sa, parent_life_ms, depth_a + 1)
                    if su > 0.0 or sct > 0.0:
                        au += su
                        act += sct
                        aha = max(aha, sha)
                        break
            else:
                for k in range(sub_cnt):
                    sa = self.id_pool[sub_off + k]
                    su, sct, sha = _walk_action(sa, parent_life_ms, depth_a + 1)
                    au += su
                    act += sct
                    aha = max(aha, sha)

            if 0 <= nxt < len(self.actions):
                nu, nct, nha = _walk_action(nxt, parent_life_ms, depth_a + 1)
                au += nu
                act += nct
                aha = max(aha, nha)
            return au, act, aha

        for seed_aid in (int(ae["on_start_act"]), int(ae["on_hit_act"])):
            if seed_aid >= 0:
                au, act, aha = _walk_action(seed_aid, int(ae["life_ms"]), 0)
                u_dmg += au
                ct_dmg += act
                ha = max(ha, aha)

        return u_dmg, ct_dmg, ha

    def collect_action_classes(self, seed_action_ids: list[int]) -> np.ndarray:
        """BFS over ActionRow graph (next_action + sub_actions) returning [128] float32 multi-hot."""
        vec = np.zeros((D_MECH_MULTIHOT,), dtype=np.float32)
        visited: set[int] = set()
        stack = [aid for aid in seed_action_ids if 0 <= aid < len(self.actions)]
        while stack:
            aid = stack.pop()
            if aid in visited:
                continue
            visited.add(aid)
            ctype, nxt, sub_off, sub_cnt, _, _ = self.actions[aid]
            if 0 < ctype < D_MECH_MULTIHOT:
                vec[ctype] = 1.0
            if 0 <= nxt < len(self.actions) and nxt not in visited:
                stack.append(nxt)
            for k in range(sub_cnt):
                sa = self.id_pool[sub_off + k]
                if 0 <= sa < len(self.actions) and sa not in visited:
                    stack.append(sa)
        return vec


def _compute_unit_footprint(u: dict[str, Any]) -> int:
    tso = int(u["tile_size_override"])
    if tso > 0:
        return tso
    return (int(u["collision_radius"]) + 499) // 500 + 1


def _ct_factor(ct_dmg_pct: int) -> float:
    if ct_dmg_pct == 0:
        return 1.0
    if ct_dmg_pct < 0:
        return max(0.0, (100.0 + float(ct_dmg_pct)) / 100.0)
    return float(ct_dmg_pct) / 100.0


def _build_unit_static_row(crtb: _CRTBData, u: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Build 64-dim static feature row + 128-dim ActionClassType multi-hot for one UnitRow."""
    m = crtb.level11_mult(u["rarity_id"])
    hp = float(u["hitpoints"]) * m
    sh = float(u["shield_hitpoints"]) * m
    dmg = float(u["damage"]) * m
    ct_dmg = dmg * _ct_factor(u["ct_dmg_pct"])
    aoe_rad = float(u["area_damage_radius"])
    atk_air = float(u["attacks_air"])
    proj_speed = 0.0
    seeds = [a for a in u["action_ids"] if a >= 0]
    if 0 <= u["projectile_id"] < len(crtb.projectiles):
        pr = crtb.projectiles[u["projectile_id"]]
        pm = crtb.level11_mult(pr["rarity_id"])
        if dmg <= 0.0 and pr["damage"] > 0:
            dmg = float(pr["damage"]) * pm
            ct_dmg = dmg * _ct_factor(pr["ct_dmg_pct"])
        aoe_rad = max(aoe_rad, float(pr["radius"]))
        if pr["aoe_to_air"]:
            atk_air = 1.0
        proj_speed = float(pr["speed"])
        seeds.extend([pr["on_start_act"], pr["on_hit_act"], pr["on_reach_act"]])
    if 0 <= u["ability_id"] < len(crtb.abilities):
        seeds.append(crtb.abilities[u["ability_id"]]["on_act_id"])

    hit_s = max(float(u["hit_speed_ms"]) / 1000.0, 0.0)
    dps = (dmg / hit_s) if hit_s > 0.0 else 0.0
    fp = _compute_unit_footprint(u)
    mech = crtb.collect_action_classes(seeds)

    row = np.zeros((D_STATIC_ENT,), dtype=np.float32)
    row[0] = 1.0  # is_unit_row
    row[1] = 1.0 if u["building"] else 0.0
    row[2] = 1.0 if u["air"] or u["flying_height"] > 0 else 0.0
    row[3] = 1.0 if u["king"] or u["summoner_tower"] else 0.0
    row[4] = 1.0 if u["champion"] else 0.0
    row[5] = _symlog10(hp)
    row[6] = _symlog10(sh)
    row[7] = _symlog10(hp + sh)
    row[8] = _symlog10(dmg)
    row[9] = _symlog10(dps)
    row[10] = _symlog10(ct_dmg)
    row[11] = _clamp(hit_s / 5.0, 0.0, 2.0)
    row[12] = _clamp(float(u["load_time_ms"]) / 2000.0, 0.0, 2.0)
    row[13] = _clamp(float(u["deploy_time_ms"]) / 5000.0, 0.0, 2.0)
    row[14] = _clamp(float(u["speed"]) / 150.0, 0.0, 2.0)
    row[15] = _clamp(float(u["range"]) / 12000.0, 0.0, 2.0)
    row[16] = _clamp(float(u["sight_range"]) / 12000.0, 0.0, 2.0)
    row[17] = _clamp(float(u["collision_radius"]) / 2000.0, 0.0, 2.0)
    row[18] = _clamp(float(u["mass"]) / 20.0, 0.0, 1.5)
    row[19] = _clamp(float(fp) / 4.0, 0.0, 2.0)
    row[20] = 1.0 if (u["building"] and (fp & 1) == 0) else 0.0
    row[21] = float(u["attacks_ground"])
    row[22] = atk_air
    row[23] = float(u["target_only_buildings"])
    row[24] = float(u["target_only_troops"])
    row[25] = _clamp(aoe_rad / 5000.0, 0.0, 2.0)
    row[26] = 1.0 if aoe_rad > 0.0 else 0.0
    row[27] = 1.0 if u["charge_range"] > 0 else 0.0
    row[28] = 1.0 if u["dash_max_range"] > 0 else 0.0
    row[29] = 1.0 if u["jump_enabled"] or u["jump_height"] > 0 else 0.0
    row[30] = _symlog10(float(u["death_damage"]) * m)
    row[31] = _clamp(float(u["death_spawn_count"]) / 6.0, 0.0, 2.0)
    row[32] = _clamp(float(u["spawn_number"]) / 6.0, 0.0, 2.0)
    row[33] = _clamp(float(u["mana_collect_amount"]) / 2.0, 0.0, 2.0)
    row[34] = _clamp(float(u["mana_on_death_opp"]) / 200.0, 0.0, 2.0)
    row[35] = 1.0 if u["kamikaze"] or u["kamikaze_time_ms"] > 0 else 0.0
    row[36] = 1.0 if u["hides_when_not_attacking"] or u["hide_time_ms"] > 0 else 0.0
    row[37] = _clamp(float(u["attack_push_back"]) / 2000.0, 0.0, 2.0)
    row[38] = _clamp(float(u["multiple_targets"]) / 5.0, 0.0, 2.0)
    row[39] = 1.0 if u["buff_on_damage_id"] >= 0 else 0.0
    row[40] = 1.0 if u["aoe_on_hit_id"] >= 0 or u["death_aoe_id"] >= 0 else 0.0
    row[41] = _clamp(float(u["life_time_ms"]) / 60000.0, 0.0, 2.0)
    row[42] = _clamp(proj_speed / 1200.0, 0.0, 2.0)
    row[43] = 1.0 if u["ability_id"] >= 0 else 0.0
    row[44] = _symlog10(float(u["damage_special"]) * m)
    row[45] = _symlog10(float(u["dash_damage"]) * m)
    row[46] = float(u["rarity_id"]) / 5.0
    row[47] = _clamp(float(np.sum(mech)) / 10.0, 0.0, 2.0)
    row[48:64] = np.tanh(mech @ _MECH_PROJ_128_TO_16)
    return row, mech


def _build_proj_static_row(crtb: _CRTBData, pr: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    m = crtb.level11_mult(pr["rarity_id"])
    dmg = float(pr["damage"]) * m
    ct_dmg = dmg * _ct_factor(pr["ct_dmg_pct"])
    seeds = [pr["on_start_act"], pr["on_hit_act"], pr["on_reach_act"]]
    mech = crtb.collect_action_classes(seeds)
    row = np.zeros((D_STATIC_ENT,), dtype=np.float32)
    row[0] = 0.0
    row[1] = 1.0  # projectile marker in slot 1 alongside row[2]=0, row[3]=1? Use dedicated slots:
    row[0] = 0.0
    row[1] = 0.0
    row[2] = 0.0
    row[3] = 0.0
    row[4] = 1.0  # projectile entity marker (distinguished from unit by row[0]==0)
    row[8] = _symlog10(dmg)
    row[10] = _symlog10(ct_dmg)
    row[14] = _clamp(float(pr["speed"]) / 1200.0, 0.0, 2.0)
    row[15] = _clamp(float(pr["proj_range"]) / 12000.0, 0.0, 2.0)
    row[21] = float(pr["aoe_to_ground"])
    row[22] = float(pr["aoe_to_air"])
    row[25] = _clamp(max(float(pr["radius"]), float(pr["proj_radius"])) / 5000.0, 0.0, 2.0)
    row[26] = 1.0 if pr["radius"] > 0 else 0.0
    row[31] = _clamp(float(pr["spawn_count"]) / 6.0, 0.0, 2.0)
    row[37] = _clamp(float(pr["pushback"]) / 2000.0, 0.0, 2.0)
    row[38] = _clamp(float(pr["chained_hit_count"]) / 5.0, 0.0, 2.0)
    row[39] = 1.0 if pr["target_buff_id"] >= 0 else 0.0
    row[40] = 1.0 if pr["spawn_aoe_id"] >= 0 else 0.0
    row[42] = 1.0 if pr["homing"] else 0.0
    row[43] = 1.0 if pr["drag_back_speed"] > 0 else 0.0
    row[47] = _clamp(float(np.sum(mech)) / 10.0, 0.0, 2.0)
    row[48:64] = np.tanh(mech @ _MECH_PROJ_128_TO_16)
    return row, mech


def _build_aoe_static_row(crtb: _CRTBData, ae: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    dmg, ct_dmg, hits_air = crtb.resolve_aoe_l11_damage(int(ae["row_index"]))
    _, hits_ground = crtb.resolve_aoe_hits_air_ground(ae)
    seeds = [ae["on_start_act"], ae["on_end_act"], ae["on_hit_act"], ae["on_hit_self_act"]]
    mech = crtb.collect_action_classes(seeds)
    row = np.zeros((D_STATIC_ENT,), dtype=np.float32)
    row[3] = 1.0  # area_effect marker when row[0]==0
    row[8] = _symlog10(dmg)
    row[10] = _symlog10(ct_dmg)
    row[11] = _clamp(float(ae["hit_speed_ms"]) / 2000.0, 0.0, 2.0)
    row[21] = hits_ground
    row[22] = hits_air
    row[25] = _clamp(max(float(ae["radius"]), float(ae["max_radius"])) / 5000.0, 0.0, 2.0)
    row[26] = 1.0
    row[31] = _clamp(float(ae["spawn_max_count"]) / 16.0, 0.0, 2.0)
    row[37] = _clamp(float(ae["pushback"]) / 2000.0, 0.0, 2.0)
    row[39] = 1.0 if ae["buff_id"] >= 0 else 0.0
    row[40] = 1.0 if ae["deflects_proj"] else 0.0
    row[41] = _clamp(float(ae["life_ms"]) / 15000.0, 0.0, 2.0)
    row[42] = 1.0 if ae["cloning"] else 0.0
    row[43] = 1.0 if ae["only_own"] else 0.0
    row[47] = _clamp(float(np.sum(mech)) / 10.0, 0.0, 2.0)
    row[48:64] = np.tanh(mech @ _MECH_PROJ_128_TO_16)
    return row, mech


@dataclass(frozen=True)
class SchemaV2:
    """Single-source frozen V2 schema loaded directly from `tables_17.456.261210.bin`."""

    schema_version: str
    table_version: str
    abi_version: int
    bin_sha256: str
    schema_sha256: str

    # Card vocab [0..255] metadata & mappings
    card_names: tuple[str, ...]               # len 256 ("" for PAD/reserved)
    name_to_v2_card: Mapping[str, int]
    v2_card_to_table_card: np.ndarray         # [256] int32 (-1 if PAD/ability/tower/reserved)
    table_card_to_v2_card: np.ndarray         # [376] int32 (0 if unmapped)
    v2_ability_to_table: np.ndarray           # [35]  int32 (ability row index in SEC_ABILITIES)
    v2_tower_to_support: np.ndarray           # [4]   int32 (support_card row index in SEC_SUPPORT_CARDS)
    v2_base_to_evo: np.ndarray                # [125] int32 (0 if no active evo)
    v2_base_to_hero: np.ndarray               # [125] int32 (0 if no active hero)
    v2_card_to_base: np.ndarray               # [256] int32 (base card ID in 1..124, else 0)
    v2_card_form: np.ndarray                  # [256] int32 (FORM_BASIC/EVO/HERO)
    v2_card_cost: np.ndarray                  # [256] int32
    v2_card_is_even_fp: np.ndarray            # [256] bool
    v2_card_is_champion: np.ndarray           # [256] bool
    v2_card_is_spell: np.ndarray              # [256] bool
    v2_card_is_building: np.ndarray           # [256] bool
    v2_card_evo_cycles: np.ndarray            # [256] int32 (1 or 2 for evo cards, else 0)

    # Static prior matrices (MXU 128-aligned)
    X_static_card: np.ndarray                 # [256, 64] float32
    X_static_ent: np.ndarray                  # [1536, 64] float32
    card_mech_multihot: np.ndarray            # [256, 128] float32

    # MergeMaiden (Spirit Empress) variant option table_card_ids -> static feature rows
    merge_maiden_low_static: np.ndarray       # [64] float32 (<6 elixir, 3-elixir ground form)
    merge_maiden_high_static: np.ndarray      # [64] float32 (>=6 elixir, 6-elixir mounted air form)

    # Exact physics lookup arrays for TPU on-chip CardField[4, 32, 18, 8] (each [256] float32)
    card_field_props: Mapping[str, np.ndarray]

    # Counts from binary
    num_units: int
    num_projectiles: int
    num_areas: int


_SCHEMA_CACHE: dict[str, SchemaV2] = {}


def load_schema_v2(bin_path: str | Path = DEFAULT_TABLES_BIN_PATH) -> SchemaV2:
    """Load & cache the single-source `SchemaV2` directly from `tables_17.456.261210.bin`."""
    p = Path(bin_path).resolve()
    key = str(p)
    if key in _SCHEMA_CACHE:
        return _SCHEMA_CACHE[key]
    if not p.is_file():
        raise FileNotFoundError(f"CRTB binary tables not found: {p}")

    crtb = _CRTBData(p)

    # 1. Build deterministic 256-slot V_CARD vocabulary
    card_names: list[str] = [""] * V_CARD
    v2_to_tbl = np.full((V_CARD,), -1, dtype=np.int32)
    tbl_to_v2 = np.zeros((len(crtb.cards),), dtype=np.int32)
    v2_to_base = np.zeros((V_CARD,), dtype=np.int32)
    v2_form = np.zeros((V_CARD,), dtype=np.int32)
    v2_base_to_evo = np.zeros((N_BASE_CARDS + 1,), dtype=np.int32)
    v2_base_to_hero = np.zeros((N_BASE_CARDS + 1,), dtype=np.int32)
    v2_evo_cycles = np.zeros((V_CARD,), dtype=np.int32)

    # 1a. Base 124 playable cards (IDs 1..124)
    evo_refs: list[tuple[str, int, int]] = []   # (name, tbl_cid, base_v2)
    hero_refs: list[tuple[str, int, int]] = []  # (name, tbl_cid, base_v2)
    seen_evo: set[int] = set()
    seen_hero: set[int] = set()

    for idx, cname in enumerate(BASE_124_NAMES):
        vid = CARD_BASE_OFFSET + idx
        if cname not in crtb.card_by_name:
            raise RuntimeError(f"Missing base card {cname!r} in {p}")
        tcid = crtb.card_by_name[cname]
        card_names[vid] = cname
        v2_to_tbl[vid] = tcid
        tbl_to_v2[tcid] = vid
        v2_to_base[vid] = vid
        v2_form[vid] = FORM_BASIC

        c = crtb.cards[tcid]
        for k in range(c["evo_cnt"]):
            eid = crtb.id_pool[c["evo_off"] + k]
            if 0 <= eid < len(crtb.cards):
                ec = crtb.cards[eid]
                if ec["form"] == 1 and eid not in seen_evo:
                    seen_evo.add(eid)
                    evo_refs.append((ec["name"], eid, vid))
                elif ec["form"] == 2 and eid not in seen_hero:
                    seen_hero.add(eid)
                    hero_refs.append((ec["name"], eid, vid))

    # 1b. Exact 46 active Evo cards (IDs 125..170)
    evo_refs.sort(key=lambda x: x[0])
    if len(evo_refs) != N_EVO_CARDS:
        raise RuntimeError(f"Expected {N_EVO_CARDS} active Evos, found {len(evo_refs)}")
    for idx, (ename, eid, bvid) in enumerate(evo_refs):
        vid = CARD_EVO_OFFSET + idx
        card_names[vid] = ename
        v2_to_tbl[vid] = eid
        tbl_to_v2[eid] = vid
        v2_to_base[vid] = bvid
        v2_form[vid] = FORM_EVO
        v2_base_to_evo[bvid] = vid
        v2_evo_cycles[vid] = max(1, int(crtb.cards[eid]["dark_elixir_cost"]))

    # 1c. Exact 18 active Heroes + GiantBuffer_hero (IDs 171..189)
    hero_refs.sort(key=lambda x: x[0])
    if len(hero_refs) != N_ACTIVE_HERO_CARDS:
        raise RuntimeError(f"Expected {N_ACTIVE_HERO_CARDS} active Heroes, found {len(hero_refs)}")
    for idx, (hname, hid, bvid) in enumerate(hero_refs):
        vid = CARD_HERO_OFFSET + idx
        card_names[vid] = hname
        v2_to_tbl[vid] = hid
        tbl_to_v2[hid] = vid
        v2_to_base[vid] = bvid
        v2_form[vid] = FORM_HERO
        v2_base_to_hero[bvid] = vid
    # Slot 189: GiantBuffer_hero (19th hero row in 17.456.261210)
    gb_hero_cid = crtb.card_by_name.get("GiantBuffer_hero", -1)
    if gb_hero_cid >= 0 and tbl_to_v2[gb_hero_cid] == 0:
        vid19 = CARD_HERO_OFFSET + N_ACTIVE_HERO_CARDS
        card_names[vid19] = "GiantBuffer_hero"
        v2_to_tbl[vid19] = gb_hero_cid
        tbl_to_v2[gb_hero_cid] = vid19
        gb_base = 1 + BASE_124_NAMES.index("GiantBuffer")
        v2_to_base[vid19] = gb_base
        v2_form[vid19] = FORM_HERO

    # 1d. Exact 35 active Abilities (IDs 190..224)
    active_abs = [
        ab for ab in crtb.abilities if ab["name"] and "NOTINUSE" not in ab["name"].upper()
    ]
    if len(active_abs) != N_ABILITIES:
        raise RuntimeError(f"Expected {N_ABILITIES} active abilities, found {len(active_abs)}")
    v2_ability_to_table = np.zeros((N_ABILITIES,), dtype=np.int32)
    for idx, ab in enumerate(active_abs):
        vid = CARD_ABILITY_OFFSET + idx
        card_names[vid] = f"ABILITY:{ab['name']}"
        v2_ability_to_table[idx] = int(ab["row_index"])

    # 1e. Exact 4 Support Tower Troops (IDs 225..228)
    sup_by_name = {sc["name"]: sc["row_index"] for sc in crtb.support_cards}
    v2_tower_to_support = np.zeros((N_TOWER_TROOPS,), dtype=np.int32)
    for idx, tname in enumerate(TOWER_TROOP_4_NAMES):
        if tname not in sup_by_name:
            raise RuntimeError(f"Missing support tower troop {tname!r} in {p}")
        vid = CARD_TOWER_OFFSET + idx
        card_names[vid] = tname
        v2_tower_to_support[idx] = int(sup_by_name[tname])

    # 2. Build X_static_ent [1536, 64] (zero-collision 1-to-1 bijection!)
    X_static_ent = np.zeros((V_ENTITY, D_STATIC_ENT), dtype=np.float32)
    unit_mechs: list[np.ndarray] = []
    for u in crtb.units:
        row, mech = _build_unit_static_row(crtb, u)
        X_static_ent[ENT_UNIT_OFFSET + u["row_index"]] = row
        unit_mechs.append(mech)
    proj_mechs: list[np.ndarray] = []
    for pr in crtb.projectiles:
        row, mech = _build_proj_static_row(crtb, pr)
        X_static_ent[ENT_PROJ_OFFSET + pr["row_index"]] = row
        proj_mechs.append(mech)
    aoe_mechs: list[np.ndarray] = []
    for ae in crtb.area_effects:
        row, mech = _build_aoe_static_row(crtb, ae)
        X_static_ent[ENT_AOE_OFFSET + ae["row_index"]] = row
        aoe_mechs.append(mech)

    # 3. Build X_static_card [256, 64], card_mech_multihot [256, 128], and CardField physics props
    X_static_card = np.zeros((V_CARD, D_STATIC_CARD), dtype=np.float32)
    card_mech_multihot = np.zeros((V_CARD, D_MECH_MULTIHOT), dtype=np.float32)
    v2_cost = np.zeros((V_CARD,), dtype=np.int32)
    v2_even_fp = np.zeros((V_CARD,), dtype=np.bool_)
    v2_is_champ = np.zeros((V_CARD,), dtype=np.bool_)
    v2_is_spell = np.zeros((V_CARD,), dtype=np.bool_)
    v2_is_bldg = np.zeros((V_CARD,), dtype=np.bool_)

    prop_names = (
        "is_spell", "is_building", "is_troop", "is_air", "attacks_air",
        "targets_buildings_only", "spell_radius_tiles", "spell_damage_l11",
        "spell_crown_dmg_l11", "spell_flight_speed", "spell_delay_ticks",
        "area_first_ticks", "throw_distance", "roll_distance", "roll_speed", "roll_half_depth",
        "is_rolling_spell", "is_dot_area", "deploy_ticks", "sight_range_tiles",
        "attack_range_tiles", "collision_radius_tiles", "elixir_cost",
        "is_even_fp", "can_deploy_anywhere", "hp_l11", "dps_l11",
    )
    cf_props: dict[str, np.ndarray] = {k: np.zeros((V_CARD,), dtype=np.float32) for k in prop_names}

    def _fill_card_row_from_tbl(tcid: int) -> tuple[np.ndarray, np.ndarray, dict[str, float], bool]:
        c = crtb.cards[tcid]
        cost = float(c["mana_cost"])
        is_spell = bool(c["is_spell"])
        is_bldg = (c["table_kind"] == 1)
        is_troop = (not is_spell) and (not is_bldg)

        # Resolve placement & primary stat unit (matching crsim DeployCard::placement_unit)
        uid = c["unit_id"]
        pu_id = c["search_unit_id"] if (is_spell or c["search_unit_id"] >= 0) else uid
        if 0 <= pu_id < len(crtb.units) and crtb.units[pu_id]["morph_unit_id"] >= 0:
            morph_id = crtb.units[pu_id]["morph_unit_id"]
            if 0 <= morph_id < len(crtb.units) and crtb.units[morph_id]["building"]:
                pu_id = morph_id
        stat_uid = pu_id if (0 <= pu_id < len(crtb.units)) else uid
        u = crtb.units[stat_uid] if (0 <= stat_uid < len(crtb.units)) else None
        pu = crtb.units[pu_id] if (0 <= pu_id < len(crtb.units)) else u
        # Rage deploys RageBottle (table_kind==2, can_deploy_enemy==1, kamikaze death_aoe_id>=0) -> treat as spell
        if (not is_spell) and c["table_kind"] == 2 and bool(c["can_deploy_enemy"]) and (u is not None) and int(u["death_aoe_id"]) >= 0:
            is_spell = True
            is_bldg = False
            is_troop = False
        if pu is not None and pu["building"] and not is_spell:
            is_bldg = True
            is_troop = False

        fp = _compute_unit_footprint(pu) if pu is not None else 1
        even_fp = (not bool(c["spell_as_deploy"])) and (pu is not None) and bool(pu["building"]) and ((fp & 1) == 0)

        prim_cnt = int(c["count"]) if c["names_character"] else 0
        sec_cnt = int(c["secondary_count"]) if c["secondary_unit_id"] >= 0 else 0
        listed_cnt = int(c["listed_cnt"])
        total_cnt = 0 if is_spell else max(1, prim_cnt + sec_cnt + listed_cnt)

        hp_tot = 0.0
        dmg = 0.0
        ct_dmg = 0.0
        dps = 0.0
        hit_s = 0.0
        rng_u = 0.0
        sight_u = 0.0
        col_r = 500.0
        speed_u = 0.0
        deploy_ms = float(c["deploy_delay_ms"])
        is_air = 0.0
        atk_air = 0.0
        tgt_bldg_only = 0.0
        splash_rad = float(c["radius"])
        flight_speed = 0.0
        is_rolling = 0.0
        is_dot = 0.0

        mech = crtb.collect_action_classes([c["on_exec_act"]])

        if u is not None:
            m = crtb.level11_mult(u["rarity_id"])
            hp1 = (float(u["hitpoints"]) + float(u["shield_hitpoints"])) * m
            hp_tot = hp1 * max(1, prim_cnt if prim_cnt > 0 else 1)
            if 0 <= c["secondary_unit_id"] < len(crtb.units):
                su = crtb.units[c["secondary_unit_id"]]
                sm = crtb.level11_mult(su["rarity_id"])
                hp_tot += (float(su["hitpoints"]) + float(su["shield_hitpoints"])) * sm * sec_cnt
                mech = np.maximum(mech, unit_mechs[c["secondary_unit_id"]])
            dmg = float(u["damage"]) * m
            ct_dmg = dmg * _ct_factor(u["ct_dmg_pct"])
            hit_s = float(u["hit_speed_ms"]) / 1000.0
            rng_u = float(u["range"])
            sight_u = float(u["sight_range"])
            col_r = float(u["collision_radius"])
            speed_u = float(u["speed"])
            if deploy_ms <= 0.0:
                deploy_ms = float(u["deploy_time_ms"])
            is_air = 1.0 if (u["air"] or u["flying_height"] > 0) else 0.0
            atk_air = 1.0 if u["attacks_air"] else 0.0
            tgt_bldg_only = 1.0 if u["target_only_buildings"] else 0.0
            splash_rad = max(splash_rad, float(u["area_damage_radius"]))
            mech = np.maximum(mech, unit_mechs[stat_uid])
            if 0 <= u["projectile_id"] < len(crtb.projectiles):
                pr = crtb.projectiles[u["projectile_id"]]
                pm = crtb.level11_mult(pr["rarity_id"])
                if dmg <= 0.0 and pr["damage"] > 0:
                    dmg = float(pr["damage"]) * pm
                    ct_dmg = dmg * _ct_factor(pr["ct_dmg_pct"])
                splash_rad = max(splash_rad, float(pr["radius"]))
                if pr["aoe_to_air"]:
                    atk_air = 1.0
                mech = np.maximum(mech, proj_mechs[u["projectile_id"]])
            if 0 <= u["death_aoe_id"] < len(crtb.area_effects):
                daoe = crtb.area_effects[u["death_aoe_id"]]
                d_u, d_ct, d_ha = crtb.resolve_aoe_l11_damage(int(u["death_aoe_id"]))
                if d_u > 0.0 or is_spell:
                    dmg = max(dmg, d_u)
                    ct_dmg = max(ct_dmg, d_ct)
                splash_rad = max(splash_rad, float(daoe["radius"]), float(daoe["max_radius"]))
                if d_ha > 0.5:
                    atk_air = 1.0
                if daoe["life_ms"] >= 1000 and is_spell:
                    is_dot = 1.0
                mech = np.maximum(mech, aoe_mechs[u["death_aoe_id"]])
            dps = (dmg / hit_s) * float(max(1, total_cnt)) if hit_s > 0.0 else 0.0

        waves = max(1, int(c.get("projectile_waves", 0)))
        if 0 <= c["proj_id"] < len(crtb.projectiles):
            pr = crtb.projectiles[c["proj_id"]]
            p_dmg_1 = crtb.scale_l11_int(int(pr["damage"]), int(pr["rarity_id"]))
            p_ct_1 = crtb.apply_ct_pct_int(p_dmg_1, int(pr["ct_dmg_pct"]))
            if p_dmg_1 <= 0 and 0 <= pr["spawn_proj_id"] < len(crtb.projectiles):
                pr2 = crtb.projectiles[pr["spawn_proj_id"]]
                p_dmg_1 = crtb.scale_l11_int(int(pr2["damage"]), int(pr2["rarity_id"]))
                p_ct_1 = crtb.apply_ct_pct_int(p_dmg_1, int(pr2["ct_dmg_pct"]))
            p_dmg = float(p_dmg_1 * waves)
            p_ct = float(p_ct_1 * waves)
            if p_dmg > 0.0 or is_spell:
                dmg = max(dmg, p_dmg)
                ct_dmg = max(ct_dmg, p_ct)
            splash_rad = max(splash_rad, float(pr["radius"]), float(pr["proj_radius"]))
            flight_speed = max(flight_speed, float(pr["speed"]))
            if pr["aoe_to_air"]:
                atk_air = 1.0
            mech = np.maximum(mech, proj_mechs[c["proj_id"]])
            if mech[73] > 0.5:  # ACT_ROLLING_PROJECTILE
                is_rolling = 1.0

        if 0 <= c["aoe_id"] < len(crtb.area_effects):
            ae = crtb.area_effects[c["aoe_id"]]
            a_dmg, a_ct, a_ha = crtb.resolve_aoe_l11_damage(int(c["aoe_id"]))
            if a_dmg > 0.0 or is_spell:
                dmg = max(dmg, a_dmg)
                ct_dmg = max(ct_dmg, a_ct)
            splash_rad = max(splash_rad, float(ae["radius"]), float(ae["max_radius"]))
            if a_ha > 0.5:
                atk_air = 1.0
            if ae["life_ms"] >= 1000:
                is_dot = 1.0
            mech = np.maximum(mech, aoe_mechs[c["aoe_id"]])

        row = np.zeros((D_STATIC_CARD,), dtype=np.float32)
        row[0] = cost / 10.0
        row[1] = 1.0 if is_troop else 0.0
        row[2] = 1.0 if is_bldg else 0.0
        row[3] = 1.0 if is_spell else 0.0
        row[4] = 1.0 if even_fp else 0.0
        row[5] = _symlog10(hp_tot)
        row[6] = _symlog10(dmg)
        row[7] = _symlog10(dps)
        row[8] = _clamp(hit_s / 5.0, 0.0, 2.0)
        row[9] = _clamp(rng_u / 12000.0, 0.0, 2.0)
        row[10] = _clamp(speed_u / 150.0, 0.0, 2.0)
        row[11] = atk_air
        row[12] = tgt_bldg_only
        row[13] = is_air
        row[14] = 1.0 if splash_rad > 0.0 else 0.0
        row[15] = _clamp(deploy_ms / 5000.0, 0.0, 2.0)
        row[16] = math.log1p(float(total_cnt)) / 3.0
        row[17] = _clamp(splash_rad / 5000.0, 0.0, 2.0)
        row[18] = _symlog10(ct_dmg)
        row[19] = 1.0 if c["can_deploy_enemy"] else 0.0
        row[20] = _clamp(sight_u / 12000.0, 0.0, 2.0)
        row[21] = _clamp(col_r / 2000.0, 0.0, 2.0)
        row[22] = _clamp(flight_speed / 1200.0, 0.0, 2.0)
        row[23] = is_rolling
        row[24] = is_dot
        row[25] = 1.0 if c["form"] == 1 else 0.0
        row[26] = 1.0 if c["form"] == 2 else 0.0
        row[27] = _clamp(float(c["dark_elixir_cost"]) / 2.0, 0.0, 1.5)
        row[28] = 1.0 if (c["champ_uid"] >= 0 or c["link_champ_uid"] >= 0) else 0.0
        row[29] = 1.0 if c["is_mirror"] else 0.0
        row[30] = 1.0 if c["is_variant"] else 0.0
        row[31] = float(c["rarity_id"]) / 5.0
        if u is not None:
            row[32:47] = X_static_ent[ENT_UNIT_OFFSET + stat_uid, 27:42]
        row[47] = _clamp(float(np.sum(mech)) / 10.0, 0.0, 2.0)
        row[48:64] = np.tanh(mech @ _MECH_PROJ_128_TO_16)

        props = {
            "is_spell": 1.0 if is_spell else 0.0,
            "is_building": 1.0 if is_bldg else 0.0,
            "is_troop": 1.0 if is_troop else 0.0,
            "is_air": is_air,
            "attacks_air": atk_air,
            "targets_buildings_only": tgt_bldg_only,
            "spell_radius_tiles": max(0.5, splash_rad / 1000.0) if is_spell else (splash_rad / 1000.0),
            "spell_damage_l11": dmg if is_spell else 0.0,
            "spell_crown_dmg_l11": ct_dmg if is_spell else 0.0,
            "spell_flight_speed": flight_speed,
            "spell_delay_ticks": deploy_ms / 50.0,
            "is_rolling_spell": is_rolling,
            "is_dot_area": is_dot,
            "deploy_ticks": max(0.0, deploy_ms / 50.0),
            "sight_range_tiles": max(1.0, sight_u / 1000.0),
            "attack_range_tiles": rng_u / 1000.0,
            "collision_radius_tiles": col_r / 1000.0,
            "elixir_cost": cost,
            "is_even_fp": 1.0 if even_fp else 0.0,
            "can_deploy_anywhere": 1.0 if c["can_deploy_enemy"] else 0.0,
            "hp_l11": hp_tot,
            "dps_l11": dps,
        }
        return row, mech, props, even_fp

    for vid in range(1, CARD_ABILITY_OFFSET):
        tcid = int(v2_to_tbl[vid])
        if tcid < 0:
            continue
        row, mech, props, even_fp = _fill_card_row_from_tbl(tcid)
        X_static_card[vid] = row
        card_mech_multihot[vid] = mech
        v2_cost[vid] = int(crtb.cards[tcid]["mana_cost"])
        v2_even_fp[vid] = even_fp
        v2_is_champ[vid] = (vid in CHAMPION_V2_IDS) or (crtb.cards[tcid]["champ_uid"] >= 0)
        v2_is_spell[vid] = bool(props["is_spell"] > 0.5)
        v2_is_bldg[vid] = bool(props["is_building"] > 0.5)
        for k, val in props.items():
            cf_props[k][vid] = float(val)
        # Diagnostics only. Read the child projectile for the ground phase
        # of a thrown spell. The actor's static rows stay unchanged.
        card = crtb.cards[tcid]
        if card["aoe_id"] >= 0:
            area = crtb.area_effects[card["aoe_id"]]
            cf_props["area_first_ticks"][vid] = max(0, area["hit_speed_offset_ms"]) / 50
        if card["spell_as_deploy"] and card["proj_id"] >= 0:
            projectile = crtb.projectiles[card["proj_id"]]
            if projectile["spawn_proj_id"] >= 0:
                child = crtb.projectiles[projectile["spawn_proj_id"]]
                cf_props["throw_distance"][vid] = projectile["min_distance"]
                cf_props["roll_distance"][vid] = child["proj_range"]
                cf_props["roll_speed"][vid] = child["speed"]
                cf_props["roll_half_depth"][vid] = child["proj_radius_y"]

    # Fill Ability rows (190..224)
    for idx in range(N_ABILITIES):
        vid = CARD_ABILITY_OFFSET + idx
        ab = crtb.abilities[int(v2_ability_to_table[idx])]
        mech = crtb.collect_action_classes([ab["on_act_id"]])
        row = np.zeros((D_STATIC_CARD,), dtype=np.float32)
        row[0] = float(ab["mana_cost"]) / 10.0
        row[28] = 1.0  # ability marker
        row[32] = _clamp(float(ab["cooldown_ms"]) / 25000.0, 0.0, 2.0)
        row[33] = _clamp(float(ab["cast_time_ms"]) / 3000.0, 0.0, 2.0)
        row[34] = _clamp(float(ab["duration_ms"]) / 8000.0, 0.0, 2.0)
        row[35] = _clamp(float(ab["dash_range"]) / 10000.0, 0.0, 2.0)
        row[36] = 1.0 if ab["switch_lanes"] else 0.0
        row[37] = 1.0 if (ab["resurrect_enemies"] or ab["resurrect_own"]) else 0.0
        row[38] = _clamp(float(ab["spawn_limit"]) / 16.0, 0.0, 2.0)
        row[39] = 1.0 if ab["buff_id"] >= 0 else 0.0
        row[40] = 1.0 if ab["aoe_id"] >= 0 else 0.0
        row[47] = _clamp(float(np.sum(mech)) / 10.0, 0.0, 2.0)
        row[48:64] = np.tanh(mech @ _MECH_PROJ_128_TO_16)
        X_static_card[vid] = row
        card_mech_multihot[vid] = mech
        v2_cost[vid] = int(ab["mana_cost"])
        cf_props["elixir_cost"][vid] = float(ab["mana_cost"])

    # Fill Support Tower Troop rows (225..228)
    for idx in range(N_TOWER_TROOPS):
        vid = CARD_TOWER_OFFSET + idx
        sc = crtb.support_cards[int(v2_tower_to_support[idx])]
        mech = crtb.collect_action_classes([sc["summoner_action_id"]])
        row = np.zeros((D_STATIC_CARD,), dtype=np.float32)
        row[2] = 1.0
        row[31] = float(idx) / 3.0
        row[48:64] = np.tanh(mech @ _MECH_PROJ_128_TO_16)
        X_static_card[vid] = row
        card_mech_multihot[vid] = mech

    # MergeMaiden (Spirit Empress) 3-elixir ground vs 6-elixir mounted air static rows
    mm_low = X_static_card[MERGE_MAIDEN_V2_ID].copy()
    mm_high = X_static_card[MERGE_MAIDEN_V2_ID].copy()
    mm_tcid = int(v2_to_tbl[MERGE_MAIDEN_V2_ID])
    mm_card = crtb.cards[mm_tcid]
    if mm_card["vo_cnt"] >= 2:
        opts = [crtb.variant_options[mm_card["vo_off"] + k] for k in range(mm_card["vo_cnt"])]
        opts.sort(key=lambda o: o[3])  # sort by cost ascending (3 vs 6)
        if 0 <= opts[0][0] < len(crtb.cards):
            mm_low, _, _, _ = _fill_card_row_from_tbl(opts[0][0])
        if 0 <= opts[-1][0] < len(crtb.cards):
            mm_high, _, _, _ = _fill_card_row_from_tbl(opts[-1][0])

    # 4. Deterministic SHA-256 fingerprint over binary + vocab + static priors + layout constants
    h = hashlib.sha256()
    h.update(f"{SCHEMA_VERSION_V2}|{TABLE_VERSION_V2}|{ABI_VERSION_V2}|{crtb.bin_sha256}\n".encode("utf-8"))
    h.update("|".join(card_names).encode("utf-8"))
    h.update(v2_to_tbl.tobytes())
    h.update(v2_ability_to_table.tobytes())
    h.update(v2_tower_to_support.tobytes())
    h.update(v2_even_fp.tobytes())
    h.update(np.ascontiguousarray(X_static_card, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(X_static_ent, dtype=np.float32).tobytes())
    schema_sha256 = h.hexdigest()

    name_to_v2 = {nm: i for i, nm in enumerate(card_names) if nm}
    schema = SchemaV2(
        schema_version=SCHEMA_VERSION_V2,
        table_version=TABLE_VERSION_V2,
        abi_version=ABI_VERSION_V2,
        bin_sha256=crtb.bin_sha256,
        schema_sha256=schema_sha256,
        card_names=tuple(card_names),
        name_to_v2_card=name_to_v2,
        v2_card_to_table_card=v2_to_tbl,
        table_card_to_v2_card=tbl_to_v2,
        v2_ability_to_table=v2_ability_to_table,
        v2_tower_to_support=v2_tower_to_support,
        v2_base_to_evo=v2_base_to_evo,
        v2_base_to_hero=v2_base_to_hero,
        v2_card_to_base=v2_to_base,
        v2_card_form=v2_form,
        v2_card_cost=v2_cost,
        v2_card_is_even_fp=v2_even_fp,
        v2_card_is_champion=v2_is_champ,
        v2_card_is_spell=v2_is_spell,
        v2_card_is_building=v2_is_bldg,
        v2_card_evo_cycles=v2_evo_cycles,
        X_static_card=X_static_card,
        X_static_ent=X_static_ent,
        card_mech_multihot=card_mech_multihot,
        merge_maiden_low_static=mm_low,
        merge_maiden_high_static=mm_high,
        card_field_props=cf_props,
        num_units=len(crtb.units),
        num_projectiles=len(crtb.projectiles),
        num_areas=len(crtb.area_effects),
    )
    _SCHEMA_CACHE[key] = schema
    return schema


# ---------------------------------------------------------------------------
# Dynamic Slot Resolution Helpers (`Mirror` & `MergeMaiden`)
# ---------------------------------------------------------------------------
def resolve_dynamic_card_static(
    schema: SchemaV2,
    card_id: int,
    *,
    last_played_card_id: int = 0,
    last_played_form: int = FORM_BASIC,
    free_elixir: float = 0.0,
) -> tuple[int, int, np.ndarray, float, bool]:
    """Resolve dynamic static row for `Mirror` or `MergeMaiden` (pure Python/NumPy helper).

    Returns: `(effective_card_id, effective_form, static_row_64, effective_cost, is_mirrored)`.
    """
    if card_id == MIRROR_V2_ID:
        if last_played_card_id <= 0 or last_played_card_id == MIRROR_V2_ID:
            return MIRROR_V2_ID, FORM_MIRRORED, schema.X_static_card[MIRROR_V2_ID].copy(), 0.0, True
        row = schema.X_static_card[last_played_card_id].copy()
        eff_cost = float(schema.v2_card_cost[last_played_card_id]) + 1.0
        row[0] = eff_cost / 10.0
        # +10% level+1 scaling on HP/damage/DPS/CT-damage symlog channels (approx +0.01 in symlog10)
        for ch in (5, 6, 7, 18):
            if row[ch] > 0.0:
                raw_v = math.expm1(row[ch] * 10.0) * 1.10
                row[ch] = _symlog10(raw_v)
        row[29] = 1.0
        return last_played_card_id, FORM_MIRRORED, row, eff_cost, True

    if card_id == MERGE_MAIDEN_V2_ID:
        if free_elixir >= 6.0:
            return MERGE_MAIDEN_V2_ID, FORM_BASIC, schema.merge_maiden_high_static.copy(), 6.0, False
        return MERGE_MAIDEN_V2_ID, FORM_BASIC, schema.merge_maiden_low_static.copy(), 3.0, False

    return card_id, int(schema.v2_card_form[card_id]), schema.X_static_card[card_id].copy(), float(schema.v2_card_cost[card_id]), False


# ---------------------------------------------------------------------------
# Exact X-Mirror Symmetry for `obs_v3`, Tiles & Actions (NumPy & JAX compatible)
# ---------------------------------------------------------------------------
def _xp_for(*arrays: Any) -> Any:
    for a in arrays:
        if hasattr(a, "__jax_array__") or type(a).__module__.startswith("jax"):
            import jax.numpy as jnp
            return jnp
    return np


def mirror_x_tile_index(tx: int, is_even_fp: bool) -> int:
    """Exact scalar X-mirror tile index (`17 - tx` for odd, `18 - tx` with `0 -> 0` for even)."""
    if is_even_fp:
        return 0 if tx <= 0 else (GRID_W - tx)
    return (GRID_W - 1) - tx


def mirror_tile_flat_v2(
    tile_arr: Any,
    is_even_fp: Any,
    *,
    mask_value: float = -1e9,
    enforce_even_col0: bool = True,
) -> Any:
    """Mirror `(..., 576)` or `(..., 32, 18)` tile logits/masks along X (odd `17-tx`, even `18-tx`)."""
    xp = _xp_for(tile_arr, is_even_fp)
    arr = xp.asarray(tile_arr)
    is_2d = arr.ndim >= 2 and arr.shape[-2:] == (GRID_H, GRID_W)
    lead = arr.shape[:-2] if is_2d else arr.shape[:-1]

    if xp is np:
        src_2d = arr.reshape(lead + (GRID_H, GRID_W))
        ef_arr = np.asarray(is_even_fp, dtype=np.bool_)
        if len(lead) == 0:
            if bool(ef_arr.item()):
                out_2d = np.empty_like(src_2d)
                if enforce_even_col0:
                    out_2d[:, 0] = False if arr.dtype == np.bool_ else np.asarray(mask_value, dtype=arr.dtype)
                else:
                    out_2d[:, 0] = src_2d[:, 0]
                out_2d[:, 1:] = src_2d[:, GRID_W - 1 : 0 : -1]
            else:
                out_2d = np.ascontiguousarray(src_2d[:, ::-1])
            return out_2d.reshape(arr.shape)

        while ef_arr.ndim < len(lead):
            ef_arr = np.expand_dims(ef_arr, axis=-1)
        ef_b = np.broadcast_to(ef_arr, lead)
        out_2d = np.ascontiguousarray(src_2d[..., ::-1])
        if np.any(ef_b):
            ev_idx = np.nonzero(ef_b)
            if enforce_even_col0:
                fill_v: Any = False if arr.dtype == np.bool_ else np.asarray(mask_value, dtype=arr.dtype)
                out_2d[ev_idx + (slice(None), 0)] = fill_v
            else:
                out_2d[ev_idx + (slice(None), 0)] = src_2d[ev_idx + (slice(None), 0)]
            out_2d[ev_idx + (slice(None), slice(1, None))] = src_2d[
                ev_idx + (slice(None), slice(GRID_W - 1, 0, -1))
            ]
        return out_2d.reshape(arr.shape)

    flat = arr.reshape(lead + (N_TILES,))
    ef = xp.asarray(is_even_fp, dtype=xp.bool_)
    while ef.ndim < len(lead):
        ef = xp.expand_dims(ef, axis=-1)
    ef = xp.broadcast_to(ef, lead)[..., None]

    odd_m = xp.take(flat, xp.asarray(ODD_MIRROR_FLAT_IDX), axis=-1)
    even_m = xp.take(flat, xp.asarray(EVEN_MIRROR_FLAT_IDX), axis=-1)
    if enforce_even_col0:
        valid_col = xp.asarray(EVEN_VALID_COL_MASK)
        if flat.dtype == xp.bool_:
            even_m = xp.where(valid_col, even_m, False)
        else:
            even_m = xp.where(valid_col, even_m, xp.asarray(mask_value, dtype=flat.dtype))
    return xp.where(ef, even_m, odd_m).reshape(arr.shape)


_SWAP_PERM_CACHE: dict[tuple[int, tuple[tuple[int, int], ...]], np.ndarray] = {}


def _get_swap_perm(n: int, pairs: tuple[tuple[int, int], ...]) -> np.ndarray:
    key = (n, pairs)
    perm = _SWAP_PERM_CACHE.get(key)
    if perm is None:
        arr = np.arange(n, dtype=np.int32)
        for a, b in pairs:
            arr[a], arr[b] = arr[b], arr[a]
        _SWAP_PERM_CACHE[key] = arr
        perm = arr
    return perm


def _swap_axis_pairs(arr: Any, axis: int, pairs: tuple[tuple[int, int], ...], xp: Any) -> Any:
    perm = _get_swap_perm(arr.shape[axis], pairs)
    if xp is np:
        return np.take(arr, perm, axis=axis)
    return xp.take(arr, xp.asarray(perm, dtype=xp.int32), axis=axis)


def _flip_x_cols(feats: Any, mask: Any, cols: tuple[int, ...], xp: Any) -> Any:
    m = xp.asarray(mask, dtype=xp.bool_)
    out = feats if xp is not np else np.array(feats, copy=True)
    one = xp.asarray(1.0, dtype=feats.dtype)
    for c in cols:
        if xp is np:
            col = out[..., c]
            np.subtract(one, col, out=col, where=m)
        else:
            val = xp.where(m, one - out[..., c], out[..., c])
            out = out.at[..., c].set(val)
    return out


def _negate_cols(feats: Any, mask: Any, cols: tuple[int, ...], xp: Any) -> Any:
    m = xp.asarray(mask, dtype=xp.bool_)
    out = feats if xp is not np else np.array(feats, copy=True)
    for c in cols:
        if xp is np:
            col = out[..., c]
            np.negative(col, out=col, where=m)
        else:
            val = xp.where(m, -out[..., c], out[..., c])
            out = out.at[..., c].set(val)
    return out


def mirror_obs_v3(obs: Mapping[str, Any], even_fp_table: Any) -> dict[str, Any]:
    """Exact involutive X-mirror transform `M(M(obs)) == obs` over an `obs_v3` dictionary.

    Works seamlessly on both NumPy arrays and JAX arrays (arbitrary leading batch/time dims).
    """
    xp = _xp_for(*obs.values(), even_fp_table)
    even_tbl = xp.asarray(even_fp_table, dtype=xp.bool_)
    out: dict[str, Any] = {k: xp.asarray(v) for k, v in obs.items()}

    if xp is np:
        if "global_feats" in out:
            gf = np.array(out["global_feats"], copy=True)
            tmp = gf[..., GLOBAL_SWAP_A].copy()
            gf[..., GLOBAL_SWAP_A] = gf[..., GLOBAL_SWAP_B]
            gf[..., GLOBAL_SWAP_B] = tmp
            out["global_feats"] = gf

        for fkey, mkey, col in (
            ("ability_feats", "ability_mask", ABILITY_X_IDX),
            ("own_pending_feats", "own_pending_mask", PENDING_X_IDX),
            ("opp_cycle_feats", "opp_cycle_mask", OPP_CYCLE_X_IDX),
            ("opp_recent_feats", "opp_recent_mask", OPP_RECENT_X_IDX),
            ("opp_pending_feats", "opp_pending_mask", PENDING_X_IDX),
        ):
            if fkey in out:
                arr = np.array(out[fkey], copy=True)
                msk = np.asarray(out[mkey], dtype=np.bool_) if mkey in out else (arr[..., 0] > 0.5)
                col_v = arr[..., col]
                np.subtract(np.asarray(1.0, dtype=arr.dtype), col_v, out=col_v, where=msk)
                out[fkey] = arr

        if "entity_feats" in out:
            ef = np.array(out["entity_feats"], copy=True)
            em = (
                np.asarray(out["entity_mask"], dtype=np.bool_)
                if "entity_mask" in out
                else np.ones(ef.shape[:-1], dtype=np.bool_)
            )
            one = np.asarray(1.0, dtype=ef.dtype)
            for c in ENTITY_X_INDICES:
                col_v = ef[..., c]
                np.subtract(one, col_v, out=col_v, where=em)
            for c in ENTITY_NEGATE_INDICES:
                col_v = ef[..., c]
                np.negative(col_v, out=col_v, where=em)
            tmp_t = ef[..., TOWER_SWAP_A, :].copy()
            ef[..., TOWER_SWAP_A, :] = ef[..., TOWER_SWAP_B, :]
            ef[..., TOWER_SWAP_B, :] = tmp_t
            out["entity_feats"] = ef

            for key in ("entity_ids", "entity_card_ids", "entity_mask"):
                if key in out:
                    ka = np.array(out[key], copy=True)
                    tmp_k = ka[..., TOWER_SWAP_A].copy()
                    ka[..., TOWER_SWAP_A] = ka[..., TOWER_SWAP_B]
                    ka[..., TOWER_SWAP_B] = tmp_k
                    out[key] = ka
            if "entity_target_slot" in out:
                ts = np.array(out["entity_target_slot"], copy=True)
                tmp_ts = ts[..., TOWER_SWAP_A].copy()
                ts[..., TOWER_SWAP_A] = ts[..., TOWER_SWAP_B]
                ts[..., TOWER_SWAP_B] = tmp_ts
                m0 = ts == 0
                m1 = ts == 1
                m3 = ts == 3
                m4 = ts == 4
                ts[m0] = 1
                ts[m1] = 0
                ts[m3] = 4
                ts[m4] = 3
                out["entity_target_slot"] = ts

        if "base_map" in out:
            out["base_map"] = np.ascontiguousarray(out["base_map"][..., ::-1, :])

        if "legal_tile_mask" in out and "hand_ids" in out:
            hand_even = even_tbl[out["hand_ids"]]
            out["legal_tile_mask"] = mirror_tile_flat_v2(out["legal_tile_mask"], hand_even)

        if "priv_global" in out:
            pg = np.array(out["priv_global"], copy=True)
            tmp_p = pg[..., PRIV_GLOBAL_SWAP_A].copy()
            pg[..., PRIV_GLOBAL_SWAP_A] = pg[..., PRIV_GLOBAL_SWAP_B]
            pg[..., PRIV_GLOBAL_SWAP_B] = tmp_p
            has_inf = pg[..., 20] > 0.5
            col_v = pg[..., PRIV_GLOBAL_INFLIGHT_X_IDX]
            np.subtract(np.asarray(1.0, dtype=pg.dtype), col_v, out=col_v, where=has_inf)
            out["priv_global"] = pg

        return out

    if "global_feats" in out:
        out["global_feats"] = _swap_axis_pairs(out["global_feats"], -1, GLOBAL_SWAP_PAIRS, xp)

    if "ability_feats" in out:
        am = out.get("ability_mask", out["ability_feats"][..., 0] > 0.5)
        out["ability_feats"] = _flip_x_cols(out["ability_feats"], am, (ABILITY_X_IDX,), xp)

    if "own_pending_feats" in out:
        pm = out.get("own_pending_mask", out["own_pending_feats"][..., 0] > 0.5)
        out["own_pending_feats"] = _flip_x_cols(out["own_pending_feats"], pm, (PENDING_X_IDX,), xp)

    if "opp_cycle_feats" in out:
        cm = out.get("opp_cycle_mask", out["opp_cycle_feats"][..., 0] > 0.5)
        out["opp_cycle_feats"] = _flip_x_cols(out["opp_cycle_feats"], cm, (OPP_CYCLE_X_IDX,), xp)

    if "opp_recent_feats" in out:
        rm = out.get("opp_recent_mask", out["opp_recent_feats"][..., 0] > 0.5)
        out["opp_recent_feats"] = _flip_x_cols(out["opp_recent_feats"], rm, (OPP_RECENT_X_IDX,), xp)

    if "entity_feats" in out:
        em = out.get("entity_mask", xp.ones(out["entity_feats"].shape[:-1], dtype=xp.bool_))
        ef = _flip_x_cols(out["entity_feats"], em, ENTITY_X_INDICES, xp)
        ef = _negate_cols(ef, em, ENTITY_NEGATE_INDICES, xp)
        out["entity_feats"] = _swap_axis_pairs(ef, -2, TOWER_SWAP_PAIRS, xp)
        for key in ("entity_ids", "entity_card_ids", "entity_mask"):
            if key in out:
                out[key] = _swap_axis_pairs(out[key], -1, TOWER_SWAP_PAIRS, xp)
        if "entity_target_slot" in out:
            ts = _swap_axis_pairs(out["entity_target_slot"], -1, TOWER_SWAP_PAIRS, xp)
            # Also remap tower target indices 0<->1 and 3<->4!
            ts_remapped = xp.where(
                ts == 0, 1,
                xp.where(ts == 1, 0, xp.where(ts == 3, 4, xp.where(ts == 4, 3, ts))),
            )
            out["entity_target_slot"] = ts_remapped

    if "base_map" in out:
        out["base_map"] = xp.flip(out["base_map"], axis=-2)

    if "legal_tile_mask" in out and "hand_ids" in out:
        hand_even = even_tbl[out["hand_ids"]]
        out["legal_tile_mask"] = mirror_tile_flat_v2(out["legal_tile_mask"], hand_even)

    # Privileged Critic / Aux fields (if present)
    if "priv_global" in out:
        pg = _swap_axis_pairs(out["priv_global"], -1, PRIV_GLOBAL_SWAP_PAIRS, xp)
        has_inf = pg[..., 20] > 0.5
        pg = _flip_x_cols(pg, has_inf, (PRIV_GLOBAL_INFLIGHT_X_IDX,), xp)
        out["priv_global"] = pg

    if "opp_pending_feats" in out:
        opm = out.get("opp_pending_mask", out["opp_pending_feats"][..., 0] > 0.5)
        out["opp_pending_feats"] = _flip_x_cols(out["opp_pending_feats"], opm, (PENDING_X_IDX,), xp)

    return out


# ---------------------------------------------------------------------------
# Action Encoding Helpers (7-Slot Flat <-> Gate(2)/Option(6)/Tile(576))
# ---------------------------------------------------------------------------
def split_action_slot(action_slot: Any) -> tuple[Any, Any, Any]:
    """Convert flat `action_slot` in `[0..6]` to `(gate, option, is_card_play)`.

    - `action_slot == 0`: `gate=0 (WAIT)`, `option=0 (ignored)`, `is_card_play=False`
    - `action_slot in 1..4`: `gate=1 (ACT)`, `option=action_slot-1 in 0..3`, `is_card_play=True`
    - `action_slot in 5..6`: `gate=1 (ACT)`, `option=action_slot-1 in 4..5`, `is_card_play=False`
    """
    xp = _xp_for(action_slot)
    s = xp.asarray(action_slot, dtype=xp.int32)
    gate = (s > 0).astype(xp.int32)
    option = xp.where(s > 0, s - 1, 0)
    is_card_play = (s >= 1) & (s <= N_HAND)
    return gate, option, is_card_play


def join_action_slot(gate: Any, option: Any) -> Any:
    """Inverse of `split_action_slot`: `(gate in {0,1}, option in {0..5}) -> action_slot in {0..6}`."""
    xp = _xp_for(gate, option)
    g = xp.asarray(gate, dtype=xp.int32)
    o = xp.asarray(option, dtype=xp.int32)
    return xp.where(g > 0, o + 1, 0)
