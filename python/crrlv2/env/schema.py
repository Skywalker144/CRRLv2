"""Schema 4.2 fingerprints and lossless public EffectOracle transport."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from sim.crsim_vecenv_v2 import (
    CRSIM_V4_SCHEMA_MAJOR as SCHEMA_MAJOR, CRSIM_V4_SCHEMA_MINOR as SCHEMA_MINOR,
    CRSIM_V4_STRIDE_U32 as STRIDE_U32, DEFAULT_TABLES_BIN_PATH as TABLES,
    v4_bucket_caps,
)

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / 'data/official_weights'
ACTOR = WEIGHTS / 'actor_u008100.npz'
PINS = {
    TABLES: '9bfbf96d4932b721360edccfac6dbaeeb1ab6c1c31c12595a81c977bb491608d',
    ACTOR: 'f6cdb92923ff4c8d8013bd33b068d7bab02b3f059f8dff25cedc08b87f3b539e',
    ACTOR.with_suffix('.json'): '3d4bf47e10dcb2c9e35792e4bbf3da974e17e31f74fdd2e3753262fa62a2bb09',
    WEIGHTS/'static_tab_v4.npy': 'c98bb7b8eebee99e1c7691fd7db63c490035fd8eb1d655ba9a81b118f658848b',
    WEIGHTS/'card_desc_v4.npy': '26935ca71c60366aa4ea5006f60ead63a61a09ca7c715281bc5e5994d16082a5',
}
CONTRACT = dict(
    schema_sha256='40ea77ad4d4d5741160a1901549bfff45dd888557195d49a03c3f6bc731cb373',
    crtb_sha256=PINS[TABLES],
    static_tab_sha256='dfd039e30c5d0aaf435d2d48eb7ee409eeb8cb51adfe6c7e67b223e17a8855b7',
    card_desc_sha256='465574b70c681285e4a22431b2edfc4df8b4903aa9f35643c20d52dd24abd696',
    layout_sha256='cbf749f5c3d9450afd66fa15e09c562021dd95df42f7efd9a77dbf40d37ff343',
    observer_abi_version=3, ghost_horizon=60, ghost_idle_mode=1, weights_unbaked_t1=True,
    cap_tile=10.0, profile='apex_18m_7way', actor_param_count=19590225,
)


# Legacy single-packet view. New protocols use a separate manifest version.
VIEW_VERSION = 'schema42-h0-mask-ledger-and-nontower-source-v1'
ENGINE_VERSION = 'crsim-command-delay-v1'


@dataclass(frozen=True)
class Observation:
    command_delay_ticks: int = 20
    use_oracle: bool = True
    use_phys_ghost: bool = True
    use_observer_ledger: bool = True
    reaction_delay_ticks: int = 0
    strict_human_obs: bool = False

    def __post_init__(self):
        if type(self.command_delay_ticks) is not int or self.command_delay_ticks not in (20, 25):
            raise ValueError('command_delay_ticks must be 20 or 25')
        if (type(self.reaction_delay_ticks) is not int or self.reaction_delay_ticks not in (0, 5)
                or (self.reaction_delay_ticks and self.command_delay_ticks != 20)):
            raise ValueError('reaction_delay_ticks must be 0 or 5, with 5 requiring D20')
        if not all(type(x) is bool for x in (self.use_oracle, self.use_phys_ghost,
                                             self.use_observer_ledger, self.strict_human_obs)):
            raise ValueError('Expected boolean observation switches')
        if self.strict_human_obs and (self.use_oracle or self.use_phys_ghost or self.use_observer_ledger):
            raise ValueError('Strict Human-S0 requires Oracle, PhysGhost and ObserverLedger disabled')
        if self.use_oracle and not (self.use_phys_ghost and self.use_observer_ledger):
            raise ValueError('Oracle requires PhysGhost and ObserverLedger')

    @property
    def versions(self):
        return dict(observation_view_version='strict-human-s0-v1' if self.strict_human_obs else VIEW_VERSION,
                    engine_semantics_version='crsim-d20-reaction5-v1' if self.reaction_delay_ticks else ENGINE_VERSION)


def match_protocol(views):
    """Legacy ablations can still differ in Ghost, ledger or Oracle."""
    views = tuple(views)
    keys = ('command_delay_ticks', 'reaction_delay_ticks', 'strict_human_obs')
    for key in keys:
        if len({getattr(v, key) for v in views}) != 1:
            raise ValueError(f'Mismatched {key}')
    return {k: getattr(views[0], k) for k in keys}


def verify_files(actor=ACTOR):
    hashes = {}
    for path, pin in PINS.items():
        if path in (ACTOR, ACTOR.with_suffix('.json')) and Path(actor).resolve() != ACTOR:
            continue
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
        if hashes[path.name] != pin:
            raise ValueError(f'SHA-256 mismatch for {path}')
    return hashes


def encode_h2c(packed, dense):
    """ROLE_CHIP order. Compact playable hand cards per chip, then zero pad."""
    n = len(packed)
    if (n % 16 or packed.shape != (n, STRIDE_U32) or dense.shape != (n, 4, 576, 4)
            or packed.dtype != np.uint32 or dense.dtype != np.uint32):
        raise ValueError('Expected 4 chips of paired seats, uint32 H1')
    mask = ((packed[:, 176, None] >> np.arange(4)) & 1).astype(bool)
    if (not np.array_equal(mask, packed[:, 104:176].reshape(n, 4, 18).any(-1))
            or np.any(mask & ((packed[:, 1:5] & 65536) == 0)) or dense[~mask].any()):
        raise ValueError('Invalid H1 masks or nonzero ineligible payload')
    counts = mask.reshape(4, -1).sum(1)
    cap = next(x for x in v4_bucket_caps(n // 8) if x >= max(counts))
    compact = np.zeros((4, cap, 576, 4), np.uint32)
    for chip, rows in enumerate(np.split(dense, 4)):
        compact[chip, :counts[chip]] = rows[np.split(mask, 4)[chip]]
    return compact, counts


def check_oracles(h1, h2):
    if h1.fault.any() or h2.fault.any():
        raise RuntimeError('Observer fault')
    np.testing.assert_array_equal(h1.packed, h2.packed)
    compact, counts = encode_h2c(h1.packed, h1.oracle)
    np.testing.assert_array_equal(counts, h2.counts)
    np.testing.assert_array_equal(compact, h2.oracle)
    np.testing.assert_array_equal(h1.oracle, h2.expand_h2c())
    return int(counts.sum())
