"""Schema 4.2 fingerprints and the sole public decision protocol."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from sim.crsim_vecenv_v2 import (
    CRSIM_V4_SCHEMA_MAJOR as SCHEMA_MAJOR, CRSIM_V4_SCHEMA_MINOR as SCHEMA_MINOR,
    CRSIM_V4_STRIDE_U32 as STRIDE_U32, DEFAULT_TABLES_BIN_PATH as TABLES,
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
    observer_abi_version=3,
)

VIEW_VERSION = 'strict-human-s0-v1'
OPENING_TICKS = 80
ENGINE_VERSION = 'crsim-d20-reaction5-open80-v2'


@dataclass(frozen=True)
class Observation:
    """Immutable protocol identity. Metadata can describe it but cannot switch it."""
    command_delay_ticks: int = 20
    reaction_delay_ticks: int = 5
    strict_human_obs: bool = True

    def __post_init__(self):
        for key, expected in (('command_delay_ticks', 20), ('reaction_delay_ticks', 5),
                              ('strict_human_obs', True)):
            value = getattr(self, key)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f'Strict Human-S0 requires {key}={expected}')

    @property
    def versions(self):
        return dict(observation_view_version=VIEW_VERSION, engine_semantics_version=ENGINE_VERSION)


def match_protocol(views):
    """Require the same strict protocol for every entrant."""
    views = tuple(views)
    keys = ('command_delay_ticks', 'reaction_delay_ticks', 'strict_human_obs')
    for key in keys:
        if {getattr(v, key) for v in views} != {getattr(Observation(), key)}:
            raise ValueError(f'Mismatched {key}')
    return {k: getattr(views[0], k) for k in keys}


def verify_files():
    hashes = {}
    for path, pin in PINS.items():
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
        if hashes[path.name] != pin:
            raise ValueError(f'SHA-256 mismatch for {path}')
    return hashes
