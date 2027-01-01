"""Checked native entry points. Only web battles have rendering access."""
import subprocess

from sim.crsim_vecenv_v2 import (
    CrSimV2BattleHandle as Battle, CrSimV2TablesHandle, DEFAULT_LIB_V2_PATH,
)
from .schema import ROOT, CONTRACT, OPENING_TICKS
from .reaction import Reaction
from .native import CrSimVecEnvV2


def library(web=False):
    path = DEFAULT_LIB_V2_PATH
    expected = (ROOT/'sim/abi.txt').read_text().splitlines()
    if len(set(expected)) != 46:
        raise RuntimeError('Invalid ABI reference')
    if web:
        path = path.parent/'web'/path.name
        expected.append('crsim_web_snapshot')
    if not path.exists():
        raise FileNotFoundError(f'{path} missing. Run bash scripts/build.sh')
    symbols = subprocess.check_output(['nm', '-D', '--defined-only', str(path)], text=True)
    actual = sorted(line.split()[-1] for line in symbols.splitlines())
    if actual != sorted(expected):
        raise RuntimeError(f'ABI drift at {path}: {set(expected) ^ set(actual)}')
    return path


class Engine(CrSimV2TablesHandle):
    def __init__(self, web=False):
        super().__init__(lib_path=library(web))
        if self.query_obs_v4()[3] != CONTRACT['schema_sha256']:
            raise ValueError('Observer drift')


class OpeningReaction(Reaction):
    """Keep the real tick in the saved frame and clear only freshly reset seats."""

    def push(self, packed):
        initial = self.previous is None
        frame = super().push(packed, None)
        if not initial:
            reset = packed[:, 177] == OPENING_TICKS
            if reset.any():
                # Delegate blanking (including the strict marker) to the frozen protocol.
                frame.packed[reset] = Reaction().push(packed[reset], None).packed
        return frame


def vector(n, *, workers=4, seed=8100, command_delay_ticks: int = 20,
           include_privileged=False, opening_ticks=OPENING_TICKS):
    return CrSimVecEnvV2(n, num_threads=workers, decision_ticks=5, seed=seed,
                         command_delay_ticks=command_delay_ticks,
                         include_privileged=include_privileged, opening_ticks=opening_ticks,
                         auto_reset=False, lib_path=library())
