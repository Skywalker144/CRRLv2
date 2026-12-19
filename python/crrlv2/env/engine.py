"""Checked native entry points. Only web battles have rendering access."""
import subprocess

from sim.crsim_vecenv_v2 import (
    CrSimV2BattleHandle as Battle, CrSimV2TablesHandle, CrSimVecEnvV2, DEFAULT_LIB_V2_PATH,
)
from .schema import ROOT, CONTRACT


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


def vector(n, *, workers=4, seed=8100, command_delay_ticks: int = 20):
    return CrSimVecEnvV2(n, num_threads=workers, decision_ticks=5, seed=seed,
                         command_delay_ticks=command_delay_ticks,
                         include_privileged=False, ghost_horizon=60, ghost_idle_mode=1,
                         auto_reset=False, lib_path=library())


def public(battle: Battle, seat, horizon=60):
    w, o, fault = battle.extract_obs_v4_public(seat, horizon, 1)
    if fault:
        raise RuntimeError(f'Observer fault {fault} at tick {w[177]} seat {seat}')
    return w, o
