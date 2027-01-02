"""Standalone pooled cross-play of published A1 policies."""
import argparse
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path

import torch

from . import autoelo
from .env.schema import Observation, match_protocol
from .models.registry import A1
from .profiles import output_dir
from .publication import observation_from_manifest
from .training import checkpoint as cp

HOLDOUT_SEEDS = (97301, 98301)


def _entries(policies, *, seatwise_views=False):
    entries = {}
    for arg in policies:
        source = str(arg)
        alias, sep, raw = source.partition('=')
        path = Path(raw if sep else alias).resolve()
        name = alias if sep else path.stem
        if not sep:
            for parent in path.parents:
                if name not in entries:
                    break
                name = f'{parent.name}/{name}'
        if not name or name in entries or path.suffix != '.npz' or any(c in name for c in '|\r\n'):
            raise ValueError(f'Expected distinct [name=]policy.npz arguments, got {arg}')
        meta = path.with_suffix('.json')
        doc = json.loads(meta.read_bytes())
        if observation_from_manifest(doc) != A1:
            raise ValueError(f'Expected Player View with 20 command ticks and 5 reaction ticks at {path}')
        if cp.digest(path) != doc['npz_sha256']:
            raise ValueError(f'Policy digest mismatch at {path}')
        entries[name] = dict(arm=name, update=doc['update'], elapsed=0., frames=None, gpu=None,
                             path=str(path), sha256=doc['npz_sha256'], manifest=cp.digest(meta),
                             observation=asdict(A1), architecture=doc['profile'],
                             layout_sha256=doc['layout_sha256'])
    if len(entries) < 2:
        raise ValueError('At least two policies required')
    autoelo.packet_protocol((e['architecture'] for e in entries.values()), seatwise_views=seatwise_views)
    return entries


def check_seeds(seed, count, *, allow_holdout=False):
    if type(allow_holdout) is not bool or seed < 0 or count < 1 or seed+count > 2**64:
        raise ValueError('Invalid evaluation seed range or holdout authorization')
    if not allow_holdout and any(seed <= x < seed+count for x in HOLDOUT_SEEDS):
        raise ValueError('Evaluation seed range overlaps a reserved holdout seed')


def run_suite(policies, work_dir, *, pool='core80', pairs=8, seed=7301, bootstrap=1000,
              pool_envs=256, workers=16, precision='bf16_compensated', temperature='standard',
              deck_matrix_pairs=1, allow_holdout=False, recurrent_cuda_graphs=True, seatwise_views=False,
              recurrent_streams=autoelo.DEFAULTS['recurrent_streams']):
    if pool not in ('classic6', 'core80') or bootstrap < 1:
        raise ValueError('Choose classic6 or core80 and positive bootstrap replicates')
    sweep = deck_matrix_pairs if pool == 'classic6' else 0
    settings = autoelo._validate(dict(autoelo.DEFAULTS, eval_pool=pool, pairs=pairs, seed=seed,
        bootstrap=bootstrap, pool_envs=pool_envs, workers=workers, precision=precision,
        temperature=temperature, deck_matrix_pairs=sweep, recurrent_cuda_graphs=recurrent_cuda_graphs,
        recurrent_streams=recurrent_streams))
    check_seeds(seed,max(pairs,36*sweep),allow_holdout=allow_holdout)
    if allow_holdout:
        settings['holdout_evaluation'] = True
    entries = _entries(policies, seatwise_views=seatwise_views)
    if seatwise_views:
        settings['seatwise_views'] = True
    folder = output_dir('.', work_dir)
    views = [Observation(**entry['observation']) for entry in entries.values()]
    spec = autoelo.EvalSpec.resolve(settings)
    return autoelo.rate_policies(folder, entries, list(combinations(entries, 2)), list(entries),
                                 settings, asdict(spec), match_protocol(views))


def main(argv=None, *, final_freeze=False):
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    if final_freeze:
        parser.add_argument('--allow-final-holdout-freeze',action='store_true',dest='allow_holdout',
                            help='Final frozen evaluation only. Marks the entire result as holdout.')
    parser.add_argument('--no-recurrent-cuda-graphs',action='store_false',dest='recurrent_cuda_graphs')
    parser.add_argument('--seatwise-views', action='store_true',
                        help='Play Board and V4 together using each policy’s own delayed public view.')
    parser.add_argument('policies', nargs='+', metavar='[NAME=]POLICY.npz')
    parser.add_argument('--work-dir', '--output', required=True, type=Path)
    parser.add_argument('--pool', choices=('classic6','core80'), default='core80')
    parser.add_argument('--deck-matrix-pairs', type=int, default=1)
    for key in ('pairs', 'seed', 'bootstrap', 'pool_envs', 'workers', 'recurrent_streams',
                'precision', 'temperature'):
        default = autoelo.DEFAULTS[key]
        parser.add_argument('--'+key.replace('_','-'), type=type(default), default=default)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        result = run_suite(**vars(args))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main(final_freeze=True)
