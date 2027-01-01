"""Run identities bind initialization, effective settings, learner and native ABI."""
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import logging
import math
from pathlib import Path

import torch

from .config import KL_KEYS, TrainConfig
from .env.engine import Engine
from .env.schema import ROOT, CONTRACT, Observation
from .env.decks import ASSET, ASSET_SHA256
from .training.checkpoint import canonical, digest, atomic
from .training.rng import RNG_VERSION


def effective_config(cfg):
    """Run identity includes every training setting, including explicit zeros."""
    return asdict(cfg)


_OPTIONAL_DEFAULTS = dict(dynamics_weight=0., ppg_window=1, ppg_dynamics_weight=0.,
                          pfsp_mode='legacy', pfsp_uniform_weight=0, pfsp_hard_weight=0,
                          pfsp_balanced_weight=0, pfsp_half_life_updates=0,
                          pfsp_adaptive=False, pfsp_min_frac=.1, pfsp_max_frac=.5,
                          slow_emagnet_weight=0., slow_emagnet_decay=.9995,
                          **{k: getattr(TrainConfig, k) for k in KL_KEYS.split()})


def manifest_config(cfg):
    """Keep pre-existing run identities when newer opt-in features are disabled."""
    config = effective_config(cfg)
    for name, default in _OPTIONAL_DEFAULTS.items():
        if name.startswith('ppo_kl_') and cfg.ppo_kl_target:
            continue
        if name == 'slow_emagnet_decay' and cfg.slow_emagnet_weight:
            continue
        if name in ('pfsp_min_frac', 'pfsp_max_frac') and cfg.pfsp_adaptive:
            continue
        if config.get(name) == default:
            config.pop(name)
    if not config.get('pair_by_slot'):
        config.pop('pair_by_slot', None)
    return config


def matches_planned_config(stored, planned):
    """Tolerate only the disabled defaults omitted by manifest_config."""
    for name, default in _OPTIONAL_DEFAULTS.items():
        if name.startswith('ppo_kl_') and planned.get('ppo_kl_target'):
            continue
        if name not in stored and planned.get(name) == default:
            stored = {**stored, name: default}
    if 'pair_by_slot' not in stored and planned.get('pair_by_slot') is False:
        return dict(stored, pair_by_slot=False) == planned
    return stored == planned


def fingerprints(cfg=None):
    with Engine() as tables:
        engine = tables.hashes_v4()
    versions = Observation().versions
    if cfg is not None:
        from .models.registry import layout_digest
        versions['policy_layout'] = layout_digest(cfg.profile)
        if cfg.emagnet_weight or cfg.slow_emagnet_weight:
            versions['emagnet_clock'] = 'post-ppo-epoch-v1'
        if cfg.ppo_kl_target:
            versions['ppo_kl_control'] = 'joint-k3-final-minibatch-median-v1'
    if cfg is not None and cfg.eval_every and cfg.elo_ladder:
        from .global_elo import load_ladder, joint_fingerprint
        versions['elo_ladder'] = (joint_fingerprint(cfg) if cfg.elo_ladder == 'joint'
                                  else load_ladder(cfg, verify_all=True)['id'])
    return dict(**versions, engine=engine, contract=CONTRACT, inventory=ASSET_SHA256,
                classic=digest(ASSET.with_name('classic6.json')), rng=RNG_VERSION,
                torch=str(torch.__version__), algorithm='crrlv2-joint-ppo-open80-replay-v3')


def identity(cfg, hashes, weights):
    origin = dict(weights=digest(weights) if weights else None)
    body = dict(config=manifest_config(cfg), hashes=hashes, origin=origin)
    return dict(body, run_id=hashlib.sha256(canonical(body)).hexdigest())


def validate_identity(path, cfg, hashes):
    doc = json.loads(path.read_bytes())
    body = dict(config=manifest_config(cfg), hashes=hashes, origin=doc['origin'])
    if (doc.get('run_id') != hashlib.sha256(canonical(body)).hexdigest()
            or any(doc[k] != v for k, v in body.items())):
        raise ValueError('Incompatible run identity or effective configuration')
    return doc


@contextmanager
def lease(directory):
    directory = Path(directory).resolve()
    if not directory.is_relative_to(ROOT):
        raise ValueError('Run directory must be inside CRRL')
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield directory


def _orphan(file, data):
    if data:
        suffix = hashlib.sha256(data).hexdigest()[:16]
        path = file.with_name(file.name+'.orphan-'+suffix)
        atomic(path, data)
        return path.name


def _training_row(row):
    """Validate persisted inputs to the health window, budget and plots before merging."""
    def count(x):
        return type(x) is int and 0 <= x < 2**63

    def number(x):
        return type(x) in (int, float) and math.isfinite(x)

    try:
        targets, learn = row['targets'], row['learn']
        chips, k3 = row['chip_memory'], learn['initial_policy_kl']
        if not (isinstance(targets, dict) and isinstance(learn, dict)
                and isinstance(chips, list) and chips
                and all(isinstance(c, dict) and number(c['conservative_gib'])
                        and c['conservative_gib'] >= 0 for c in chips)
                and isinstance(k3, list) and len(k3) == 3
                and all(number(v) and v <= 1e-4 for v in k3)
                and count(learn['rollback']['nonfinite']) and learn['rollback']['nonfinite'] == 0
                and all(count(targets[k]) for k in ('valid_seats', 'engine_steps', 'engine_faults',
                                                     'replay_size', 'replay_samples'))
                and targets['engine_steps'] > 0
                and targets['engine_faults'] <= targets['engine_steps']
                and targets['valid_seats'] <= 2 * targets['engine_steps']):
            return False
        if not (isinstance(row['profile'], str) and row['profile'] and count(row['frames'])
                and learn['update'] == row['update'] and learn['frames'] == row['frames']
                and all(number(row[k]) and row[k] >= 0 for k in (
                    'wall_s', 'training_frames_per_second', 'all_player_decisions_per_second', 'peak_allocated_gib', 'peak_reserved_gib'))
                and row['peak_reserved_gib'] <= 28.0
                and row['wall_s'] > 0 and isinstance(row['collector'], dict)
                and count(row['actions']['full'])
                and all(number(row['actions'][k]) for k in ('play_rate', 'full_wait_rate'))
                and number(row['league']['normal_score'])):
            return False
        # Match trainer._telemetry, allowing roundoff well below a single seat.
        wall = row['wall_s']
        if not (math.isclose(row['training_frames_per_second'], targets['valid_seats']/wall,
                             rel_tol=1e-9, abs_tol=1e-12)
                and math.isclose(row['all_player_decisions_per_second'], 2*targets['engine_steps']/wall,
                                 rel_tol=1e-9, abs_tol=1e-12)):
            return False
        # Python's JSON decoder also accepts NaN, Infinity and overflowing exponents.
        canonical(row)
        return True
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        return False


def reconcile(directory, completed, committed=None, *, run_id=None):
    """Merge the two independently flushed logs using only identified, durable updates."""
    from .training import checkpoint as cp
    from .training.health import WINDOW

    if run_id is None and (directory/'config.json').exists():
        run_id = json.loads((directory/'config.json').read_bytes())['run_id']
    if run_id is None and isinstance(committed, dict):
        run_id = committed.get('run_id')

    def valid(row):
        return (isinstance(row, dict) and type(row.get('update')) is int
                and 1 <= row['update'] <= completed
                and (run_id is None or row.get('run_id') == run_id)
                and ('run_id' not in row or _training_row(row)))

    # Retain serialized lines, not the full decoded training history.
    rows = {}
    if valid(committed) and committed['update'] == completed:
        rows[completed] = canonical(committed)+b'\n'
    elif committed is not None:
        logging.warning('Ignoring invalid recovery record for u%s', completed)

    # Seed both generations before either log can win a conflict.
    for row in cp.retained_metrics(directory/'checkpoints', run_id, completed, rows):
        if valid(row):
            rows[row['update']] = canonical(row)+b'\n'
        else:
            logging.warning('Ignoring invalid retained recovery record for u%s', row['update'])

    # Only a verified record can arbitrate between different valid log entries.
    verified = set(rows)
    sources, conflicts = {}, set()
    files = (directory/'train.jsonl', directory/'metrics.jsonl')
    rejected = {file: bytearray() for file in files}
    for file in files:
        if not file.exists():
            continue
        with file.open('rb') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    row = None
                if not valid(row) or row['update'] in conflicts:
                    rejected[file].extend(line)
                    continue
                u = row['update']
                if u not in rows:
                    rows[u], sources[u] = line, file
                elif rows[u] != line and json.loads(rows[u]) != row:
                    rejected[file].extend(line)
                    if u not in verified:
                        conflicts.add(u)
                        rejected[sources[u]].extend(rows.pop(u))

    evidence = {file.name: _orphan(file, data) for file, data in rejected.items() if data}
    if conflicts:
        path = directory/'recovery_conflicts.json'
        atomic(path, canonical(dict(run_id=run_id, checkpoint_update=completed,
                                    conflicts=sorted(conflicts), evidence=evidence)))
        logging.warning('Conflicting training metrics without a verified record, see %s', path)

    missing = [u for u in range(1, completed+1) if u not in rows]
    diagnostic = directory/'recovery_gaps.json'
    if missing:
        logging.warning('Missing training metrics for %d updates, first u%d, see %s',
                        len(missing), missing[0], diagnostic)
        atomic(diagnostic, canonical(dict(run_id=run_id, checkpoint_update=completed, missing=missing)))
    else:
        diagnostic.unlink(missing_ok=True)
    ordered = sorted(rows)
    repaired = b''.join(rows[u] if rows[u].endswith(b'\n') else rows[u]+b'\n' for u in ordered)
    for file in files:
        if not file.exists() and not completed:
            continue
        if not file.exists() or file.read_bytes() != repaired:
            atomic(file, repaired)
    health = directory/'health.json'
    if ordered:
        atomic(health, rows[ordered[-1]].rstrip(b'\n'))
    else:
        health.unlink(missing_ok=True)

    # Auxiliary logs may contain multiple events per update and have their own schema.
    for name in ('eval_metrics.jsonl', 'probe_metrics.jsonl', 'eval_errors.jsonl'):
        file = directory/name
        if not file.exists():
            continue
        raw = file.read_bytes()
        kept, rejected = bytearray(), bytearray()
        for line in raw.splitlines(keepends=True):
            try:
                u = json.loads(line)['update']
            except (ValueError, KeyError, TypeError):
                u = None
            if type(u) is int and 1 <= u <= completed:
                kept.extend(line if line.endswith(b'\n') else line+b'\n')
            else:
                rejected.extend(line)
        _orphan(file, rejected)
        if kept != raw:
            atomic(file, kept)
    return [json.loads(rows[u]) for u in ordered[-WINDOW:]]
