"""Run identities bind initialization, effective settings, learner and native ABI."""
from contextlib import contextmanager
from dataclasses import asdict, fields
import fcntl
import hashlib
import json
import logging
import math
from pathlib import Path

import torch

from .env.engine import Engine
from .env.schema import ROOT, CONTRACT, Observation
from .env.decks import ASSET, ASSET_SHA256
from .training.checkpoint import canonical, digest, atomic
from .training.rng import RNG_VERSION


def effective_config(cfg, saved=None):
    # Preserve the exact historical wire dictionary and run_id across resume.
    current = asdict(cfg)
    for key, default in [('legacy_belief_aux',True), ('eval_heuristic',False),
                         ('belief_label_clock','submit'), ('opt_entropy_mode','legacy'),
                         ('opponent_sampling','legacy')]:
        if current[key] == default and (saved is None or key not in saved):
            del current[key]
    # Rebuilding an unchanged pre-schedule recipe must also reproduce the original
    # run_id when there is no saved manifest to compare against yet.
    if saved is None and not (cfg.opt_entropy_floor or cfg.opt_entropy_decay_start or cfg.opt_entropy_decay_end):
        for key in ('opt_entropy_floor','opt_entropy_decay_start','opt_entropy_decay_end'):
            del current[key]
    if saved is not None:
        extensions = {'anci_lr_mult','anci_diagnostics','matchup_curriculum','matchup_uniform_frac',
                      'think_loops_mode','think_loops_max','think_loops_eval',
                      'opt_entropy_floor','opt_entropy_decay_start','opt_entropy_decay_end',
                      'matchup_max_share','br_mode','br_target_frac','br_history_frac','br_self_frac',
                      'opponent_manifest','exploiter_frac','replay_mix_frac','gae_lambda_policy','gae_lambda_value','critic_ghost_horizon',
                      'refresh_updates','aux_mode','aux_phase','actor_value_distill','spr_ema_decay','spr_weight',
                      'pub_spatial_weight','pub_hp_weight','belief_v2_weight',
                      'value_micro', 'prepack', 'frozen_graph_rows',
                      'fast_data', 'cuda_graphs', 'fast_embedding', 'seq_len', 'warmup_updates', 'schedule_frames', 'prior_decay_start', 'prior_decay_end',
                      'tile_decay_start', 'tile_decay_end', 'use_action_prior', 'leak_weight',
                      'gate_entropy_beta', 'opt_entropy_beta', 'sharp_start_frames',
                      'adaptive_start_frames', 'adaptive_min_pairs'}
        for f in fields(cfg):
            # Pre-loop manifests used the legacy depth 4 for both omitted fields.
            default = 4 if f.name in ('think_loops_max','think_loops_eval') else f.default
            if f.name in extensions and f.name not in saved and current[f.name] == default:
                del current[f.name]
    if saved is not None and not (cfg.reaction_delay_ticks or cfg.strict_human_obs):
        prior = {k:v for k,v in current.items() if k not in ('reaction_delay_ticks', 'strict_human_obs')}
        if prior == saved:
            return prior
    if saved is not None and cfg.observation == Observation():
        legacy = {k:v for k,v in current.items() if k not in asdict(Observation())}
        if legacy == saved:
            return legacy
    return current


def fingerprints(cfg=None):
    with Engine() as tables:
        engine = tables.hashes_v4()
    versions = {} if cfg is None or cfg.observation == Observation() else cfg.observation.versions
    if cfg is not None:
        from .models.registry import PROFILES, layout_digest
        if cfg.profile in PROFILES:
            versions = dict(versions, policy_layout=layout_digest(cfg.profile))
    return dict(**versions, engine=engine, contract=CONTRACT, inventory=ASSET_SHA256,
                classic=digest(ASSET.with_name('classic6.json')), rng=RNG_VERSION,
                torch=str(torch.__version__), algorithm='crrlv2-phase4-audit-v1')


def identity(cfg, hashes, weights, exploiters):
    origin = dict(weights=digest(weights) if weights else None,
                  exploiters=[digest(x) for x in exploiters])
    body = dict(config=effective_config(cfg), hashes=hashes, origin=origin)
    return dict(body, run_id=hashlib.sha256(canonical(body)).hexdigest())


def validate_identity(path, cfg, hashes):
    doc = json.loads(path.read_bytes())
    body = dict(config=effective_config(cfg, doc['config']), hashes=hashes, origin=doc['origin'])
    if (doc.get('run_id') != hashlib.sha256(canonical(body)).hexdigest()
            or any(doc[k] != v for k, v in body.items())):
        raise ValueError('Incompatible run identity or effective configuration')
    return doc


@contextmanager
def lease(directory):
    directory = Path(directory).resolve()
    if not directory.is_relative_to(ROOT):
        raise ValueError('Run directory must be inside CRRLv2')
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
        chips, k3 = row['chip_memory'], learn['mb0_k3']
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
                    'wall_s', 'learner_sps', 'total_sps', 'peak_allocated_gib', 'peak_reserved_gib'))
                and row['peak_reserved_gib'] <= 28.0
                and row['wall_s'] > 0 and isinstance(row['collector'], dict)
                and count(row['actions']['full'])
                and all(number(row['actions'][k]) for k in ('play_rate', 'full_wait_rate'))
                and all(row['league'][k] is None or number(row['league'][k])
                        for k in ('normal_score', 'sharp_score'))):
            return False
        # Match trainer._telemetry, allowing roundoff well below a single seat.
        wall = row['wall_s']
        if not (math.isclose(row['learner_sps'], targets['valid_seats']/wall,
                             rel_tol=1e-9, abs_tol=1e-12)
                and math.isclose(row['total_sps'], 2*targets['engine_steps']/wall,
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
    for name in ('eval_metrics.jsonl', 'eval_errors.jsonl'):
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
