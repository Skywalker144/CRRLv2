"""Restartable local GPU experiment coordinator. Budgets apply independently to each arm."""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from zipfile import BadZipFile

import numpy as np

from .env.schema import ROOT
from .snapshot import capture_source, record_resume
from .models import DualLaneCritic
from .models.registry import build, profile_name
from .profiles import load_profile, output_dir, read_sections
from .provenance import effective_config, fingerprints, lease, reconcile, validate_identity
from .training import checkpoint as cp
from .training.learner import host_params, load_params
from .publication import ResearchPolicy, observation_from_manifest, policy, public_digest, publish
from .training.trainer import graceful_stop

SCHEMA = dict(experiment=dict(updates=int, max_hours=float, shared_init=bool, gpus=str),
              arms=None, evaluation=dict(config=str, enabled=bool))


def experiment_plan(config, work_dir=None):
    path, sections, origins = read_sections(config, 'exp.cfg', SCHEMA)
    opts = sections['experiment']
    directory = output_dir(path, work_dir, 'exp.cfg')
    updates, hours = opts.get('updates'), opts.get('max_hours')
    if not any((updates, hours)) or any(x is not None and (x<=0 or not math.isfinite(x))
                                        for x in (updates, hours)):
        raise ValueError('Experiment requires a positive updates or max_hours budget')
    raw = opts.get('gpus')
    slots = [None] if raw is None else raw.replace(',', ' ').split()
    if not slots or len(set(slots)) != len(slots) or any(
            s is not None and not re.fullmatch(r'\d+|(?:GPU|MIG)-[\w-]+', s) for s in slots):
        raise ValueError('Expected distinct local CUDA indices or UUIDs')
    shared = opts.get('shared_init', True)
    arms, groups, views = [], {}, []
    manifest = directory/'plan.json'
    previous = {a['name']:a['config'] for a in json.loads(manifest.read_bytes())['arms']} if manifest.exists() else {}
    for name, relative in sections['arms'].items():
        if not re.fullmatch(r'[\w][\w.-]*',name):
            raise ValueError('Invalid arm name')
        profile = (origins['arms', name].parent/relative).resolve()
        cfg = load_profile(profile)
        views.append(cfg.observation)
        key = profile_name(cfg.profile)
        if shared:
            if key in groups and groups[key]['seed'] != cfg.seed:
                raise ValueError('Shared initialization requires matching seeds per model geometry')
            groups[key] = dict(profile=key, seed=cfg.seed)
        arms.append(dict(name=name, config=effective_config(cfg, previous.get(name)), profile=str(profile),
                         group=key if shared else None, run_dir=str(directory/'runs'/name)))
    if not arms:
        raise ValueError('Missing experiment arms')
    ev, evaluation = sections['evaluation'], None
    if ev and ev.get('enabled',True):
        from .autoelo import EVAL_KEYS, EvalSpec, load_evaluation
        from .env.schema import match_protocol
        match_protocol(views)
        if not ev.get('config') or len(arms)<2:
            raise ValueError('AutoElo needs an evaluation config and at least two arms')
        evaluation = load_evaluation(origins['evaluation','config'].parent/ev['config'])
        EvalSpec.resolve(evaluation, arms)
        # Empty overrides have the historical plan representation.
        evaluation = {k:v for k,v in evaluation.items() if k not in EVAL_KEYS or v}
    return dict(profile=str(path), work_dir=str(directory), arms=arms, slots=slots, updates=updates,
                max_hours=hours, shared_init=shared, groups=groups, evaluation=evaluation)


def _initialize(path, group):
    hashes = fingerprints()
    receipt = path/'receipt.json'
    if not cp.exists(path):
        if receipt.exists():
            raise ValueError('Missing committed initialization')
        a, c = np.random.SeedSequence(group['seed']).spawn(2)
        state = dict(actor=host_params(build(group['profile'],seed=a)),
                     critic=host_params(DualLaneCritic(seed=c)))
        cp.save(path, state, update=0, config=group, hashes=hashes, summary={})
    _, info = cp.load(path, config=group, hashes=hashes, verify_only=True)
    doc = dict(group, key=info['key'], sha256=info['data'])
    if receipt.exists() and json.loads(receipt.read_bytes()) != doc:
        raise ValueError('Shared initialization digest mismatch')
    cp.atomic(receipt, cp.canonical(doc))
    return doc


def _published(path, update, profile, expected, observation):
    try:
        loaded = policy(path, 'cpu')
        meta = loaded.manifest
        if type(meta['update']) is not int or meta['update'] != update or meta['profile'] != profile:
            return False
        if observation_from_manifest(meta) != observation:
            return False
        # The deployment loader verifies actor_sha256 against the unexpanded tensors.
        actual = (public_digest(host_params(loaded.model)) if isinstance(loaded, ResearchPolicy)
                  else meta['actor_sha256'])
        return actual == expected
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, BadZipFile):
        return False


def _ensure_policies(folder, cfg, initial, doc, update, current):
    profile = profile_name(cfg.profile)
    if initial:
        state, info = cp.load(folder.parent.parent/'initialization'/profile, mapped=True,
                              config=dict(profile=profile, seed=cfg.seed), hashes=fingerprints())
        if info['key'] != initial['key'] or info['data'] != initial['sha256']:
            raise ValueError('Shared initialization digest mismatch')
        start = state['actor']
        if not cfg.use_action_prior:
            start = {**start, '4_heads/wait_bias': np.zeros_like(start['4_heads/wait_bias'])}
    elif update == 0:
        start = current
    elif doc['origin']['weights']:
        raise ValueError('Missing original arm weights for u0')
    else:
        seed = np.random.SeedSequence(cfg.seed).spawn(2)[0]
        start = host_params(build(profile, seed=seed, use_action_prior=cfg.use_action_prior))

    if update == 0 and initial and public_digest(start) != public_digest(current):
        raise ValueError('Initial arm checkpoint differs from shared initialization')
    for u, params in {0: start, update: current}.items():
        path = folder/'policies'/f'actor_u{u:06d}.npz'
        expected = public_digest(params)
        if _published(path, u, profile, expected, cfg.observation):
            continue
        actor = build(profile, **asdict(cfg.observation))
        if hasattr(actor,'think_loops_eval'):
            actor.think_loops_eval = cfg.think_loops_eval
        if cfg.aux_mode != 'legacy' and any(k.startswith(('aux_wm/','aux_belief_v2/')) for k in params):
            from .models.world_model import install
            install(actor,cfg.aux_mode,cfg.seed)
        load_params(actor, params)
        publish(path.parent, actor, u)
        if not _published(path, u, profile, expected, cfg.observation):
            raise ValueError(f'Failed to restore policy {path}')


def _progress(arm, initial):
    with lease(arm['run_dir']) as folder:
        return _locked_progress(folder, arm, initial)


def _locked_progress(folder, arm, initial):
    if not (folder/'config.json').exists():
        head = cp.initial_head(folder)
        if head is None:
            return None, 0., 0
        # The trainer recovers the manifest if u0 was already published.
        if head['update'] != 0:
            raise ValueError('Missing arm manifest')
        if head['config'] != arm['config']:
            cfg = load_profile(arm['profile'])
            if any(effective_config(cfg, c) != c for c in (head['config'], arm['config'])):
                raise ValueError('Missing arm manifest')
        return 0, 0., 0
    cfg = load_profile(arm['profile'])
    if effective_config(cfg, arm['config']) != arm['config']:
        raise ValueError('Arm configuration drift')
    hashes = dict(fingerprints(cfg), publish_history=True)
    if initial:
        hashes['shared_init'] = initial['key']
    if cfg.eval_every and cfg.eval_opponent:
        path = Path(cfg.eval_opponent)
        hashes.update(eval_npz=cp.digest(path), eval_manifest=cp.digest(path.with_suffix('.json')))
    doc = validate_identity(folder/'config.json',cfg,hashes)
    state, meta = cp.load(folder/'checkpoints', config=doc['config'],
                          hashes=dict(hashes,run_id=doc['run_id']), mapped=True)
    u = meta['update']
    reconcile(folder, u, cp.read_metrics(folder/'checkpoints', meta), run_id=doc['run_id'])
    _ensure_policies(folder, cfg, initial, doc, u, state['learner']['actor']['p'])
    if u == 0:
        return 0, 0., 0
    elapsed = 0.
    with (folder/'metrics.jsonl').open() as f:
        for line in f:
            if not line.endswith('\n'):
                break
            r=json.loads(line)
            if r['update']<=u:
                elapsed += r['wall_s']
    return u, elapsed, meta['summary']['frames']


def _remaining(arm, plan, initial):
    u, elapsed, frames = _progress(arm,initial)
    todo = []
    for key, used in [('updates',u or 0),('max_hours',elapsed/3600)]:
        if plan[key] is not None:
            if used >= plan[key]:
                return None
            todo.extend(['--'+key.replace('_','-'),str(plan[key]-used)])
    if frames>=arm['config']['total_frames']:
        return None
    if u is not None:
        todo.append('--resume')
    return todo


def run_experiment(plan):
    folder = Path(plan['work_dir'])
    with lease(folder), graceful_stop() as stopping:
        manifest = folder/'plan.json'
        if manifest.exists() and json.loads(manifest.read_bytes()) != plan:
            raise ValueError('Experiment plan differs from existing plan')
        if manifest.exists() and (folder/'provenance/source_manifest.json').exists():
            record_resume(folder)
        else:
            capture_source(folder, config_dict=plan)
        cp.atomic(manifest, cp.canonical(plan))
        init = folder/'initialization'
        receipts = {k:_initialize(init/k, v) for k,v in plan['groups'].items()}
        status, queue, running = {}, [], {}
        for arm in plan['arms']:
            todo = _remaining(arm, plan, receipts.get(arm['group']))
            status[arm['name']] = dict(status='complete' if todo is None else 'pending',
                                      initialization=receipts.get(arm['group']))
            if todo is not None:
                queue.append((arm,todo))
        def record():
            cp.atomic(folder/'status.json',cp.canonical(status))
        (folder/'logs').mkdir(exist_ok=True)
        record()
        try:
            while (queue or running) and not stopping:
                for slot,gpu in enumerate(plan['slots']):
                    if slot in running:
                        arm, proc = running[slot]
                        if proc.poll() is None:
                            continue
                        del running[slot]
                        row = status[arm['name']]
                        row.update(returncode=proc.returncode)
                        if proc.returncode:
                            row.update(status='failed')
                            raise RuntimeError(f"Arm {arm['name']} failed, inspect {row['log']}")
                        remaining = _remaining(arm,plan,receipts.get(arm['group']))
                        if remaining is None:
                            row.update(status='complete')
                        else:
                            queue.append((arm,remaining))
                    if queue:
                        arm, todo = queue.pop(0)
                        env = os.environ.copy()
                        if gpu is not None:
                            env['CUDA_VISIBLE_DEVICES']=gpu
                        log = folder/'logs'/(arm['name']+'.log')
                        command = ['bash','scripts/run.sh','run','--config',arm['profile'],
                                   '--run-dir',arm['run_dir'],'--publish-history',*todo]
                        if arm['group']:
                            command.extend(['--shared-init',str(init/arm['group'])])
                        with log.open('ab') as f:
                            proc=subprocess.Popen(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                                  env=env, start_new_session=True)
                        running[slot]=(arm,proc)
                        status[arm['name']].update(status='running',pid=proc.pid,gpu=gpu,log=str(log))
                        print(f"Starting {arm['name']} on slot {slot}",flush=True)
                        record()
                if running:
                    time.sleep(.25)
        finally:
            for _, proc in running.values():
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
            for arm, proc in running.values():
                status[arm['name']].update(status='interrupted',returncode=proc.wait())
            record()
        if stopping:
            return dict(interrupted=True,arms=status)
        if plan['evaluation']:
            from .autoelo import run_autoelo
            previous = os.environ.get('CUDA_VISIBLE_DEVICES')
            try:
                if plan['slots'][0] is not None:
                    os.environ['CUDA_VISIBLE_DEVICES'] = plan['slots'][0]
                run_autoelo(folder, plan=plan, stopping=stopping)
                if stopping:
                    return dict(interrupted=True, arms=status)
            finally:
                if previous is None:
                    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
                else:
                    os.environ['CUDA_VISIBLE_DEVICES'] = previous
        return dict(arms=status, work_dir=str(folder), autoelo=bool(plan['evaluation']))
