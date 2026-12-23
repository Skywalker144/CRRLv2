"""Synchronous single-GPU trainer. Checkpoints resume into fresh paired games."""
from dataclasses import asdict
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
import signal
import shutil
from uuid import uuid4
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import torch

from ..snapshot import capture_source, record_resume
from ..models import ApexActor, ApexConfig, DualLaneCritic
from ..models.registry import A1, build, profile_name, public_parameter_keys
from ..models.export import AUX_KEYS, export_actor
from ..publication import a1_snapshot, observation_from_manifest, publish, check_opponent
from ..provenance import effective_config, fingerprints, identity, lease, reconcile, validate_identity
from . import checkpoint as cp
from .collector import Collector
from .health import Health, opening
from .league import League
from .learner import Learner, host_params, load_params, random_state, restore_random
from .replay import TerminalReplay
from .returns import prepare_targets
from .rng import RNG_VERSION


def _actions(b):
    data = {k: getattr(b, k).cpu().numpy() for k in ('actions', 'accepted', 'action_info', 'hand_cost_u16')}
    # Read f22 (base ID / 256) from the chosen delayed hand token. Transfer
    # one byte per learner, including the second seat of self-play games.
    slot = b.actions[...,0]
    word = 384 + 32*slot.long().clamp(1,4) + 22//2
    bits = b.packed[:,:,:slot.size(2)].gather(-1,word[...,None]).squeeze(-1)
    ids = ((bits << 16).view(torch.float32)*256).to(torch.uint8).cpu().numpy()
    accepted = data['accepted']
    e = accepted.shape[2]
    ids[...,:e] *= accepted[...,0]
    ids[...,e:] *= accepted[...,:ids.shape[2]-e,1]
    data['card_id'] = ids
    # Existing intent metrics retain stale samples. play_by_card counts
    # accepted card submissions only (rejected seats have ID zero).
    data['accepted'] = accepted | b.stale_rejected.cpu().numpy()
    return opening(dict(data, fault=b.faults.cpu().numpy()))


def _rng_host():
    py, np_state, cpu, gpu = random_state()
    return py, np_state, cpu.numpy(), gpu.numpy()


def _restore_rng(state):
    py, np_state, cpu, gpu = state
    restore_random((py, np_state, torch.from_numpy(cpu), torch.from_numpy(gpu)))


def _save(root, learner, league, replay, collector, config, hashes, metrics=None, origin=None):
    col = (collector.state_dict() if collector is not None else
           dict(seed=config['seed'], clocks=[0, 0], rng_version=RNG_VERSION))
    state = dict(learner=learner.state_dict(), league=league.state_dict(), replay=replay.state_dict(),
                 collector=col, random=_rng_host())
    summary = dict(frames=learner.frames, clocks=col, replay_size=len(replay), rng=learner.rng,
                   optimizer_steps={k: opt.t for k, opt in learner.optimizers.items()})
    if origin is not None:
        summary['origin'] = origin
    return cp.save(root, state, update=learner.update_index, hashes=hashes, config=config,
                   summary=summary, metrics=metrics)


def _restore(root, learner, league, replay, config, hashes):
    state, index = cp.load(root, hashes=hashes, config=config, mapped=True)
    learner.load_state_dict(state['learner'])
    league.load_state_dict(state['league'])
    replay.load_state_dict(state['replay'])
    col = state['collector']
    if (col['rng_version'] != RNG_VERSION or col['seed'] != config['seed'] or
            league.update != learner.update_index or index['update'] != learner.update_index or
            league.frames != learner.frames or col['clocks'] != [league.update*config['ticks']//2]*2):
        raise ValueError('Inconsistent checkpoint clocks')
    _restore_rng(state['random'])
    print(json.dumps(dict(event='resumed', restart='new-games', update=league.update,
                          key=index['key'], rejected=index['rejected'], **index['summary'])), flush=True)
    return col['clocks'], index


@contextmanager
def graceful_stop():
    requested = []

    def handle(sig, frame):
        requested.append(sig)

    old = {sig: signal.signal(sig, handle) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield requested
    finally:
        for sig, previous in old.items():
            signal.signal(sig, previous)


def _prune_actors(folder, limit, milestone):
    if not limit:
        return
    archives = sorted((int(p.stem[7:]), p) for p in folder.glob('actor_u*.npz')
                      if p.stem[7:].isdigit())
    for u, path in archives[:-limit]:
        if milestone and u % milestone == 0:
            continue
        path.with_suffix('.json').unlink(missing_ok=True)
        path.unlink(missing_ok=True)


def _export(folder, cfg, actor, update, *, recover=False):
    if not update or not cfg.export_every or update % cfg.export_every:
        return None
    path = folder/'pure_actor'/f'actor_u{update:06d}.npz'
    valid = False
    if recover:
        try:
            restored = ApexActor.from_npz(path)
            valid = restored.update == update and all(
                torch.equal(v.detach().cpu(), restored.p[k]) for k,v in actor.p.items() if k not in AUX_KEYS)
        except (OSError, ValueError, TypeError, KeyError, BadZipFile, EOFError):
            pass
    if not valid:
        export_actor(path, actor, update=update)
    _prune_actors(path.parent, cfg.max_pure_actors, cfg.export_milestone_every)
    return path


def _evaluate(folder, cfg, actor, update, opponent_sha):
    from ..evaluation import frozen_match
    file = folder/'eval_metrics.jsonl'
    previous = file.read_bytes() if file.exists() else b''
    if any(json.loads(line)['update'] == update for line in previous.splitlines()):
        return
    if cfg.export_every and update % cfg.export_every == 0:
        path = folder/'pure_actor'/f'actor_u{update:06d}.npz'
        row = frozen_match(cfg, path, opponent_sha, update)
    else:
        with TemporaryDirectory(dir=folder, prefix='.evaluation-') as temp:
            path = publish(temp, actor, update)
            row = frozen_match(cfg, path, opponent_sha, update)
            row['policies'][0]['name'] = f'{cfg.eval_temperature}@{path.name}'
    cp.atomic(file, previous+cp.canonical(row)+b'\n')
    for result in (row, row.get('heuristic')):
        if result is not None:
            print(json.dumps(dict(event='evaluated', **{k: result[k] for k in
                  ('update', 'anchor', 'seconds', 'opponent_sha256', 'wins', 'draws', 'losses', 'score')
                  if k in result})), flush=True)


def _optional(folder, update, stage, fn, *args):
    state = random_state()
    try:
        fn(*args)
    except Exception as exc:
        error = dict(event='auxiliary_error', update=update, stage=stage,
                     error=type(exc).__name__, message=str(exc)[:2048])
        print(json.dumps(error), flush=True)
        try:
            path = folder/'eval_errors.jsonl'
            previous = path.read_bytes() if path.exists() else b''
            cp.atomic(path, previous+cp.canonical(error)+b'\n')
        except OSError as log_error:
            print(f'Could not persist auxiliary error: {log_error}', flush=True)
    finally:
        restore_random(state)


def _plot(folder):
    from ..plotting import plot_run
    plot_run(folder)


def _telemetry(row, start, learned):
    end = perf_counter()
    row.update(wall_s=end-start, commit_s=end-learned)
    row['learner_sps'] = row['targets']['valid_seats']/row['wall_s']
    row['total_sps'] = 2*row['targets']['engine_steps']/row['wall_s']


def train(cfg, run_dir, *, updates=None, max_hours=None, resume=False, weights=None,
          inject_exploiter=(), shared_init=None, publish_history=False):
    if resume and (weights or inject_exploiter):
        raise ValueError('resume requires an unchanged initialization and opponent pool')
    if updates is None:
        updates = cfg.updates or None
    if max_hours is None:
        max_hours = cfg.max_hours or None
    if max_hours is not None and (max_hours <= 0 or not math.isfinite(max_hours)):
        raise ValueError('Expected a positive finite hour budget')
    if shared_init and weights:
        raise ValueError('Cannot mix shared initialization and weights')
    if updates is not None and updates < 1:
        raise ValueError('Expected positive update count')
    with lease(run_dir) as folder, graceful_stop() as stopping:
        return _train(cfg, folder, updates, resume, weights, inject_exploiter,
                      max_hours, stopping, shared_init, publish_history)


def _league_schedule(league, cfg, frames):
    league.sharp_frac = cfg.sharp_frac if frames >= cfg.sharp_start_frames else 0.
    league.adaptive_decks = cfg.adaptive_decks and frames >= cfg.adaptive_start_frames


def _train(cfg, folder, updates, resume, weights, exploiters, max_hours, stopping,
           shared_init, publish_history):
    hashes = fingerprints(cfg)
    if cfg.eval_every and cfg.eval_opponent:
        opponent = Path(cfg.eval_opponent)
        hashes['eval_npz'] = cp.digest(opponent)
        hashes['eval_manifest'] = cp.digest(opponent.with_suffix('.json'))
        check_opponent(opponent, cfg.observation)
    if shared_init:
        shared, index = cp.load(shared_init, config=dict(profile=profile_name(cfg.profile),
                                seed=cfg.seed), hashes=fingerprints(), mapped=True, verify_only=resume)
        hashes['shared_init'] = index['key']
    if publish_history:
        hashes['publish_history'] = True
    manifest, root = folder/'config.json', folder/'checkpoints'
    if resume:
        if not manifest.exists():
            # The initial checkpoint may have committed just before config.json.
            _, initial = cp.load(root, verify_only=True)
            config = effective_config(cfg, initial['config'])
            if (initial['config'] != config or initial['update'] != 0 or
                    initial['hashes'] != dict(hashes, run_id=initial['hashes']['run_id'])):
                raise ValueError('Missing run manifest')
            cp.atomic(manifest, cp.canonical(dict(config=config, hashes=hashes,
                      origin=initial['summary']['origin'], run_id=initial['hashes']['run_id'])))
        doc = validate_identity(manifest, cfg, hashes)
    else:
        if cp.initial_head(folder) is not None:
            raise FileExistsError('Existing run, use --resume or another run directory')
        if root.exists():
            # Isolate legacy partial writes without deleting unknown files.
            root.rename(folder/f'.checkpoints.orphan-{uuid4().hex}')
        doc = identity(cfg, hashes, weights, exploiters)
    config = doc['config']
    hashes = dict(hashes, run_id=doc['run_id'])
    random.seed(cfg.seed)
    np.random.seed(cfg.seed % 2**32)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    if resume:
        record_resume(folder)
    else:
        capture_source(folder, config_dict=dict(config, updates=updates or 0, max_hours=max_hours or 0.))
    a_seed, c_seed = np.random.SeedSequence(cfg.seed).spawn(2)
    if weights and cfg.observation != A1:
        actor = ApexActor.from_npz(weights, seed=a_seed, **asdict(cfg.observation))
        if actor.cfg != ApexConfig(cfg.profile):
            raise ValueError('weights profile mismatch')
    else:
        actor = build(cfg.profile, seed=a_seed, use_action_prior=cfg.use_action_prior, **asdict(cfg.observation))
        if weights:
            imported = a1_snapshot(weights,actor)
            with torch.no_grad():
                for key in public_parameter_keys(actor):
                    actor.p[key].copy_(imported.model.p[key])
            del imported
    critic = DualLaneCritic(seed=c_seed)
    if shared_init and not resume:
        load_params(actor, shared['actor'])
        load_params(critic, shared['critic'])
        del shared
    if not resume and not cfg.use_action_prior and (weights or shared_init):
        # Shared and imported parameters replace the constructor's initial bias.
        with torch.no_grad():
            actor.p['4_heads/wait_bias'].zero_()
    actor.cuda()
    critic.cuda()
    learner = Learner(actor, critic, **cfg.learner())
    replay = TerminalReplay(seed=cfg.seed)
    league = League(cfg.seed, cfg.envs_per_chip, deck_pool=cfg.pool, deck=cfg.deck,
                    history_every=cfg.snapshot_every, exclude7=cfg.exclude7, exclude8=cfg.exclude8,
                    max_pending_pairs_per_slot=cfg.max_pending_pairs_per_slot,
                    max_pair_age_updates=cfg.max_pair_age_updates, adaptive_min_pairs=cfg.adaptive_min_pairs,
                    matchup_curriculum=cfg.matchup_curriculum, matchup_uniform_frac=cfg.matchup_uniform_frac,
                    matchup_max_share=cfg.matchup_max_share, br_mode=cfg.br_mode,
                    br_target_frac=cfg.br_target_frac, br_history_frac=cfg.br_history_frac,
                    br_self_frac=cfg.br_self_frac, opponent_manifest=cfg.opponent_manifest,
                    exploiter_frac=cfg.exploiter_frac, opponent_sampling=cfg.opponent_sampling)
    clocks = (0, 0)
    health = Health(folder)
    admissions_pending = False
    if resume:
        clocks, index = _restore(root, learner, league, replay, config, hashes)
        health.rows = reconcile(folder, learner.update_index, cp.read_metrics(root, index),
                                run_id=doc['run_id'])
        _export(folder, cfg, actor, learner.update_index, recover=True)
        admissions_pending = bool(league.ingest_manifest(actor))
    else:
        if not cfg.br_mode:
            league.register(host_params(actor), 0)
        for path in exploiters:
            league.register_exploiter(path,actor)
        league.ingest_manifest(actor)
        if cfg.br_mode and not league.pool:
            raise ValueError('BR mode needs --inject-exploiter or an admitted manifest target')
        # The private staging directory is never considered a committed generation.
        stage = folder/'.checkpoints.u0'
        if stage.exists():
            shutil.rmtree(stage)
        _save(stage, learner, league, replay, None, config, hashes, origin=doc['origin'])
        cp.load(stage, hashes=hashes, config=config, verify_only=True)
        stage.rename(root)
        cp._durable(folder)
        cp.atomic(manifest, cp.canonical(doc))
    if publish_history:
        prefix = folder/'policies'/f'actor_u{learner.update_index:06d}.npz'
        if not resume or not prefix.exists() or not prefix.with_suffix('.json').exists():
            publish(folder/'policies', actor, learner.update_index)
        else:
            meta = json.loads(prefix.with_suffix('.json').read_bytes())
            if (cp.digest(prefix) != meta['npz_sha256'] or meta['update'] != learner.update_index
                    or meta['profile'] != actor.cfg.name or observation_from_manifest(meta) != cfg.observation):
                raise ValueError('Published checkpoint policy digest or contract mismatch')
    if resume and learner.update_index:
        u = learner.update_index
        if cfg.eval_every and u % cfg.eval_every == 0:
            _optional(folder, u, 'evaluation', _evaluate, folder, cfg, actor, u, hashes.get('eval_npz'))
        if cfg.auto_plot:
            _optional(folder, u, 'plot', _plot, folder)
    _league_schedule(league, cfg, learner.frames)
    limit = learner.update_index+updates if updates else None
    print(json.dumps(dict(event='ready', run_id=doc['run_id'], config=config,
                          gpu=torch.cuda.get_device_name(), clocks=clocks)), flush=True)
    deadline = perf_counter()+3600*max_hours if max_hours else math.inf
    with Collector(actor, critic, cfg.rollout(), league=league, clocks=clocks) as collector:
        while learner.frames < cfg.total_frames and (limit is None or learner.update_index < limit):
            start = perf_counter()
            _league_schedule(league, cfg, learner.frames)
            batch = collector.collect(think_loops=learner.next_depth()) if learner.thinking else collector.collect()
            collected = perf_counter()
            actions = _actions(batch)
            actor_b, critic_b, targets = prepare_targets(
                batch, replay, seed=np.random.SeedSequence([cfg.seed, learner.update_index, 0x5245]),
                critic_k=cfg.macro_ticks//2, need_aux=learner.need_aux(), fast_data=cfg.fast_data,
                aux_mode=cfg.aux_mode, aux_phase=cfg.aux_phase, spr_ema=learner.spr_ema,
                replay_mix_frac=cfg.replay_mix_frac, gae_lambda_policy=cfg.gae_lambda_policy,
                gae_lambda_value=cfg.gae_lambda_value)
            if cfg.critic_ghost_horizon != 60:
                targets.update(critic_ghost_horizon=cfg.critic_ghost_horizon,
                               PrivCritic='Yes' if cfg.critic_ghost_horizon else 'NoGhost')
            del batch
            torch.cuda.synchronize()
            prepared = perf_counter()
            metrics = learner.update(actor_b, critic_b)
            del actor_b, critic_b
            learned = perf_counter()
            u = learner.update_index
            league.commit(host_params(actor) if u % cfg.snapshot_every == 0 else None, u, learner.frames)
            if cfg.opponent_manifest:
                try:
                    admitted = league.ingest_manifest(actor)
                    admissions_pending |= bool(admitted)
                except (ValueError, KeyError, OSError, BadZipFile) as exc:
                    # A partially published file cannot mutate the live pool.
                    print(json.dumps(dict(event='manifest_rejected', update=u, reason=str(exc))),flush=True)
            alloc, reserve = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
            row = dict(update=u, frames=learner.frames, run_id=doc['run_id'], backend='cuda',
                       profile=cfg.profile, wall_s=learned-start, rollout_s=collected-start,
                       target_s=prepared-collected, update_s=learned-prepared, learn=metrics,
                       targets=targets, actions=actions, collector=collector.metrics,
                       peak_allocated_gib=alloc/2**30, peak_reserved_gib=reserve/2**30,
                       chip_memory=[dict(chip=0, peak_used=alloc, peak_reserved=reserve,
                                         conservative_gib=reserve/2**30)],
                       league=league.metrics(), clocks=collector.state_dict()['clocks'],
                       optimizer_steps={k: opt.t for k, opt in learner.optimizers.items()},
                       checkpoint=None)
            gate = health.preview(row)
            if gate['failures']:
                health.record(row)
                raise RuntimeError(gate['failures'])
            final = bool(stopping or u == limit or learner.frames >= cfg.total_frames
                         or perf_counter() >= deadline)
            evaluate = bool(cfg.eval_every and u % cfg.eval_every == 0)
            snapshot = u % cfg.snapshot_every == 0
            export = cfg.export_every and u % cfg.export_every == 0
            if admissions_pending or final or evaluate or snapshot or export or u % cfg.checkpoint_every == 0:
                admissions_pending = False
                _telemetry(row, start, learned)
                row['checkpoint'] = _save(root, learner, league, replay, collector, config, hashes,
                                          health.prepare(row))
                if publish_history:
                    publish(folder/'policies', actor, u)
                _export(folder, cfg, actor, u)
            _telemetry(row, start, learned)
            record = health.prepare(row)
            if row['checkpoint']:
                cp.write_metrics(root, row['checkpoint']['versions'][0], record)
            health.record(record, prepared=True)
            print(json.dumps(dict(event='committed', update=u, wall=row['wall_s'], learn=metrics,
                                  reserved=row['peak_reserved_gib'], league=row['league'],
                                  replay=len(replay), faults=targets['engine_faults']), allow_nan=False), flush=True)
            if evaluate:
                _optional(folder, u, 'evaluation', _evaluate, folder, cfg, actor, u, hashes.get('eval_npz'))
            if cfg.auto_plot and (snapshot or evaluate or final or row['checkpoint']):
                _optional(folder, u, 'plot', _plot, folder)
            if final or stopping or perf_counter() >= deadline:
                if not row['checkpoint']:
                    _save(root, learner, league, replay, collector, config, hashes, record)
                    if publish_history:
                        publish(folder/'policies', actor, u)
                break
    return dict(update=learner.update_index, frames=learner.frames, rollbacks=learner.rollbacks)
