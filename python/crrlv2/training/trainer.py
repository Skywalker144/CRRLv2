"""Synchronous single-GPU training with rollout-boundary live game recovery."""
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

import numpy as np
import torch

from ..snapshot import capture_source, record_resume
from ..models import DualLaneCritic
from ..models.registry import build, profile_name, public_parameter_keys, parameter_map
from ..publication import a1_snapshot, observation_from_manifest, publish, check_opponent
from ..provenance import fingerprints, identity, lease, manifest_config, reconcile, validate_identity
from . import checkpoint as cp
from . import device_plan as devices
from .collector import Collector
from .health import Health, opening
from .league import League
from .learner import Learner, host_params, load_params, random_state, restore_random
from .replay import TerminalReplay
from .returns import prepare_targets
from .rng import RNG_VERSION


def _click_audit(b):
    """Post-rollout only. Adjacent decisions of one bank are two rows apart."""
    packed = b.packed[:, :, :b.actions.size(2)]
    raw = packed[..., 176]
    valid = b.learner_valid
    removed = (raw ^ b.action_flags) & 15
    masked = valid & (removed != 0)
    forced = masked & ((b.action_flags & 63) == 0)
    # For a click blocked at t we can audit the first attempt at t-2 and
    # the actual pre-submit view of t only once it is delivered at t+2.
    # Exclude truncated windows and episode boundaries from the denominator.
    prev_stale = b.stale_rejected
    prev_stale = torch.cat((prev_stale[..., 0], prev_stale[..., :b.actions.size(2)-prev_stale.size(2), 1]), -1)
    checked = (masked[:, 2:-2] & valid[:, :-4] & valid[:, 4:]
               & ~b.reset_before[:, 2:-2] & ~b.reset_before[:, 4:])
    rejected = checked & prev_stale[:, :-4]
    slot = b.prev_actions[:, 2:-2, :, 0].long().clamp(1, 4)
    identity = packed[:, 4:, :, :5].gather(-1, slot[..., None]).squeeze(-1) & 65535
    retry = ((raw[:, 4:] & removed[:, 2:-2]) != 0) & (identity == b.prev_actions[:, 2:-2, :, 2])
    names = ('masked', 'forced_wait', 'checked', 'previous_rejected', 'retry_available')
    counts = torch.stack([x.sum() for x in (masked, forced, checked, rejected, checked & retry)])
    return dict(zip(names, counts.tolist()))


def _actions(b):
    data = {k: getattr(b, k).cpu().numpy() for k in ('actions', 'accepted', 'action_info', 'hand_cost_u16')}
    # Delayed hand f22 is base ID / 256. Count legal opportunities separately
    # from sampled intents and actual successful submissions.
    packed = b.packed[:, :, :b.actions.size(2)]
    ids = ((packed[..., 427:555:32] << 16).view(torch.float32)*256).to(torch.uint8)
    data['hand_ids'] = ids.masked_fill((packed[...,1:5]&65536)==0,0).cpu().numpy()
    data['previous_slots'] = b.prev_actions[...,0].cpu().numpy()
    data['stale'] = b.stale_rejected.cpu().numpy()
    data['accepted'] = data['accepted'] | data['stale']
    result = opening(dict(data, fault=b.faults.cpu().numpy()), batch=b)
    result['click_feedback'] = _click_audit(b)
    return result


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
    summary = dict(frames=learner.frames, clocks={k: v for k, v in col.items() if k != 'banks'},
                   replay_size=len(replay), rng=learner.rng,
                   optimizer_steps={k: opt.t for k, opt in learner.optimizers.items()})
    if origin is not None:
        summary['origin'] = origin
    return cp.save(root, state, update=learner.update_index, hashes=hashes, config=config,
                   summary=summary, metrics=metrics)


def _restore(root, learner, league, replay, config, hashes):
    state, index = cp.load(root, hashes=hashes, config=config, mapped=True)
    col = state['collector']
    if index['update'] and (index.get('restart') != 'live-games' or not col.get('banks')):
        raise ValueError('Checkpoint lacks live games. Cannot resume without resetting the matches.')
    learner.load_state_dict(state['learner'])
    league.load_state_dict(state['league'])
    replay.load_state_dict(state['replay'])
    if (col['rng_version'] != RNG_VERSION or col['seed'] != config['seed'] or
            league.update != learner.update_index or index['update'] != learner.update_index or
            league.frames != learner.frames or col['clocks'] != [league.update*config['rollout_steps_per_env']]*2):
        raise ValueError('Inconsistent checkpoint clocks')
    _restore_rng(state['random'])
    return col, index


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


def _policy_weights(actor):
    """Frozen opponents play from the policy, never the training heads."""
    public = public_parameter_keys(actor)
    return {k: v.detach().cpu().numpy() for k, v in parameter_map(actor).items() if k in public}


def shared_actor_weights(actor, public):
    """Share the exact public tree except the arm's own initial WAIT bias."""
    if public.keys() != public_parameter_keys(actor):
        raise ValueError('Invalid shared policy layout')
    own = host_params(actor)
    keep = {k: own[k] for k in ('readout.wait_bias', 'readout.wait.bias', '4_heads/wait_bias') if k in own}
    return {**own, **public, **keep}


def _evaluate(folder, cfg, actor, update, opponent_sha, ladder_id=None):
    from ..evaluation import frozen_match
    file = folder/'eval_metrics.jsonl'
    rows = [json.loads(line) for line in file.read_bytes().splitlines()] if file.exists() else []
    row = next((r for r in rows if r['update']==update), None)
    if row is not None and (not cfg.elo_ladder or 'global_elo' in row):
        return

    def persist():
        cp.atomic(file,b''.join(cp.canonical(r)+b'\n' for r in rows))

    if cfg.elo_ladder:
        from ..global_elo import measure
        # Retain exactly the published eval policies for subsequent nearest-neighbor edges.
        path = publish(folder/'elo'/'policies',actor,update)
        if row is None:
            row = frozen_match(cfg,path,opponent_sha,update)
            rows.append(row)
            persist()  # A failed Elo edge must not discard a completed bot match.
        if cp.digest(path) != row['actor_sha256']:
            raise ValueError('Evaluation actor drift on retry')
        elo = measure(cfg,folder,path,update,rows,ladder_id)
        row['global_elo'] = elo
        row['total_seconds'] = row.get('total_seconds',row['seconds']) + elo['seconds']
        persist()
        print(json.dumps(dict(event='global_elo',update=update,**{k: elo[k] for k in
              ('rating', 'ci95', 'pairs', 'seconds', 'ladder_id') if k in elo})), flush=True)
    else:
        with TemporaryDirectory(dir=folder,prefix='.evaluation-') as temp:
            path = publish(temp,actor,update)
            row = frozen_match(cfg,path,opponent_sha,update)
            row['policies'][0]['name'] = f'{cfg.eval_temperature}@{path.name}'
        rows.append(row)
        persist()
    for result in (row, row.get('heuristic')):
        if result is not None:
            print(json.dumps(dict(event='evaluated', **{k: result[k] for k in
                  ('update', 'anchor', 'seconds', 'opponent_sha256', 'wins', 'draws', 'losses', 'score')
                  if k in result})), flush=True)


def _probe(folder, cfg, actor, critic, update):
    from ..monitoring import fixed_probe
    path = folder/'probe_metrics.jsonl'
    raw = path.read_bytes() if path.exists() else b''
    rows = [json.loads(line) for line in raw.splitlines()]
    if any(r['update']==update for r in rows):
        return
    report = fixed_probe(cfg, actor, critic)
    if rows and rows[0]['trajectory_sha256'] != report['trajectory_sha256']:
        raise ValueError('Fixed probe trajectory changed')
    cp.atomic(path, raw+cp.canonical(dict(update=update,**report))+b'\n')
    print(json.dumps(dict(event='probe',update=update,seconds=report['seconds'],
                          trajectory=report['trajectory_sha256'])),flush=True)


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
    row['training_frames_per_second'] = row['targets']['valid_seats']/row['wall_s']
    row['free_decisions_per_second'] = row['actions']['free']/row['wall_s']
    row['all_player_decisions_per_second'] = 2*row['targets']['engine_steps']/row['wall_s']


def train(cfg, run_dir, *, updates=None, max_hours=None, resume=False, weights=None,
          shared_init=None, publish_history=True, device_plan=None, equivalent_hours=None):
    if resume and weights:
        raise ValueError('resume requires an unchanged initialization')
    if updates is None:
        updates = cfg.updates or None
    if max_hours is None:
        max_hours = cfg.max_hours or None
    elif resume and max_hours == 0:
        max_hours = None
    if max_hours is not None and (max_hours <= 0 or not math.isfinite(max_hours)):
        raise ValueError('Expected a positive finite hour budget')
    if shared_init and weights:
        raise ValueError('Cannot mix shared initialization and weights')
    if updates is not None and updates < 1:
        raise ValueError('Expected positive update count')
    if equivalent_hours is not None and (not math.isfinite(equivalent_hours) or equivalent_hours <= 0):
        raise ValueError('Expected a positive finite equivalent hour budget')
    with lease(run_dir) as folder, graceful_stop() as stopping:
        return _train(cfg, folder, updates, resume, weights,
                      max_hours, stopping, shared_init, publish_history, device_plan, equivalent_hours)


def _train(cfg, folder, updates, resume, weights, max_hours, stopping,
           shared_init, publish_history, device_plan=None, equivalent_hours=None):
    hashes = fingerprints(cfg)
    runtime = cfg
    if device_plan is not None:
        hashes['device_plan'], runtime = devices.resolve(cfg, device_plan, torch.cuda.get_device_name())
    budget = math.inf if equivalent_hours is None else equivalent_hours * 3600
    if equivalent_hours and not runtime.equivalent_5090_factor and '5090' not in torch.cuda.get_device_name():
        raise ValueError('Equivalent hours require a calibrated training device')
    if cfg.eval_every and cfg.eval_opponent:
        opponent = Path(cfg.eval_opponent)
        hashes['eval_npz'] = cp.digest(opponent)
        hashes['eval_manifest'] = cp.digest(opponent.with_suffix('.json'))
        check_opponent(opponent, cfg.observation, cfg.profile)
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
            config = manifest_config(cfg)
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
            # Isolate partial writes without deleting unknown files.
            root.rename(folder/f'.checkpoints.orphan-{uuid4().hex}')
        doc = identity(cfg, hashes, weights)
    config = doc['config']
    hashes = dict(hashes, run_id=doc['run_id'])
    # Identity and checkpoint metadata bind the base config plus the entire
    # device plan on both hosts. Runtime settings never rewrite either one.
    cfg = runtime
    random.seed(cfg.seed)
    np.random.seed(cfg.seed % 2**32)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    if not resume:
        capture_source(folder, config_dict=dict(config, updates=updates or 0, max_hours=max_hours or 0.))
    a_seed, c_seed = np.random.SeedSequence(cfg.seed).spawn(2)
    actor = build(cfg.profile, seed=a_seed, wait_bias_init=cfg.wait_bias_init,
                  observation=cfg.observation, enabled_aux=cfg.enabled_aux, idm=bool(cfg.idm_weight),
                  dynamics=cfg.predict_dynamics)
    critic = DualLaneCritic(seed=c_seed)
    if weights:
        imported = a1_snapshot(weights, actor)
        with torch.no_grad():
            current, source = parameter_map(actor), parameter_map(imported.model)
            for key in public_parameter_keys(actor):
                current[key].copy_(source[key])
        del imported
    if shared_init and not resume:
        # Shared random policy and Critic. Each arm keeps its own optional heads and wait bias.
        load_params(actor, shared_actor_weights(actor, shared['actor']))
        load_params(critic, shared['critic'])
        del shared
    actor.cuda()
    critic.cuda()
    learner = Learner(actor, critic, **cfg.learner())
    replay = TerminalReplay(cfg.replay_capacity, stride=cfg.replay_stride, seed=cfg.seed)
    league = League(cfg.seed, cfg.envs_per_chip, deck_pool=cfg.pool, deck=cfg.deck,
                    history_every=cfg.snapshot_every, exclude7=cfg.exclude7, exclude8=cfg.exclude8,
                    self_play_frac=cfg.self_play_frac, pfsp_prior_pairs=cfg.pfsp_prior_pairs,
                    pfsp_score_decay=cfg.pfsp_score_decay, pfsp_matchup_decay=cfg.pfsp_matchup_decay,
                    pfsp_reuse_pairs=cfg.pfsp_reuse_pairs, history_limit=cfg.history_limit,
                    milestone_limit=cfg.milestone_limit, milestone_every_updates=cfg.milestone_every_updates,
                    max_pending_pairs_per_queue=cfg.max_pending_pairs_per_queue,
                    pair_by_slot=cfg.pair_by_slot,
                    max_pair_age_updates=cfg.max_pair_age_updates)
    col = dict(clocks=[0, 0])
    health = Health(folder)
    if resume:
        col, index = _restore(root, learner, league, replay, config, hashes)
        record_resume(folder)
        health.rows = reconcile(folder, learner.update_index, cp.read_metrics(root, index),
                                run_id=doc['run_id'])
    else:
        league.register(_policy_weights(actor), 0)
        # The private staging directory is never considered a committed generation.
        stage = folder/'.checkpoints.u0'
        if stage.exists():
            shutil.rmtree(stage)
        _save(stage, learner, league, replay, None, config, hashes, origin=doc['origin'])
        cp.load(stage, hashes=hashes, config=config, verify_only=True)
        stage.rename(root)
        cp._durable(folder)
        cp.atomic(manifest, cp.canonical(doc))
    if cfg.eval_every and cfg.elo_ladder == 'joint':
        origin = folder/'elo'/'policies'/'actor_u000000.npz'
        if learner.update_index == 0:
            publish(origin.parent, actor, 0)
        elif not origin.exists() or not origin.with_suffix('.json').exists():
            raise ValueError('Missing joint Elo origin for resume')
    if publish_history:
        prefix = folder/'policies'/f'actor_u{learner.update_index:06d}.npz'
        if not resume or not prefix.exists() or not prefix.with_suffix('.json').exists():
            publish(folder/'policies', actor, learner.update_index)
        else:
            meta = json.loads(prefix.with_suffix('.json').read_bytes())
            if (cp.digest(prefix) != meta['npz_sha256'] or meta['update'] != learner.update_index
                    or meta['profile'] != profile_name(actor) or observation_from_manifest(meta) != cfg.observation):
                raise ValueError('Published checkpoint policy digest or contract mismatch')
    if resume and learner.update_index:
        u = learner.update_index
        retry_elo = cfg.elo_ladder and (folder/'elo'/'policies'/f'actor_u{u:06d}.npz').exists()
        if cfg.eval_every and (u % cfg.eval_every == 0 or retry_elo):
            _optional(folder, u, 'evaluation', _evaluate, folder, cfg, actor, u, hashes.get('eval_npz'), hashes.get('elo_ladder'))
            if cfg.probe_games and u % cfg.eval_every == 0:
                _optional(folder, u, 'probe', _probe, folder, cfg, actor, critic, u)
        if cfg.auto_plot:
            _optional(folder, u, 'plot', _plot, folder)
    equivalent = (devices.elapsed_seconds(folder, learner.update_index, doc['run_id'])
                  if equivalent_hours is not None else 0.)
    if equivalent >= budget:
        return dict(update=learner.update_index, frames=learner.frames, rollbacks=learner.rollbacks)
    limit = learner.update_index+updates if updates else None
    deadline = perf_counter()+3600*max_hours if max_hours else math.inf
    with Collector(actor, critic, cfg.rollout(), league=league, clocks=col['clocks'],
                   banks=col.get('banks')) as collector:
        del col
        if resume:
            print(json.dumps(dict(event='resumed', restart=index['restart'], update=league.update,
                                  key=index['key'], rejected=index['rejected'], **index['summary'])), flush=True)
        print(json.dumps(dict(event='ready', run_id=doc['run_id'], config=config,
                              gpu=torch.cuda.get_device_name(), clocks=collector.clocks)), flush=True)
        while learner.frames < cfg.total_frames and (limit is None or learner.update_index < limit):
            start = perf_counter()
            batch = collector.collect()
            collected = perf_counter()
            actions = _actions(batch)
            actor_b, critic_b, targets = prepare_targets(
                batch, replay, seed=np.random.SeedSequence([cfg.seed, learner.update_index, 0x5245]),
                **cfg.targets())
            del batch
            torch.cuda.synchronize()
            prepared = perf_counter()
            metrics = learner.update(actor_b, critic_b)
            del actor_b, critic_b
            learned = perf_counter()
            u = learner.update_index
            league.commit(_policy_weights(actor) if u % cfg.snapshot_every == 0 else None, u, learner.frames)
            alloc, reserve = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
            row = dict(update=u, frames=learner.frames, run_id=doc['run_id'], backend='cuda',
                       profile=cfg.profile, wall_s=learned-start, rollout_s=collected-start,
                       target_s=prepared-collected, update_s=learned-prepared, learn=metrics,
                       targets=targets, actions=actions, collector=collector.metrics,
                       peak_allocated_gib=alloc/2**30, peak_reserved_gib=reserve/2**30,
                       chip_memory=[dict(chip=0, peak_used=alloc, peak_reserved=reserve,
                                         conservative_gib=reserve/2**30)],
                       league=league.metrics(), clocks=collector.clock_state()['clocks'],
                       optimizer_steps={k: opt.t for k, opt in learner.optimizers.items()},
                       checkpoint=None)
            row['actions']['wasted_elixir_per_minute'] = (
                collector.metrics['wasted_elixir'] * 240 / max(targets['valid_seats'], 1))
            factor = cfg.equivalent_5090_factor or (1. if '5090' in collector.metrics['gpu'] else None)
            if factor:
                row['equivalent_5090_factor'] = factor
                if equivalent_hours is not None:
                    equivalent += factor * (learned - start)
                    row['equivalent_train_s'] = equivalent
            if device_plan is not None:
                row['device_settings'] = hashes['device_plan'][collector.metrics['gpu']]
            gate = health.preview(row)
            if gate['failures']:
                health.record(row)
                raise RuntimeError(gate['failures'])
            final = bool(stopping or u == limit or equivalent >= budget or learner.frames >= cfg.total_frames
                         or perf_counter() >= deadline)
            # A wall-clock budget rarely lands on an evaluation boundary.
            evaluate = bool(cfg.eval_every and (u % cfg.eval_every == 0 or
                                                 (cfg.elo_ladder and final and not stopping)))
            snapshot = u % cfg.snapshot_every == 0
            if final or evaluate or snapshot or u % cfg.checkpoint_every == 0:
                _telemetry(row, start, learned)
                row['checkpoint'] = _save(root, learner, league, replay, collector, config, hashes,
                                          health.prepare(row))
                if publish_history:
                    publish(folder/'policies', actor, u)
            _telemetry(row, start, learned)
            record = health.prepare(row)
            if row['checkpoint']:
                cp.write_metrics(root, row['checkpoint']['versions'][0], record)
            health.record(record, prepared=True)
            print(json.dumps(dict(event='committed', update=u, wall=row['wall_s'], learn=metrics,
                                  reserved=row['peak_reserved_gib'], league=row['league'],
                                  replay=len(replay), faults=targets['engine_faults']), allow_nan=False), flush=True)
            if evaluate:
                _optional(folder, u, 'evaluation', _evaluate, folder, cfg, actor, u, hashes.get('eval_npz'), hashes.get('elo_ladder'))
                if cfg.probe_games and u % cfg.eval_every == 0:
                    _optional(folder, u, 'probe', _probe, folder, cfg, actor, critic, u)
            if cfg.auto_plot and (snapshot or evaluate or final or row['checkpoint']):
                _optional(folder, u, 'plot', _plot, folder)
            if final or stopping or perf_counter() >= deadline:
                if not row['checkpoint']:
                    _save(root, learner, league, replay, collector, config, hashes, record)
                    if publish_history:
                        publish(folder/'policies', actor, u)
                break
    return dict(update=learner.update_index, frames=learner.frames, rollbacks=learner.rollbacks)
