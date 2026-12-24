"""Long-run storage limits, recovery boundaries and failure isolation."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2 import autoelo, evaluation, experiment
from crrlv2.env.schema import ACTOR, ROOT
from crrlv2.profiles import load_profile
from crrlv2.provenance import reconcile
from crrlv2.training import checkpoint as cp, trainer
from crrlv2.training.league import League
from crrlv2.training.health import analyze


@pytest.fixture
def folder():
    base = ROOT/'data/tmp'
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base) as tmp:
        yield Path(tmp)


def read_rows(file):
    return [json.loads(line) for line in file.read_bytes().splitlines()]


@pytest.mark.parametrize('failure',['pointer','both','absent','pool_data','pool_index'])
def test_checkpoint_redundancy(folder, failure):
    league = League(3,4)
    league.register({'x': np.arange(10,dtype=np.float32)})
    for u in range(3):
        cp.save(folder,dict(league=league.state_dict(),u=u),update=u,hashes={},config={},summary={})
    primary = folder/'latest.json'
    backup = folder/'latest.prev.json'
    blob = next((folder/'pool').glob('*.bin'))
    assert blob.stat().st_ino != (folder/'pool_backup'/blob.name).stat().st_ino
    if failure in ('pointer','both'):
        primary.write_bytes(b'{')
        if failure=='both':
            backup.write_bytes(b'garbage')
    elif failure=='absent':
        primary.unlink()
        backup.unlink()
    else:
        (blob if failure=='pool_data' else blob.with_suffix('.json')).write_bytes(b'bad')
    state, head = cp.load(folder,mapped=True)
    assert head['update']==state['u']==(1 if failure=='pointer' else 2)
    np.testing.assert_array_equal(state['league']['snapshots'][0]['actor']['x'], np.arange(10))
    # A successful read must be followed by a working commit and GC.
    cp.save(folder,dict(state,u=3),update=3,hashes={},config={},summary={})
    assert cp.load(folder)[1]['update']==3
    assert cp.digest(blob)==blob.stem
    assert len(list(folder.glob('*.bin'))) <= 2


@pytest.mark.parametrize('tail',[b'',b'{"update":2}',b'{"upda',b'{"update":2}\n{"update":3}\n'])
def test_commit_log_repair(folder,tail):
    path = folder/'train.jsonl'
    path.write_bytes(b'{"update":1}\n'+tail)
    (folder/'metrics.jsonl').write_bytes(b'{"update":1}')
    reconcile(folder,2,dict(update=2))
    for name in ('metrics.jsonl','train.jsonl'):
        f=folder/name
        with f.open('ab') as stream:
            stream.write(b'{"update":3}\n')
        assert [r['update'] for r in read_rows(f)]==[1,2,3]
    assert json.loads((folder/'health.json').read_bytes()) == dict(update=2)
    assert bool(list(folder.glob('*.orphan-*'))) == (tail in (b'{"upda',b'{"update":2}\n{"update":3}\n'))


@pytest.fixture
def tiny():
    old = torch.are_deterministic_algorithms_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    state = trainer.random_state()
    try:
        yield replace(load_profile(ROOT/'configs/smoke'),rollout_steps_per_env=2,ppo_minibatches=2,critic_minibatches=4,bptt_steps=2,cuda_graphs=False,
                      checkpoint_every=50,snapshot_every=50)
    finally:
        trainer.restore_random(state)
        torch.use_deterministic_algorithms(old)
        torch.utils.deterministic.fill_uninitialized_memory = fill
        torch.set_num_threads(threads)


def test_crash_before_u1_and_experiment_resume(folder,tiny,monkeypatch):
    tiny = replace(tiny, rollout_steps_per_env=24, ppo_minibatches=12,critic_minibatches=24,bptt_steps=4,cuda_graphs=True)
    cfg = folder/'run.cfg'
    cfg.write_text(f'@include "{ROOT}/configs/smoke/run.cfg"\n'
                   '[run]\ncheckpoint_every=50\n[league]\nsnapshot_every=50\n')
    assert tiny == load_profile(cfg)
    run = folder/'restart'
    arm = dict(profile=cfg,config=asdict(tiny),run_dir=run)
    plan = dict(updates=1,max_hours=None)
    assert '--resume' not in experiment._remaining(arm,plan,None)

    def crash(self):
        raise RuntimeError('before first rollout')

    with monkeypatch.context() as m:
        m.setattr(trainer.Collector,'collect',crash)
        with pytest.raises(RuntimeError,match='before first'):
            trainer.train(tiny,run,updates=1,publish_history=True)
    state, meta = cp.load(run/'checkpoints',mapped=True)
    assert meta['update']==0 and state['collector']['clocks']==[0,0]
    assert state['league']['next_pair_id']==1 and not state['replay']['data']
    assert set(meta['summary']['optimizer_steps'].values())=={0}
    assert '--resume' in experiment._remaining(arm,plan,None)
    (run/'config.json').unlink()
    assert '--resume' in experiment._remaining(arm,plan,None)
    trainer.train(tiny,run,updates=1,resume=True,publish_history=True)
    trainer.train(tiny,folder/'fresh',updates=1,publish_history=True)
    heads = [cp.load(p/'checkpoints',verify_only=True)[1] for p in (run,folder/'fresh')]
    assert heads[0]==heads[1] and heads[0]['update']==1
    assert heads[0]['summary']['optimizer_steps']['ppo'] > 0
    print('u0 restart identical',heads[0]['key'])
    assert experiment._remaining(arm,plan,None) is None


def test_auxiliary_errors_do_not_block_train_or_resume(folder,tiny,monkeypatch):
    cfg = replace(tiny,eval_every=1,auto_plot=True)
    def fail(*args):
        torch.rand(2,device='cuda')
        raise RuntimeError('injected failure')
    monkeypatch.setattr(evaluation,'frozen_match',fail)
    monkeypatch.setattr(trainer,'_plot',fail)
    trainer.train(cfg,folder,updates=2)
    trainer.train(cfg,folder,updates=1,resume=True)
    assert cp.load(folder/'checkpoints',verify_only=True)[1]['update']==3
    assert [r['update'] for r in read_rows(folder/'metrics.jsonl')]==[1,2,3]
    errors=read_rows(folder/'eval_errors.jsonl')
    assert {(r['update'],r['stage']) for r in errors}=={
        (u,s) for u in (1,2,3) for s in ('evaluation','plot')}
    assert all('injected failure' in e['message'] for e in errors)
    assert not (folder/'eval_metrics.jsonl').exists()
    assert (folder/'policies/actor_u000003.npz').exists()


@pytest.mark.parametrize('point', ['mkdir', 'pool', 'state', 'latest'])
def test_interrupted_first_commit(folder, tiny, monkeypatch, point):
    root, stage = folder/'checkpoints', folder/'.checkpoints.u0'
    original = cp.atomic

    def interrupt(*args, **kw):
        assert stage.is_dir() and not root.exists()
        if point == 'pool':
            (stage/'pool').mkdir(exist_ok=True)
            (stage/'pool/partial').write_bytes(b'partial')
        if point == 'state':
            args[0].f.write(b'partial')
        if point == 'latest' and args[0].name != 'latest.json':
            return original(*args, **kw)
        raise OSError('interrupted u0')

    target, attr = dict(mkdir=(cp, '_split'), pool=(cp, '_pool_put'),
                        state=(cp._Writer, 'encode'), latest=(cp, 'atomic'))[point]
    with monkeypatch.context() as m:
        m.setattr(target, attr, interrupt)
        with pytest.raises(OSError, match='interrupted u0'):
            trainer.train(tiny, folder, updates=1)
    assert not root.exists() and not (folder/'config.json').exists()
    arm = dict(run_dir=folder, config=asdict(tiny))
    assert experiment._remaining(arm, dict(updates=1, max_hours=None), None) == ['--updates','1']
    trainer.train(tiny, folder, updates=1)
    assert not stage.exists() and cp.load(root, verify_only=True)[1]['update'] == 1
    assert len(json.loads((root/'latest.json').read_bytes())['versions']) == 2
    with pytest.raises(FileExistsError, match='--resume'):
        trainer.train(tiny, folder, updates=1)


def test_partial_u0(folder, tiny):
    root = folder/'checkpoints'
    (root/'pool').mkdir(parents=True)
    (root/'pool/incomplete').write_bytes(b'partial')
    (root/('a'*64+'.json')).write_bytes(b'{')
    (folder/'metrics.jsonl').touch()
    arm = dict(run_dir=folder, config=asdict(tiny))
    assert experiment._progress(arm, None)[0] is None
    trainer.train(tiny, folder, updates=1)
    assert cp.load(root, verify_only=True)[1]['update'] == 1
    assert not (root/'pool/incomplete').exists()


@pytest.mark.parametrize('history', ['train.jsonl', 'metrics.jsonl', 'config.json'])
def test_no_reset_with_history(folder, tiny, history):
    root = folder/'checkpoints'
    root.mkdir()
    (root/'latest.json').write_bytes(b'{')
    (folder/history).write_bytes(b'{"update":1}\n')
    with pytest.raises(ValueError, match='Refusing to overwrite'):
        trainer.train(tiny, folder, updates=1)
    assert (root/'latest.json').read_bytes() == b'{'
    assert (folder/history).read_bytes() == b'{"update":1}\n'


@pytest.mark.parametrize('damage', ['digest', 'json', 'cut_u4', 'missing_log', 'cut_no_record',
                                    'missing_train'])
def test_recover_u5_logs(folder, tiny, damage, caplog):
    trainer.train(tiny, folder, updates=5)
    root = folder/'checkpoints'
    _, head = cp.load(root, verify_only=True)
    assert head['update'] == 5
    record = root/'records'/(head['key']+'.json')
    metrics, train = folder/'metrics.jsonl', folder/'train.jsonl'
    before = train.read_bytes()
    if damage == 'digest':
        record.write_bytes(cp.canonical(dict(json.loads(record.read_bytes()), digest='wrong')))
    elif damage == 'json':
        record.write_bytes(b'{')
    elif damage == 'cut_u4':
        metrics.write_bytes(b''.join(before.splitlines(keepends=True)[:3]))
    elif damage == 'missing_log':
        metrics.unlink()
    elif damage == 'cut_no_record':
        record.unlink()
        metrics.write_bytes(before[:-10])
    elif damage == 'missing_train':
        train.unlink()
    trainer.train(tiny, folder, resume=True, updates=1)
    if damage in ('digest', 'json'):
        assert next(record.parent.glob(record.name+'.orphan-*'))
        assert 'Ignoring invalid checkpoint telemetry' in caplog.text
    if damage == 'cut_no_record':
        assert 'Unavailable checkpoint telemetry' in caplog.text
        assert next(folder.glob('metrics.jsonl.orphan-*'))
    assert metrics.read_bytes() == train.read_bytes()
    assert train.read_bytes().startswith(before)
    assert [r['update'] for r in read_rows(metrics)] == list(range(1,7))
    assert not (folder/'recovery_gaps.json').exists()


def test_missing_telemetry_is_explicit(folder, tiny, caplog):
    trainer.train(replace(tiny, checkpoint_every=1), folder, updates=5)
    root = folder/'checkpoints'
    _, head = cp.load(root, verify_only=True)
    train, metrics = folder/'train.jsonl', folder/'metrics.jsonl'
    rows = train.read_bytes().splitlines(keepends=True)
    foreign = dict(json.loads(rows[2]), run_id='other')
    train.write_bytes(rows[0]+b'{\n'+cp.canonical(foreign)+b'\n')
    metrics.write_bytes(cp.canonical(dict(json.loads(rows[0]), update=True))+b'\n'+rows[1].rstrip())
    reconcile(folder, 5, cp.read_metrics(root, head))
    assert train.read_bytes() == metrics.read_bytes()
    assert [r['update'] for r in read_rows(train)] == [1,2,4,5]
    assert json.loads((folder/'recovery_gaps.json').read_bytes())['missing'] == [3]
    assert 'Missing training metrics' in caplog.text
    assert b'other' in next(folder.glob('train.jsonl.orphan-*')).read_bytes()
    with train.open('ab') as f:
        f.write(rows[2])
    reconcile(folder, 5)
    assert train.read_bytes() == metrics.read_bytes()
    assert [r['update'] for r in read_rows(train)] == [1,2,3,4,5]
    assert not (folder/'recovery_gaps.json').exists()

@pytest.mark.parametrize('field,flipped', [('wall_s','wall_r'), ('valid_seats','valid_seatr'),
                                           ('initial_policy_kl','mb0_k2')])
def test_single_bit_training_row(folder, tiny, field, flipped):
    cfg = replace(tiny, checkpoint_every=2)
    trainer.train(cfg, folder, updates=3)
    train, metrics = folder/'train.jsonl', folder/'metrics.jsonl'
    original = train.read_bytes()
    lines = original.splitlines(keepends=True)
    # u1 has no record. Only the other log can supply the correct field.
    damaged = lines[0].replace(f'"{field}"'.encode(), f'"{flipped}"'.encode(), 1)
    assert damaged != lines[0]
    first, second = (metrics, train) if field == 'valid_seats' else (train, metrics)
    first.write_bytes(damaged+b''.join(lines[1:]))
    # Both logs disagree with the retained u2 record and the current u3 record.
    for i, log in enumerate((first, second)):
        rows = log.read_bytes().splitlines(keepends=True)
        log.write_bytes(rows[0]+b''.join(cp.canonical(dict(json.loads(line), timestamp=10.+i))+b'\n'
                                         for line in rows[1:]))
    for u in (4,5):
        assert trainer.train(cfg, folder, resume=True, updates=1)['update'] == u
        assert train.read_bytes() == metrics.read_bytes()
        assert train.read_bytes().startswith(original)
        rows = read_rows(train)
        assert [r['update'] for r in rows] == list(range(1,u+1))
        assert not analyze(rows)['failures']
        assert json.loads((folder/'health.json').read_bytes()) == rows[-1]
        assert not (folder/'recovery_gaps.json').exists()
    assert any(damaged in f.read_bytes() for f in folder.glob(first.name+'.orphan-*'))
    assert not (folder/'recovery_conflicts.json').exists()


def _historical_row():
    return dict(run_id='history', update=1, frames=98304, profile='rs_3m_gru',
                targets=dict(valid_seats=98304, engine_steps=65536, engine_faults=0,
                             replay_size=0, replay_samples=0),
                learn=dict(update=1, frames=98304, initial_policy_kl=[0., 1e-4, 1e-11],
                           rollback=dict(nonfinite=0)),
                wall_s=39.53, training_frames_per_second=98304/39.53, all_player_decisions_per_second=2*65536/39.53,
                peak_allocated_gib=12, peak_reserved_gib=15, chip_memory=[dict(conservative_gib=15)],
                actions=dict(full=0, play_rate=0., full_wait_rate=0.), collector={},
                league=dict(normal_score=0.))


@pytest.mark.parametrize('bad_log', ['train.jsonl', 'metrics.jsonl'])
@pytest.mark.parametrize('before,after', [
    (b'1e-11', b'1e-01'),
    (b'"nonfinite":0', b'"nonfinite":1'),
    (b'"peak_reserved_gib":15', b'"peak_reserved_gib":35'),
    (b'"valid_seats":98304', b'"valid_seats":98305'),
    (b'"wall_s":39.53', b'"wall_s":19.53'),
])
def test_numeric_bit_flip(folder, bad_log, before, after):
    row = _historical_row()
    good = cp.canonical(row)+b'\n'
    bad = good.replace(before, after, 1)
    assert sum((a ^ b).bit_count() for a, b in zip(good, bad)) == 1
    for name in ('train.jsonl', 'metrics.jsonl'):
        (folder/name).write_bytes(bad if name == bad_log else good)
    recovered = reconcile(folder, 1, run_id=row['run_id'])
    assert recovered == [row] and not analyze(recovered)['failures']
    assert (folder/'train.jsonl').read_bytes() == (folder/'metrics.jsonl').read_bytes() == good
    assert next(folder.glob(bad_log+'.orphan-*')).read_bytes() == bad
    assert not (folder/'recovery_gaps.json').exists()
    assert not (folder/'recovery_conflicts.json').exists()


def test_all_player_decisions_per_second_and_roundoff(folder):
    row = _historical_row()
    row.update(peak_reserved_gib=28., training_frames_per_second=round(row['training_frames_per_second'], 8))
    (folder/'train.jsonl').write_bytes(cp.canonical(dict(row, all_player_decisions_per_second=row['all_player_decisions_per_second']+1)))
    (folder/'metrics.jsonl').write_bytes(cp.canonical(row))
    assert reconcile(folder, 1, run_id=row['run_id']) == [row]
    assert (folder/'train.jsonl').read_bytes() == (folder/'metrics.jsonl').read_bytes()


def test_unresolved_log_conflict(folder, caplog):
    row = _historical_row()
    originals = {'train.jsonl': cp.canonical(row)+b'\n',
                 'metrics.jsonl': cp.canonical(dict(row, peak_reserved_gib=14))}
    for name, raw in originals.items():
        (folder/name).write_bytes(raw)
    for _ in range(2):
        assert reconcile(folder, 1, run_id=row['run_id']) == []
        assert not (folder/'health.json').exists()
        assert json.loads((folder/'recovery_gaps.json').read_bytes())['missing'] == [1]
        report = json.loads((folder/'recovery_conflicts.json').read_bytes())
        assert report['conflicts'] == [1] and report['run_id'] == row['run_id']
        for name, raw in originals.items():
            assert (folder/report['evidence'][name]).read_bytes() == raw
            assert (folder/name).read_bytes() == b''
    assert 'Conflicting training metrics' in caplog.text
