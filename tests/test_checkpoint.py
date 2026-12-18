"""Exercise the actual trainer entry point, including independent new-games restarts."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from crrlv2.env.schema import ACTOR, ROOT
from crrlv2.models.export import AUX_KEYS
from crrlv2.profiles import load_profile
from crrlv2.provenance import lease, reconcile
from crrlv2.training import checkpoint as cp


@pytest.fixture
def directory():
    base = ROOT/'data/tmp'
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base) as d:
        yield Path(d)


def test_profile_config(directory):
    baseline = load_profile(ROOT/'configs/baseline_v1_classic6')
    assert baseline.snapshot_every == 50 and baseline.mode == 'none'
    assert baseline.sharp_frac == .35 and baseline.adaptive_decks
    assert baseline.rollout().learners*4*baseline.ticks == 98304
    acceptance = load_profile(ROOT/'configs/acceptance_18m')
    assert acceptance == replace(baseline, checkpoint_every=8, snapshot_every=16, export_every=32)
    file = directory/'run.cfg'
    for scale, k, steps in [(1., 16, 8), (.5, 32, 4), (.25, 64, 2)]:
        file.write_text(f'@include "{ROOT}/configs/baseline_v1_classic6/run.cfg"\n'
                        f'[learner]\nmacro_ticks={k}\nlr_scale={scale}\n')
        loaded = load_profile(directory)
        assert loaded.learner()['lr_scale'] == scale and loaded.ticks//loaded.macro_ticks == steps
    for bad in ('@include run.cfg', '[learner]\nmacro_ticks=18', '[rollout]\nunknown=1',
                '[magnet]\nmode=other', '[magnet]\nalpha=nan', '[league]\nsnapshot_every=0'):
        file.write_text(bad)
        with pytest.raises(ValueError):
            load_profile(directory)
    with lease(directory):
        with pytest.raises(BlockingIOError), lease(directory):
            pass


def test_atomic_fallback_and_reconcile(directory):
    options = dict(hashes=dict(test='v1'), config=dict(a=1))
    for i in range(1, 4):
        index = cp.save(directory, dict(x=np.array([i])), update=i, summary={}, **options)
    assert len(index['versions']) == len(list(directory.glob('*.bin'))) == 2
    before = (directory/'latest.json').read_bytes()
    with pytest.raises(ValueError, match='non-finite'):
        cp.save(directory, dict(x=np.array([np.nan])), update=4, summary={}, **options)
    assert before == (directory/'latest.json').read_bytes()
    with pytest.raises(ValueError, match='configuration changed'):
        cp.load(directory, config=dict(a=2))
    with pytest.raises(ValueError, match='schema changed'):
        cp.load(directory, hashes=dict(test='v2'))
    _, head = cp.load(directory, **options)
    (directory/(head['data']+'.bin')).write_bytes(bytes(head['size']))
    state, prev = cp.load(directory, mapped=True, **options)
    assert prev['update'] == 2 and prev['rejected'] and state['x'][0] == 2
    file = directory/'metrics.jsonl'
    records = [cp.canonical(dict(update=i))+b'\n' for i in range(1, 4)]
    file.write_bytes(b''.join(records)+b'{')
    reconcile(directory, 2)
    assert file.read_bytes() == b''.join(records[:2])
    assert next(directory.glob('metrics.jsonl.orphan-*')).read_bytes() == records[2]+b'{'


def test_shared_mapping_with_independent_small_leaves(directory):
    leaves = [np.zeros(5, np.float32) for _ in range(1500)]
    cp.save(directory, dict(leaves=leaves), update=1, hashes={}, config={}, summary={})
    state, _ = cp.load(directory, mapped=True)
    state['leaves'][0][2] = 1.
    assert not state['leaves'][1].any()
    assert not cp.load(directory, mapped=True)[0]['leaves'][0].any()


def run(folder, *extra, config='configs/smoke', error=None):
    p = subprocess.run(['bash', 'scripts/run.sh', 'run', '--config', config, '--run-dir', folder,
                        '--updates', '1', *extra], cwd=ROOT, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    if error:
        assert p.returncode and error in p.stdout, p.stdout
    else:
        assert p.returncode == 0, p.stdout
    return p.stdout


def test_resume_identical_and_reject_drift(directory):
    left, right = directory/'left', directory/'right'
    run(left)
    path = left/'checkpoints'
    original = (path/'latest.json').read_bytes()
    varied = directory/'tuned.cfg'
    varied.write_text(f'@include "{ROOT}/configs/smoke/run.cfg"\n[learner]\nlr_scale=0.5\n')
    run(left, '--resume', config=varied, error='Incompatible run identity')
    run(left, '--resume', '--weights', ACTOR, error='not allowed with argument')
    assert (path/'latest.json').read_bytes() == original
    shutil.copytree(left, right)
    for folder in (left, right):
        lines = run(folder, '--resume').splitlines()
        resume = next(json.loads(s) for s in lines if '"event": "resumed"' in s)
        assert resume['restart'] == 'new-games' and resume['update'] == 1
        assert resume['clocks']['clocks'] == [24, 24] and not resume['rejected']
    a, i = cp.load(path, mapped=True)
    b, j = cp.load(right/'checkpoints', mapped=True)
    print('new-games sha256', i['key'], j['key'])
    assert i == j and i['update'] == 2
    assert i['summary']['optimizer_steps']['ppg'] == 3
    assert a['collector']['clocks'] == [48, 48]
    assert a['league']['pool'] == [0, 1] and a['league']['next_pair_id'] == b['league']['next_pair_id']
    for net in ('actor', 'critic', 'ppg_opt'):
        for k in ('m', 'v'):
            for name, v in a['learner'][net][k].items():
                assert v.tobytes() == b['learner'][net][k][name].tobytes()


def test_weights_and_external_exploiter(directory):
    profile = directory/'warm.cfg'
    profile.write_text(f'@include "{ROOT}/configs/smoke/run.cfg"\n[run]\nprofile=apex_18m\n'
                       '[rollout]\nticks=4\n[learner]\nmacro_ticks=2\n')
    folder = directory/'warm'
    run(folder, '--weights', ACTOR, '--inject-exploiter', ACTOR, config=profile)
    saved, idx = cp.load(folder/'checkpoints', mapped=True)
    assert idx['update'] == 1 and saved['collector']['clocks'] == [2, 2]
    assert idx['summary']['optimizer_steps']['ppg'] == 0
    history, ex = saved['league']['snapshots'].values()
    assert history['version'] == 0 and ex['kind'] == 'exploiter' and ex['version'] == 8100
    assert all(not ex['actor'][k].any() for k in AUX_KEYS)
    with np.load(ACTOR, allow_pickle=False) as z:
        for name, x in ex['actor'].items():
            if name not in AUX_KEYS:
                assert np.array_equal(x, history['actor'][name]) and np.array_equal(x, z[name])
