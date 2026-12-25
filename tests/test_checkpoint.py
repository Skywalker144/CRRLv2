"""Compare the actual uninterrupted trainer to two independent live restores."""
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


def run(folder, *extra, config='configs/smoke', error=None, updates=1):
    p = subprocess.run(['bash', 'scripts/run.sh', 'run', '--config', config, '--run-dir', folder,
                        '--updates', str(updates), *extra], cwd=ROOT, text=True,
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
        lines = run(folder, '--resume', '--max-hours', '0').splitlines()
        resume = next(json.loads(s) for s in lines if '"event": "resumed"' in s)
        assert resume['restart'] == 'live-games' and resume['update'] == 1
        assert resume['clocks']['clocks'] == [24, 24] and not resume['rejected']
    a, i = cp.load(path, mapped=True)
    b, j = cp.load(right/'checkpoints', mapped=True)
    continuous = directory/'continuous'
    run(continuous, updates=2)
    _, ref = cp.load(continuous/'checkpoints', verify_only=True)
    print('live-games sha256', i['key'], j['key'], ref['key'])
    assert i == j == ref and i['update'] == 2
    assert len(a['collector']['banks']) == 2 and a['replay']['pending']['games']
    assert all(b['commands'].shape == (48, 4, 16) for b in a['collector']['banks'])
    assert json.loads((left/'metrics.jsonl').read_text().splitlines()[-1])['collector']['state_reset_rows'] == 0
    assert 'ppg' not in i['summary']['optimizer_steps'] and 'ppg_opt' not in a['learner']
    assert a['collector']['clocks'] == [48, 48]
    assert a['league']['pool'] == [0, 1] and a['league']['next_pair_id'] == b['league']['next_pair_id']
    for net in ('actor', 'critic'):
        for k in ('m', 'v'):
            for name, v in a['learner'][net][k].items():
                assert v.tobytes() == b['learner'][net][k][name].tobytes()
