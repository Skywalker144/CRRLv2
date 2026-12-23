"""Phase 4 profiles, CUDA evaluation isolation, experiment scheduling and headless plots."""
from copy import deepcopy
import json
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from crrlv2.autoelo import DEFAULTS, run_autoelo, selection
from crrlv2.env.schema import ROOT, ACTOR
from crrlv2.evaluation import summary_counts
from crrlv2.experiment import experiment_plan
from crrlv2.models import ApexActor
from crrlv2.profiles import load_profile, output_dir
from crrlv2.publication import policy, publish
from crrlv2.solvers import bradley_terry_elo
from crrlv2.training import checkpoint as cp
from crrlv2.training.collector import _cache_expanded
from crrlv2.training.learner import random_state
from crrlv2.training.trainer import _evaluate

CONFIG = ROOT/'configs'


@pytest.fixture
def folder():
    (ROOT/'data/tmp').mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT/'data/tmp') as tmp:
        yield Path(tmp)


def test_profiles_and_dry_run(folder):
    classic = CONFIG/'baseline_v1_classic6'
    cfg = load_profile(classic)
    assert cfg.eval_every == 100 and cfg.eval_pairs == 24 and cfg.auto_plot
    assert not cfg.compile and not cfg.updates and not cfg.max_hours
    assert cfg.checkpoint_every == cfg.snapshot_every == 50
    assert (cfg.export_every, cfg.max_pure_actors, cfg.export_milestone_every) == (100,24,600)
    assert output_dir(classic) == ROOT/'data'/classic.name
    assert not load_profile(CONFIG/'baseline_v1_xbow').exclude7
    for pool in ('core80', 'mixed900'):
        base = load_profile(CONFIG/('baseline_v1_'+pool))
        assert base.exclude7 and base.pool == pool
    scale_cfg = folder/'scale.cfg'
    scale_cfg.write_text(f'[experiment]\nupdates=2\n[arms]\na={CONFIG}/smoke\n'
                         f'b={CONFIG}/baseline\nc={CONFIG}/baseline_v1_xbow\n')
    scale = experiment_plan(scale_cfg, folder/'plan')
    assert len(scale['groups']) == len(scale['arms']) == 3
    smoke = run_autoelo(folder/'plan', CONFIG/'exp_smoke', dry_run=True)
    assert smoke['settings']['pairs'] == 1 and not (folder/'plan').exists()
    assert {a['group'] for a in smoke['arms']} == {'apex_6m'}
    ext = folder/'exp.cfg'
    ext.write_text(f'[experiment]\nmax_hours=.01\ngpus=0,1\n[arms]\na={CONFIG}/smoke\n')
    with pytest.raises(ValueError, match='explicit'):
        experiment_plan(ext)
    plan = experiment_plan(ext, folder/'plan')
    assert plan['slots'] == ['0','1'] and plan['max_hours'] == .01
    ext.write_text(ext.read_text().replace('0,1','0,0'))
    with pytest.raises(ValueError, match='distinct'):
        experiment_plan(ext, folder/'plan')


def test_scheduled_pairs_and_sparse_prior(monkeypatch):
    rows = {'a':[(0,0), (1,1), (2,2), (3,3)], 'b':[(0,0), (1,3), (2,6)]}
    monkeypatch.setattr('crrlv2.autoelo._history', lambda arm: [
        dict(update=u, elapsed=t) for u,t in rows[arm['name']]])
    plan = dict(arms=[dict(name=k) for k in rows])
    entries, edges, finals = selection(plan, dict(DEFAULTS, stride=2, match_by='elapsed'))
    assert len(entries) == 5 and finals == ['a@3','b@2']
    assert ('a@2','b@0') in edges and ('a@3','b@2') in edges
    assert len(edges) == len(set(edges))
    games = np.array([[0,2,0],[2,0,2],[0,2,0]])
    elo = bradley_terry_elo(np.triu(games),games,sparse=True)
    np.testing.assert_allclose(elo, 1000+400*np.log10([3,1,1/3]), atol=.001)
    with pytest.raises(ValueError, match='disconnected'):
        bradley_terry_elo(games*0,games*0,sparse=True)
    scores = summary_counts([dict(winner=w,blue=i%2) for i,w in enumerate([1,-1,0,1])])
    assert scores == dict(wins=2,draws=1,losses=1,pair_scores=[1.,.25],score=.625)


def test_frozen_snapshot_cache_and_integrity(folder):
    model = ApexActor('apex_6m', seed=7).cuda()
    with pytest.raises(ValueError, match='frozen'):
        _cache_expanded(model)
    frozen = deepcopy(model).requires_grad_(False).eval()
    u = torch.zeros((4,3712), dtype=torch.int32, device='cuda')
    o = torch.zeros((4,4,576,4), dtype=torch.int32, device='cuda')
    expected = frozen(u,o)
    _cache_expanded(frozen)
    actual = frozen(u,o)
    assert torch.equal(actual.act,expected.act) and torch.equal(actual.tile,expected.tile)
    assert not hasattr(model, '_rollout_weights')
    file = publish(folder, model, 3)
    assert policy(file,'cuda').manifest['update'] == 3
    with file.open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError,match='digest'):
        policy(file,'cuda')


def test_frozen_isolation(folder):
    from dataclasses import replace
    cfg = replace(load_profile(CONFIG/'smoke'), eval_every=1, eval_pairs=1)
    model = ApexActor(cfg.profile, seed=cfg.seed).cuda()
    params = [x.detach().clone() for x in model.parameters()]
    before = random_state()
    _evaluate(folder, cfg, model, 1, cp.digest(ACTOR))
    _evaluate(folder, cfg, model, 1, cp.digest(ACTOR))
    after = random_state()
    assert before[0] == after[0]
    np.testing.assert_equal(before[1], after[1])
    assert all(torch.equal(x,y) for x,y in zip(before[2:],after[2:]))
    assert model.training and all(torch.equal(v,p) for v,p in zip(params,model.parameters()))
    result = json.loads((folder/'eval_metrics.jsonl').read_bytes())
    assert result['opponent_sha256'] == cp.digest(ACTOR)
    a,b = result['results']
    assert a['seed'] == b['seed'] == cfg.eval_seed and a['decks'] == b['decks']
    assert a['blue'] == b['red'] and a['red'] == b['blue']


def test_sigint_checkpoint_and_auto_plot(folder):
    cfg = folder/'run.cfg'
    cfg.write_text(f'@include "{CONFIG}/smoke/run.cfg"\n[run]\nprofile=apex_18m\nexport_every=1\ncheckpoint_every=50\n'
                   '[logging]\nauto_plot=true\n')
    run = folder/'run'
    with subprocess.Popen(['bash','scripts/run.sh','run','--config',cfg,'--run-dir',run,
                           '--updates','20'], cwd=ROOT, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as child:
        for line in child.stdout:
            if '"event": "ready"' in line:
                child.send_signal(signal.SIGINT)
                break
        out, _ = child.communicate(timeout=120)
        assert child.returncode == 0, out
    _, saved = cp.load(run/'checkpoints', verify_only=True)
    assert saved['update'] == 1
    exported = run/'pure_actor/actor_u000001.npz'
    assert policy(exported,'cpu').manifest['update'] == 1
    assert {p.name for p in (run/'plots').glob('*.png')} == {'training.png','health.png'}
