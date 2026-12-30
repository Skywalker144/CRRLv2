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
from crrlv2.env.schema import ROOT
from crrlv2.env.engine import vector
from crrlv2.env.decks import fixed
from crrlv2.evaluation import summary_counts
from crrlv2.experiment import experiment_plan
from crrlv2.models import registry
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
    classic = CONFIG/'baseline_classic6'
    cfg = load_profile(classic)
    assert cfg.eval_every == 50 and cfg.eval_pairs == 24 and cfg.auto_plot
    assert not cfg.compile and not cfg.updates and cfg.max_hours == 9
    assert cfg.checkpoint_every == 25 and cfg.snapshot_every == 50
    assert output_dir(classic) == ROOT/'data'/'experiments'/classic.name/'runs'/'main'
    for name in ('baseline_v1_classic6', 'reference', 'official_weights'):
        with pytest.raises(ValueError):
            output_dir(classic, ROOT/'data'/name/'nested')
    scale_cfg = folder/'scale.cfg'
    (folder/'ten.cfg').write_text(f'@include "{CONFIG}/smoke"\n[run]\nprofile=rs_10m_gru\n')
    scale_cfg.write_text(f'[experiment]\nupdates=2\n[arms]\na={CONFIG}/smoke\nb=ten.cfg\n')
    scale = experiment_plan(scale_cfg, folder/'plan')
    assert set(scale['groups']) == {'rs_10m_gru', 'rs_3m_gru'}
    smoke = run_autoelo(folder/'plan', CONFIG/'exp_smoke', dry_run=True)
    assert smoke['settings']['pairs'] == 1 and not (folder/'plan').exists()
    assert {a['group'] for a in smoke['arms']} == {'rs_3m_gru'}
    ext = folder/'exp.cfg'
    ext.write_text(f'[experiment]\nmax_hours=.01\ngpus=0,1\n[arms]\na={CONFIG}/smoke\n')
    with pytest.raises(ValueError, match='explicit'):
        experiment_plan(ext)
    plan = experiment_plan(ext, folder/'plan')
    assert plan['slots'] == ['0','1'] and plan['max_hours'] == .01
    ext.write_text(ext.read_text().replace('0,1','0,0'))
    with pytest.raises(ValueError, match='distinct'):
        experiment_plan(ext, folder/'plan')


def test_calibration_plan_requires_new_distinct_policies(folder):
    from crrlv2.global_elo import calibrate
    cfg = load_profile(CONFIG/'baseline_classic6')
    paths = [publish(folder/'policies', registry.build(cfg.profile, seed=i), i) for i in (0, 1)]
    options = dict(seed=17301, pairs=48, dry_run=True, work_dir=folder/'ladder')
    plan = calibrate(cfg, paths, **options)
    assert plan['protocol']['rules']['pool'] == 'classic6'
    assert plan['protocol']['classic6_mirrors']
    assert plan['edges'] == [('anchor0', 'anchor1')] and plan['games'] == 96
    assert not (folder/'ladder').exists()
    with pytest.raises(ValueError, match='distinct'):
        calibrate(cfg, [paths[0], paths[0]], **options)
    for seed in (cfg.elo_seed, cfg.elo_seed+47, cfg.eval_seed, cfg.probe_seed):
        with pytest.raises(ValueError, match='openings overlap'):
            calibrate(cfg, paths, **dict(options, seed=seed))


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


@pytest.mark.cuda
def test_frozen_snapshot_cache_and_integrity(folder):
    model = registry.build('rs_3m_gru', seed=7, enabled_aux=()).cuda()
    with pytest.raises(ValueError, match='frozen'):
        _cache_expanded(model)
    frozen = deepcopy(model).requires_grad_(False).eval()
    with vector(2, workers=1) as env:
        for i in range(2):
            env.set_env_decks(i, fixed('xbow'), fixed('hog-cycle'))
        env.reset()
        u = torch.from_numpy(env.pack_v4().packed.copy()).view(torch.int32).cuda()
    expected, _ = registry.step(frozen, u)
    _cache_expanded(frozen)
    actual, _ = registry.step(frozen, u)
    assert torch.equal(actual.act,expected.act) and torch.equal(actual.tile,expected.tile)
    assert not hasattr(model, '_rollout_weights')
    file = publish(folder, model, 3)
    assert policy(file,'cuda').manifest['update'] == 3
    with file.open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError,match='SHA-256'):
        policy(file,'cuda')


@pytest.mark.cuda
def test_frozen_isolation(folder):
    from dataclasses import replace
    cfg = replace(load_profile(CONFIG/'smoke'), eval_every=1, eval_pairs=1)
    model = registry.build(cfg.profile, seed=cfg.seed, enabled_aux=cfg.enabled_aux).cuda()
    params = [x.detach().clone() for x in model.parameters()]
    before = random_state()
    _evaluate(folder, cfg, model, 1, None)
    _evaluate(folder, cfg, model, 1, None)
    after = random_state()
    assert before[0] == after[0]
    np.testing.assert_equal(before[1], after[1])
    assert all(torch.equal(x,y) for x,y in zip(before[2:],after[2:]))
    assert model.training and all(torch.equal(v,p) for v,p in zip(params,model.parameters()))
    result = json.loads((folder/'eval_metrics.jsonl').read_bytes())
    assert result['anchor'] == 'heuristic' and result['policies'][1]['strict_human_obs']
    a,b = result['results']
    assert a['seed'] == b['seed'] == cfg.eval_seed and a['decks'] == b['decks']
    assert a['blue'] == b['red'] and a['red'] == b['blue']


@pytest.mark.cuda
def test_sigint_checkpoint_and_auto_plot(folder):
    cfg = folder/'run.cfg'
    cfg.write_text(f'@include "{CONFIG}/smoke/run.cfg"\n[run]\ncheckpoint_every=50\n'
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
    exported = run/'policies/actor_u000001.npz'
    assert policy(exported,'cpu').manifest['update'] == 1
    expected = {'overview.png', 'behavior.png', 'belief.png', 'strength.png', 'value.png',
                'performance.png', 'optimization.png'}
    assert expected <= {p.name for p in (run/'plots').glob('*.png')}
    assert (run/'analysis_heads'/exported.name).is_file()


def test_default_experiment_tree_and_legacy_resume(folder,monkeypatch):
    from crrlv2.env import schema
    monkeypatch.setattr(schema, 'ROOT', folder)
    config = folder/'configs'/'demo'
    config.mkdir(parents=True)
    previous = folder/'data'/'demo'
    previous.mkdir(parents=True)
    (previous/'config.json').write_text('{}')
    current = folder/'data'/'experiments'/'demo'
    assert output_dir(config) == current/'runs/main'
    assert output_dir(config, resume=True) == previous
    assert output_dir(config, previous) == previous
    assert output_dir(config, filename='exp.cfg') == current
    (previous/'plan.json').write_text('{}')
    assert output_dir(config, filename='exp.cfg') == previous
    (current/'runs/main').mkdir(parents=True)
    assert output_dir(config, resume=True) == current/'runs/main'
