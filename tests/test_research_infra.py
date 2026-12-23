"""Wave 1. Exercise real A1 publications, simulator, CUDA and immutable match caches."""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2 import autoelo, eval_suite, snapshot
from crrlv2.config import TrainConfig
from crrlv2.env.schema import ROOT
from crrlv2.models import ApexActor
from crrlv2.models.apex import PolicyOutput
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config
from crrlv2.training import League, ppo
from crrlv2.training.schedules import training_schedule
from crrlv2.training.trainer import _league_schedule


@pytest.fixture
def folder():
    parent = ROOT/'data/tmp'
    parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=parent) as tmp:
        yield Path(tmp)


def test_snapshot(folder, monkeypatch, caplog):
    manifest = snapshot.capture_source(folder, config_dict={'seed': 642}, invocation=['test'])
    dest = folder/'provenance'
    archive = dest/'source.tar.gz'
    assert archive.stat().st_size < 2_000_000
    assert manifest['source_sha256'] == snapshot.source_digest() == snapshot.verify_source(dest)
    with tarfile.open(archive) as tar:
        assert tar.getnames() == sorted(row['path'] for row in manifest['files'])
        assert tar.extractfile('sim/abi.txt').read() == (ROOT/'sim/abi.txt').read_bytes()
        assert not any({'data','.git','.pytest_cache','__pycache__'}.intersection(Path(s).parts)
                       or s.endswith('.pyc') for s in tar.getnames())
    arm = folder/'runs/one'
    assert snapshot.capture_source(arm) == manifest
    assert archive.samefile(arm/'provenance/source.tar.gz')
    assert json.loads((dest/'effective_config.json').read_bytes()) == {'seed':642}
    assert json.loads((dest/'invocation.json').read_bytes()) == ['test']
    env = json.loads((dest/'environment.json').read_bytes())
    assert len(env['libcrsim_v2_sha256']) == len(env['tables_sha256']) == 64
    cmd = [sys.executable, '-m', 'crrlv2.snapshot', '--verify-dir', folder]
    assert subprocess.check_output(cmd, cwd=ROOT, env=dict(os.environ, PYTHONPATH='python'),
                                   text=True).strip() == manifest['source_sha256']
    monkeypatch.setattr(snapshot, 'source_digest', lambda:'0'*64)
    snapshot.record_resume(folder)
    assert 'Source changed' in caplog.text
    assert not json.loads((dest/'resume_history.jsonl').read_bytes())['match']
    archive.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        snapshot.verify_source(folder)


def test_defaults_and_budget(folder):
    cfg = TrainConfig()
    assert effective_config(cfg) == asdict(cfg)
    assert effective_config(replace(cfg, wait_bias_init=0.)) != effective_config(cfg)
    for frames, prior, tile in [(0,.04,.008), (60_000_000,.04,.008),
                                (1_530_000_000,.02,.002*.25**(930/1900)),
                                (3_000_000_000,0.,.0005)]:
        s = training_schedule(0, frames, cfg.total_frames)
        assert (s['beta_prior'], s['beta_tile']) == pytest.approx((prior, tile))
        if frames <= 250_000_000:
            assert s['lr'] == 1.5e-4*(1/150.)
    path = folder/'run.cfg'
    path.write_text("""[learner]
warmup_updates=4
schedule_frames=100
prior_decay_start=10
prior_decay_end=20
tile_decay_start=30
tile_decay_end=40
full_elixir_leak_weight=.03
gate_entropy_beta=.02
opt_entropy_beta=.01
[league]
sharp_start_frames=5
adaptive_start_frames=7
adaptive_min_pairs=3
""")
    cfg = load_profile(path)
    assert cfg.adaptive_min_pairs == 3 and cfg.learner()['ppo_options']['full_elixir_leak_weight'] == .03
    opts = cfg.learner()['schedule_options']
    def scheduled(u,f):
        return training_schedule(u, f, cfg.total_frames, **opts)
    assert scheduled(0,10)['lr'] == 1.5e-4/4 and scheduled(3,20)['lr'] == 1.5e-4
    assert scheduled(3,10)['beta_prior'] == .04 and scheduled(3,20)['beta_prior'] == 0.
    assert scheduled(3,30)['beta_tile'] == .008 and scheduled(3,40)['beta_tile'] == .0005
    assert scheduled(3,100)['lr'] == 1.5e-5 and scheduled(3,100)['total_frames'] == 6_000_000_000
    assert training_schedule(0, 0, 100, warmup_updates=0, mana_prior_kl_weight=0.)['beta_prior'] == 0.
    league = SimpleNamespace()
    for frames, sharp, adaptive in [(4,0.,False),(5,.35,False),(6,.35,False),(7,.35,True)]:
        _league_schedule(league, cfg, frames)
        assert (league.sharp_frac, league.adaptive_decks) == (sharp, adaptive)
    with pytest.raises(ValueError):
        replace(cfg, tile_decay_end=29)


def test_adaptive_pair_threshold_and_seat_ownership():
    league = League(642, 4, adaptive_decks=True, adaptive_min_pairs=3)
    calls = []
    league.rng = SimpleNamespace(random=lambda: calls.append(1) or .75, integers=lambda _:0)
    league._counts['pfsp_pairs'] = 2
    league._sample_decks()
    assert not calls
    league._counts['pfsp_pairs'] = 3
    league._sample_decks()
    assert calls == [1]

    decks = (SimpleNamespace(archetype_id=2), SimpleNamespace(archetype_id=6))
    games = [dict(blue=i, red=1-i, plays=[11,7], accepted_cards=[9,7], winner=1,
                  stale_by_seat=[3,1], same_slot=[2,0], stale_same_slot=[1,0]) for i in (0,1)]
    rows = autoelo._edge_counts(games, [(0,1,79,decks),(1,0,79,decks)], True)
    assert rows[0] == rows[1] and rows[0]['stale_rejected'] == 4
    assert rows[0]['archetypes']['2']['wins'] == rows[0]['archetypes']['6']['losses'] == 1


def test_prior_and_entropy(monkeypatch):
    for prior in (False, True):
        actor = ApexActor('apex_6m', wait_bias_init=2.75 if prior else 0.)
        assert actor.p['4_heads/wait_bias'].item() == (2.75 if prior else 0.)
    u = torch.zeros(2, 3712, device='cuda', dtype=torch.int32)
    u[0, 176], u[0, 186] = 48, 100000
    z = torch.tensor([[5.,0.,0.,0.,0.,2.,1.],[0.]*7], device='cuda', requires_grad=True)
    b = dict(packed=u, valid=u.new_ones(2).bool(), actions=u.new_zeros(2,2),
             adv=z.new_zeros(2), g=z.new_zeros(2))
    out = PolicyOutput(z, z.new_zeros(2,4,576), z.new_zeros(2,54),
                       zloss_act=z.new_zeros(2), zloss_tile=z.new_zeros(2,4))
    b['old_logp'] = ppo.selected(ppo.logps(out, *ppo.legal_masks(u)), b['actions']).detach()
    args = (out, b, ppo.actor_counts(b), .04, .008)
    loss, t = ppo.ppo_loss(*args)
    assert t['prior'] > 0 and t['leak'] > 0
    expected = t['pg']+.04*t['prior']+.06*t['leak']-.008*t['tile_entropy']+.001*t['z']+.08*t['value']
    assert torch.equal(loss, expected)
    _, leak_only = ppo.ppo_loss(*args[:3], 0., .008)
    _, prior_only = ppo.ppo_loss(*args, full_elixir_leak_weight=0.)
    assert leak_only['prior'] == prior_only['leak'] == 0.
    assert leak_only['leak'] == t['leak'] and prior_only['prior'] == t['prior']
    for name in ('mana_prior_7way','full_mana_leak_kl'):
        monkeypatch.setattr(ppo, name, lambda *_:pytest.fail('prior still active'))
    args = (*args[:3], 0., .008)
    clean, t = ppo.ppo_loss(*args, full_elixir_leak_weight=0.)
    assert t['prior'] == t['leak'] == 0.
    for key in ('opt_entropy_beta','gate_entropy_beta'):
        neutral, _ = ppo.ppo_loss(*args, full_elixir_leak_weight=0., **{key:.01})
        assert neutral < clean
        grad, = torch.autograd.grad(neutral, z)
        assert grad[0].abs().sum() > 0 and not grad[1].any() and torch.isfinite(grad).all()


def test_eval_override_contract(folder):
    a = asdict(TrainConfig())
    b = dict(a, pool='core80', exclude7=True, exclude8=True)
    arms = [dict(config=c) for c in (a,b)]
    with pytest.raises(ValueError, match='pools'):
        autoelo.EvalSpec.resolve({}, arms)
    path = folder/'eval.cfg'
    path.write_text('[evaluation]\neval_pool=fixed\neval_deck=hog-cycle\neval_exclude7=""\neval_exclude8=true\n')
    settings = autoelo.load_evaluation(path)
    assert autoelo.EvalSpec.resolve(settings, arms) == autoelo.EvalSpec('fixed','hog-cycle',False,True)
    b['use_oracle'] = False
    with pytest.raises(ValueError, match='Observation'):
        autoelo.EvalSpec.resolve(settings, arms)
    for seed in (97300,98301):
        with pytest.raises(ValueError, match='holdout'):
            eval_suite.run_suite([], folder, seed=seed, pairs=2)


def test_a1_cross_pool_and_suite(folder):
    profile = folder/'run.cfg'
    profile.write_text(f'@include "{ROOT}/configs/human_s0_smoke/run.cfg"\n'
                       '[learner]\nwait_bias_init=0\nmana_prior_kl_weight=0\nfull_elixir_leak_weight=0\ngate_entropy_beta=.01\nopt_entropy_beta=.01\n')
    exp = folder/'exp.cfg'
    exp.write_text('[experiment]\nupdates=1\nshared_init=true\n[arms]\nclassic=run.cfg\n')
    work = folder/'exp'
    cmd = ['bash','scripts/run.sh','experiment','--config',exp,'--work-dir',work]
    subprocess.check_output(['bash','scripts/run.sh','check-config','--config',profile], cwd=ROOT)
    plan = json.loads(subprocess.check_output([*cmd, '--dry-run'], cwd=ROOT))
    assert plan['arms'][0]['config']['wait_bias_init'] == 0. and not work.exists()
    subprocess.run(cmd, check=True, cwd=ROOT)
    run = work/'runs/classic'
    assert snapshot.verify_source(work) == snapshot.verify_source(run)
    paths = [run/'policies'/f'actor_u{u:06d}.npz' for u in (0,1)]
    with np.load(paths[0]) as weights:
        assert weights['4_heads/wait_bias'].item() == 0.
    row = json.loads((run/'metrics.jsonl').read_text())
    assert row['learn']['beta_prior'] == 0. and row['learn']['actor_steps'] > 0
    assert row['learn']['ppo']['prior'] == row['learn']['ppo']['leak'] == 0.
    arm = plan['arms'][0]
    assert len(autoelo._history(arm)) == 2
    del arm['config']['warmup_updates']
    with pytest.raises(ValueError, match='configuration mismatch'):
        autoelo._history(arm)
    cfg = folder/'eval.cfg'
    def rate(pool):
        cfg.write_text(f'[evaluation]\neval_pool={pool}\npairs=2\nseed=8310\nbootstrap=20\nworkers=2\n'
                       'pool_envs=4\nprecision=bf16_train\n')
        return autoelo.run_autoelo(folder/'ratings', cfg, run_dir=run)
    classic = rate('classic6')
    core = rate('core80')
    assert classic['matches'][0]['cache'] != core['matches'][0]['cache']
    assert core['performance']['simulated_games'] == 4
    assert core['rules'] == dict(pool='core80', deck='xbow', exclude7=True, exclude8=True)
    assert not core['deck_matrix'] and not classic['archetypes']
    assert core['archetypes']['classic@0']['overall']['games'] == 4
    replay = rate('core80')
    assert replay['performance']['cache_hits'] == 1 and replay['diagnostics'] == core['diagnostics']
    suite = eval_suite.run_suite([f'initial={paths[0]}', paths[1]], folder/'suite',
                                 pool='core80', seed=8310, pairs=2, workers=2, bootstrap=20,
                                 precision='bf16_train', pool_envs=4)
    assert suite == json.loads((folder/'suite/results.json').read_bytes())
    assert suite['elo'] == core['elo'] and suite['elo_ci95'] == core['elo_ci95']
    assert np.shape(suite['final']['win_rates']) == (2,2)
    for name in suite['labels']:
        d = suite['diagnostics'][name]
        assert 0 < d['r_stale'] == d['stale_rejected']/d['eligible_non_wait_intents']
        assert 0 <= d['stale_same_slot'] <= d['same_slot']
        assert d['effective_plays'] >= d['accepted_cards'] > 0
        assert len(suite['archetypes'][name]) == 9
    print('Core80 paired diagnostics', suite['diagnostics'])
