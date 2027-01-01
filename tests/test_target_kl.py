from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from crrl.config import KL_KEYS
from crrl.env.schema import ROOT
from crrl.profiles import load_profile
from crrl.provenance import manifest_config, matches_planned_config
from crrl.training import ppo
from crrl.training.learner import _records
from crrl.training.schedules import TargetKL, training_schedule


BASE = ROOT / 'configs/baseline_202701011540'


def test_kl_profiles_and_archived_identity():
    previous = load_profile(ROOT/'configs/baseline_202612312137/adaptive.cfg')
    cfg = load_profile(BASE)
    assert cfg == replace(previous, ppo_kl_target=.0015)
    assert load_profile(BASE/'rtx5080.cfg') == replace(
        cfg, critic_inference_batch_size=128, actor_microbatch_size=512, critic_microbatch_size=128)
    assert cfg.pfsp_adaptive and cfg.profile == 'memento_v2' and cfg.bptt_steps == 32
    assert cfg.learner()['ppo_limits'] == (.025, .025, .09) and cfg.critic_lr_mult == 2
    assert cfg.ppo_minibatches == 8 and cfg.eval_every == 50 and cfg.checkpoint_every == 25
    for u, expected in [(0, 2e-6), (49, 1e-4), (5000, 1e-4)]:
        assert training_schedule(u, u*114688, cfg.total_frames,
                                 **cfg.learner()['schedule_options'])['lr'] == pytest.approx(expected)
    keys = set(KL_KEYS.split())
    assert keys <= manifest_config(cfg).keys()
    assert not keys.intersection(manifest_config(previous))
    assert previous.learner()['kl_options'] is None
    assert matches_planned_config(manifest_config(previous), asdict(previous))
    assert not matches_planned_config(manifest_config(previous), asdict(cfg))
    stored = manifest_config(cfg)
    assert matches_planned_config(stored, asdict(cfg))
    del stored['ppo_kl_factor']
    assert not matches_planned_config(stored, asdict(cfg))
    assert manifest_config(cfg) != manifest_config(replace(cfg, ppo_kl_factor=1.1))
    for opts in (dict(ppo_kl_target=-.1), dict(ppo_kl_target=.023), dict(ppo_kl_beta_min=0),
                 dict(ppo_kl_beta_max=.1), dict(ppo_kl_beta_init=3), dict(ppo_kl_interval=0),
                 dict(ppo_kl_tolerance=1), dict(ppo_kl_factor=1)):
        with pytest.raises(ValueError):
            replace(cfg, **opts)


def test_target_kl_windows_limits_and_resume():
    options = load_profile(BASE).learner()['kl_options']
    control = TargetKL(**options)
    for _ in range(50):
        assert control.observe(.01, warmup=True)['pending'] == 0
    for _ in range(5):
        control.observe(.002, warmup=False)
    clone = TargetKL(**options)
    state = control.state_dict()
    clone.load_state_dict(state)
    for c in (control, clone):
        assert c.observe(None, warmup=False)['pending'] == 5
        for v in [.001, .009, .001, .002, .002]:
            result = c.observe(v, warmup=False)
            assert result['beta'] == .25
        assert result['window_median'] == .002 and result['pending'] == 0
        assert result['next_beta'] == .3125
        for v in [.0012, c.target, .0018]:
            for _ in range(10):
                assert c.observe(v, warmup=False)['next_beta'] == .3125
        for v, expected in [(.01, 2.), (.0001, .01)]:
            for _ in range(300):
                c.observe(v, warmup=False)
            assert c.beta == expected
    assert state['window'] == [.002]*5
    assert clone.state_dict() == control.state_dict()
    for invalid in [dict(beta=0), dict(window=[0.]*10), dict(window=[float('nan')])]:
        with pytest.raises(ValueError):
            clone.load_state_dict({**state, **invalid})


def test_joint_kl_penalty_gradient_and_conditional_clips():
    # Old policy assigns 1/2 to WAIT and 1/4 to each tile. Enumerate it exactly.
    u = torch.zeros((6,3712), dtype=torch.int32)
    u[:,1] = 65537
    u[:,176] = 1
    u[:,104] = 3
    u[4,176] = 0
    actions = u.new_tensor([[0,0],[0,0],[1,0],[1,1],[0,0],[1,0]])
    masks = ppo.legal_masks(u)
    a = torch.zeros(7)
    t = torch.zeros(4,576)
    a[0], t[0,0] = torch.log(torch.tensor([3.,9.]))
    a.requires_grad_()
    t.requires_grad_()
    out = SimpleNamespace(act=a.expand(6,-1), tile=t.expand(6,-1,-1))
    old = SimpleNamespace(act=torch.zeros_like(out.act), tile=torch.zeros_like(out.tile))
    logp = ppo.selected(ppo.logps(old,*masks), actions).requires_grad_()
    b = dict(valid=torch.arange(6)<5, actions=actions, adv=torch.zeros(6), old_logp=logp, packed=u)
    n = ppo.actor_counts(b)
    loss, stats = ppo.ppo_loss(out, b, n, 0., 0., beta_kl=.25, ppo_z_weight=0., card_uniform_kl_weight=0.)
    current = torch.cat([a[:1], a[1:2]+t[0,:2].log_softmax(0)]).log_softmax(0)
    mass = a.new_tensor([.5,.25,.25])
    exact = (mass * (mass.log()-current)).sum()
    torch.testing.assert_close(stats['old_policy_kl'], exact)
    torch.testing.assert_close(loss, .25*exact)
    grad = torch.autograd.grad(loss, (a,t,logp), allow_unused=True)
    assert grad[2] is None
    torch.testing.assert_close(grad[:2], torch.autograd.grad(.25*exact, (a,t)))
    assert stats['clip_fraction'] == .75
    assert stats['clip_counts'].tolist() == [2,2,1,2]
    combined = _records([dict(counts=n[:2].tolist(), clip_counts=stats['clip_counts'].tolist()),
                         dict(counts=[3,2], clip_counts=[1,0,0,1])])
    assert combined['wait_clip_fraction'] == pytest.approx(2/3)
    assert combined['card_clip_fraction'] == .25
    assert combined['tile_clip_fraction'] == .75
    empty = _records([dict(counts=[1,0], clip_counts=[1,0,0,0])])
    assert empty['wait_clip_fraction'] == 0
    assert empty['tile_clip_fraction'] is empty['card_clip_fraction'] is None
