"""Real C++ rollouts, CUDA objectives and transactional optimizer invariants."""
from copy import deepcopy
import hashlib
import random

import numpy as np
import pytest
import torch

from crrlv2.models import ApexActor, DualLaneCritic
from crrlv2.models.apex import PolicyOutput
from crrlv2.models.primitives import FP32, precision
from crrlv2.training import Collector, RolloutConfig
from crrlv2.training import ppo, ppg
from crrlv2.training.learner import Learner, normalize_advantages, random_state
from crrlv2.training.replay import TerminalReplay
from crrlv2.training.returns import (compute_returns, gae, host_rollout, prepare_targets,
                                     short_reward, auxiliary_labels)
from crrlv2.training.schedules import training_schedule


@pytest.fixture(scope='module')
def real():
    torch.set_num_threads(1)
    a = ApexActor('apex_18m', seed=42).cuda()
    c = DualLaneCritic(seed=75).cuda()
    with Collector(a, c, RolloutConfig(4, 64, workers=3)) as col:
        batch = col.collect()
    x, y, _ = prepare_targets(batch, TerminalReplay(), seed=1, need_aux=True)
    assert x['spatial_valid'].any() and x['delta_valid'].any()
    assert batch.free[:, 40:44].any()
    assert torch.equal(batch.free, x['valid'] & ppo.legal_masks(x['packed'])[0].any(-1))
    return a, c, batch, x, y


def test_gae_and_masks():
    shape = (1, 6, 1)
    r = np.arange(6).reshape(shape)
    v = np.zeros(shape)
    valid, done = np.ones(shape, bool), np.zeros(shape, bool)
    done[:, 2] = True
    valid[:, 3] = False
    tail = np.array([[[5.], [7.]]])
    a = gae(r, v, tail, done, valid, gamma=.5, lam=1.)
    np.testing.assert_array_equal(a.ravel(), [1, 1, 2, 0, 6.5, 8.5])
    hp = np.array([[100]*6])
    crowns = np.array([[0, 0]])
    s = short_reward(hp, hp+[0, 0, 0, -100, 0, 0], crowns, crowns+[1, 0], [ [1, 4] ], -1)
    assert s.item() == pytest.approx(-(.65/15+.25+.024))
    x = torch.tensor([.001, .003, 29., 44.], device='cuda')
    adv, m = normalize_advantages(x, x < 1)
    torch.testing.assert_close(adv, x.new_tensor([-.05, .05, 0., 0.]))
    torch.testing.assert_close(m, x.new_tensor([2., .002, .001]))


def test_gae_independent_short_and_labels(real):
    _, _, batch, _, _ = real
    r = host_rollout(batch)
    baseline = compute_returns(r)
    r['short_rewards'][:] = 1.
    changed = compute_returns(r)
    assert np.array_equal(baseline.adv, changed.adv) and np.array_equal(baseline.g, changed.g)
    assert not np.array_equal(baseline.gs, changed.gs)
    r['done'][:, 14] = True
    r['accepted'][:, 17] = False
    r['fault'][:, 22] = 1
    ret = compute_returns(r)
    lab = auxiliary_labels(r, ret.valid)
    assert not lab['delta_valid'][:, :14].any()
    assert not lab['spatial_valid'][:, 6:8, :, 1].any()
    assert lab['opp_hand'].shape == (4, 64, 6, 256)
    assert lab['spatial'].shape == (4, 64, 6, 144, 8)
    assert lab['opp_elx'].max() <= 15 and lab['opp_hand'].sum(-1).max() == 4
    assert (lab['delta_hp'][:, 23:24] == 8).any()
    assert not lab['delta_valid'][:, 24:].any()
    # A two-leg pair of simultaneous physical blue wins has opposite logical rewards.
    r['winner'][:, 14] = 1
    np.testing.assert_array_equal(compute_returns(r).winner[0, 14], [1, 1, 1, -1])


def test_replay_boundary_and_isolation(real):
    _, _, batch, _, _ = real
    ring = TerminalReplay(capacity=32, seed=111)
    r = host_rollout(batch)
    pair = r['packed'].reshape(4, 64, 2, 4, -1).swapaxes(2, 3)
    r['done'][:, -2:] = True
    r['winner'][:, -2:] = 1
    r['fault'][0, 4, 0] = 1
    committed = 0
    for sl in (slice(0, 32), slice(32, 64)):
        part = {k: (v if k.startswith('tail') else v[:, sl]) for k, v in r.items()}
        committed += ring.observe(part, compute_returns(part), pair[:, sl])
    assert committed == 62 and len(ring) == 32
    assert not ring._pending
    d = ring.state_dict()['data']
    assert np.all(d['decision_index'] + d['steps_to_terminal'] == 31)
    assert set(d['winner']) == {-1, 1}
    restored = TerminalReplay(capacity=32)
    restored.load_state_dict(ring.state_dict())
    for k, v in d.items():
        assert np.array_equal(v, restored.state_dict()['data'][k])

    # Fully ramped, deterministic maximum mix. Sentinel packet avoids a large fixture.
    ring = TerminalReplay(capacity=4096)
    ring._allocate()
    ring._count = 4096
    ring._data['u'].fill(55)
    ring._data['winner'].fill(-1)
    ring._data['steps_to_terminal'].fill(10)
    original = batch.packed.clone()
    actor, critic, meta = prepare_targets(batch, ring, seed=9, need_aux=False)
    rep = critic['is_replay']
    assert meta['replay_samples'] == round(rep.numel()*.05)
    assert not critic['short_valid'][rep].any() and critic['wdl_valid'][rep].all()
    assert (critic['u'][rep] == 55).all()
    assert torch.allclose(critic['y'][rep], torch.full_like(critic['y'][rep], -(.9998**10)))
    _, custom, _ = prepare_targets(batch, ring, seed=9, need_aux=False, gamma=.95)
    assert torch.allclose(custom['y'][rep], torch.full_like(custom['y'][rep], -(.95**10)))
    assert torch.equal(actor['packed'], original[:, :, :6])
    assert torch.equal(batch.packed, original)
    assert 'is_replay' not in actor and 'opp_hand' not in actor


def test_mana_prior_and_leak():
    u = torch.zeros(8, 3712, device='cuda', dtype=torch.int32)
    u[:, 186] = u.new_tensor([10000, 50000, 70000, 80000, 90000, 96500, 100000, 100000])
    opt = torch.ones(8, 6, device='cuda', dtype=torch.bool)
    opt[-1] = False
    q, ent = ppo.mana_prior_7way(u, opt)
    p = q[:, 1:].sum(-1)
    torch.testing.assert_close(p, p.new_tensor([.025, .025, .04, .06, .08, .25, .65, 0.]))
    assert torch.allclose(q.sum(-1), torch.ones_like(p))
    z = torch.zeros_like(q, requires_grad=True)
    prior = -(q*z.log_softmax(-1)).sum(-1)-ent
    grad, = torch.autograd.grad(prior.sum(), z)
    torch.testing.assert_close(grad, z.softmax(-1)-q)
    assert (grad[0, 1:] > 0).all()
    for rate in (.01, .249999, .25, .250001, .8):
        logits = torch.tensor([1-rate]+[rate/6]*6, device='cuda').log().expand(8, -1).clone().requires_grad_()
        loss = ppo.full_mana_leak_kl(logits.log_softmax(-1), u, opt)
        loss.sum().backward()
        assert not loss[:5].any() and not loss[-1] and not logits.grad[:5].any()
        if rate == .01:
            assert logits.grad[5, 0] > 0 and (logits.grad[5, 1:] < 0).all()
        if rate >= .250001:
            assert not loss[5] and not logits.grad[5].any()
        if abs(rate-.25) < .00001:
            assert loss[5] < 1.e-6 and logits.grad[5].abs().max() < 1.e-5


def test_joint_and_tile_chain():
    delta = torch.tensor([.5, -.5, .1, -.1, 30.], device='cuda')
    adv = torch.tensor([1., -1., 1., -1., -1.], device='cuda')
    actual = ppo.joint_surrogate(delta, adv)
    torch.testing.assert_close(actual, actual.new_tensor([-1.2, .8, -np.exp(.1), np.exp(-.1), np.exp(15.)]))
    u = torch.zeros(4, 3712, device='cuda', dtype=torch.int32)
    u[:3, 1:3] = 65537
    u[:3, 176] = 19
    u[:3, 104] = 3
    u[:3, 122] = 7
    actions = u.new_tensor([[1, 1], [5, 0], [0, 0], [0, 0]])
    b = dict(packed=u, valid=u.new_ones(4).bool(), actions=actions, adv=u.new_ones(4).float(),
             g=u.new_zeros(4).float())
    opt, tiles = ppo.legal_masks(u)
    z = torch.randn(4, 7, device='cuda', requires_grad=True)
    t = torch.randn(4, 4, 576, device='cuda', requires_grad=True)
    zt = torch.rand(4, 4, device='cuda', requires_grad=True)
    out = PolicyOutput(z, t, z.new_zeros(4, 54), zloss_act=z.new_zeros(4), zloss_tile=zt)
    lp = ppo.logps(out, opt, tiles)
    selected = ppo.selected(lp, actions)
    assert not selected[1:, 1].any()
    b['old_logp'] = selected.detach().clone()
    b['old_logp'][0] -= z.new_tensor([.5, -.45])
    n = ppo.actor_counts(b)
    # Both the played card and the activated ability had multiple legal options.
    assert n.tolist() == [3, 1, 4, 6, 6, 1, 2]
    loss, stats = ppo.ppo_loss(out, b, n, .04, .008)
    assert float(stats['pg'].detach()) == pytest.approx(-(np.exp(.05)+2)/3, abs=1.e-6)
    w = lp[0][:3, 1:3].exp().detach()
    h = sum(w[:, i]*torch.distributions.Categorical(logits=t[:3, i, :i+2]).entropy()/np.log(i+2)
            for i in range(2)).mean()
    torch.testing.assert_close(stats['tile_entropy'], h)
    torch.testing.assert_close(stats['z'], (w*zt[:3, :2]).sum()/3)
    assert torch.autograd.grad(stats['tile_entropy'], z, allow_unused=True, retain_graph=True)[0] is None
    grad, = torch.autograd.grad(stats['z'], zt, retain_graph=True)
    torch.testing.assert_close(grad[:3, :2], w/3)
    loss.backward()
    assert not z.grad[-1].any() and not t.grad[-1].any()
    assert t.grad[:3].abs().max() > 0


def test_ppg_exact_conditional_denominator():
    # One state with two playable cards and one with a single legal tile.
    u = torch.zeros(3, 3712, device='cuda', dtype=torch.int32)
    u[:, 1:3] = 65537
    u[:, 176] = u.new_tensor([3, 1, 0])
    u[:, 104] = u.new_tensor([3, 1, 0])
    u[0, 122] = 7
    opt, tile = ppo.legal_masks(u)
    valid = torch.ones(3, dtype=torch.bool, device=u.device)
    z = torch.zeros((3, 7), device=u.device)
    t = torch.zeros((3, 4, 576), device=u.device)
    anchor = ppo.logps(PolicyOutput(z, t), opt, tile)
    z[0, 0] = np.log(2.)
    t[0, 0, 0] = np.log(3.)
    t[0, 1, 2] = np.log(4.)
    current = ppo.logps(PolicyOutput(z, t), opt, tile)
    sums, counts = ppg.ppg_kl_sums(anchor, current, opt, tile, valid)
    act = (np.log(2/3)+2*np.log(4/3))/3
    cell = (np.log(2/3)+np.log(2))/2+(2*np.log(2)+np.log(.5))/3
    assert counts.tolist() == [2, 3]
    torch.testing.assert_close(sums/counts, sums.new_tensor([act/2, cell/3]))


def test_schedule():
    s = lambda f: training_schedule(149, f, 6_000_000_000)
    assert training_schedule(0, 0, 10)['lr'] == pytest.approx(1.e-6)
    assert s(1_200_000_000)['lr'] == pytest.approx(1.5e-4)
    assert s(6_000_000_000)['lr'] == pytest.approx(1.5e-5)
    assert [s(f*10**6)['beta_prior'] for f in [60, 1530, 3000]] == pytest.approx([.04, .02, 0])
    assert [s(f*10**6)['beta_tile'] for f in [100, 600, 2500]] == pytest.approx([.008, .002, .0005])
    assert [s(f)['ppg_every'] for f in (0, 800_000_000, 5_100_000_000)] == [8, 8, 16]


def test_weighted_diagnostics():
    from crrlv2.training.learner import _records
    rows = [dict(h_gate=.1, counts=[1], loss=.2, ev_sums=[1, 1, 1, 0, 0]),
            dict(h_gate=.9, counts=[3], loss=.6, ev_sums=[3, -1, 1, 0, .5])]
    result = _records(rows)
    assert result['h_gate'] == pytest.approx(.7)
    assert result['loss'] == pytest.approx(.4)
    assert result['actor_val_ev'] == pytest.approx(.75)


def _slice(data):
    return {k: x[:, 40:44].clone() for k, x in data.items()}


def _model_grad(model):
    return torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).flatten()
                      for p in model.parameters()])


@pytest.mark.parametrize('phase', ['ppo', 'ppg', 'critic'])
def test_macro_gradients(real, phase):
    a, c, _, x, y = real
    model = deepcopy(c if phase == 'critic' else a)
    data = {k: v.flatten(0, 2) for k, v in _slice(y if phase == 'critic' else x).items()}
    # Unequal signal and label counts, an entirely masked micro, partial WDL and delta.
    data['valid'][:17] = False
    data['wdl_valid'][20:26] = True
    if phase == 'ppg':
        data['delta_valid'][19:37] = True
    counts = (ppo.critic_counts(data) if phase == 'critic' else
              ppo.actor_counts(data, phase == 'ppg'))
    if phase == 'ppg':
        with torch.no_grad():
            z = model(data['packed'], data['oracle'], mode=FP32)
            anchor = ppo.logps(z, *ppo.legal_masks(data['packed']))

    def gradients(size):
        model.zero_grad(set_to_none=True)
        for i in range(0, len(data['valid']), size):
            b = {k: v[i:i+size] for k, v in data.items()}
            if phase == 'critic':
                loss, _ = ppo.critic_loss(model(b['u'], mode=FP32), b, counts)
            else:
                out = model(b['packed'], b['oracle'], mode=FP32)
                if phase == 'ppo':
                    loss, _ = ppo.ppo_loss(out, b, counts, .04, .008)
                else:
                    loss, _ = ppg.ppg_loss(out, b, counts, tuple(v[i:i+size] for v in anchor))
            loss.backward()
        return _model_grad(model)

    with precision(FP32):
        full, micro = gradients(len(data['valid'])), gradients(13)
    diff = (full-micro).abs()
    print('macro_grad', phase, 'max_abs', float(diff.max()), 'relative_inf',
          float(diff.max()/full.abs().max()), 'relative_l2', float(diff.norm()/full.norm()))
    assert diff.max() < 2.e-5 and diff.norm()/full.norm() < 2.e-4


def _hash_tensors(*tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _fingerprint(l):
    py, ns, cpu, gpu = random_state()
    return ([(k, opt.t, _hash_tensors(opt.vector(), opt.m, opt.v))
             for k, opt in l.optimizers.items()], l.rng, l.critic_rng, py,
            ns[0], ns[1].tobytes(), ns[2:], _hash_tensors(cpu, gpu))


def _small(real, **kwargs):
    a, c, _, x, y = real
    learner = Learner(deepcopy(a), deepcopy(c), macro_ticks=2, ppg_every=1,
                      actor_micro=12, critic_micro=16, **kwargs)
    return learner, _slice(x), _slice(y)


def test_optimizers_and_anchor(real, monkeypatch):
    l, x, y = _small(real)
    left, right, critic = l.actor_ppo_opt, l.actor_ppg_opt, l.critic_opt
    assert left.model is right.model and left.model is not critic.model
    assert len({v.data_ptr() for opt in l.optimizers.values() for v in (opt.m, opt.v)}) == 6
    capture = {}
    original = l._anchors

    def anchors(*args):
        ref = original(*args)
        capture['hash'] = _hash_tensors(*(t for group in ref for pair in group for t in pair))
        capture['anchor'] = ref
        capture['ppo'] = (left.t, _hash_tensors(left.m, left.v))
        capture['policy'] = _hash_tensors(left.vector())
        assert right.t == 0 and not right.m.any()
        return ref

    monkeypatch.setattr(l, '_anchors', anchors)
    metrics = l.update(x, y)
    print('mb0', metrics['mb0_k3'], 'ppg_kl', metrics['ppg_kl_heads'])
    assert max(metrics['mb0_k3']) < 1.e-4
    assert (left.t, right.t, critic.t) == (2, 2, 4)
    assert capture['ppo'] == (left.t, _hash_tensors(left.m, left.v))
    assert capture['policy'] != _hash_tensors(left.vector())
    assert _hash_tensors(*(v for g in capture['anchor'] for pair in g for v in pair)) == capture['hash']
    assert not torch.equal(left.m, right.m)
    assert metrics['ppg_steps'] == 2 and not any(metrics['rollback'].values())


@pytest.mark.parametrize('phase,kind', [
    ('ppo', 'kl'), ('ppo', 'nan'), ('ppo', 'inf'),
    ('ppg', 'kl'), ('ppg', 'nan'), ('ppg', 'inf'),
    ('critic', 'nan'), ('critic', 'inf')])
@pytest.mark.parametrize('compiled', [False, True])
def test_rollback(real, phase, kind, compiled, monkeypatch):
    l, x, y = _small(real, compile=compiled)
    assert l.update(dict(x), y)['ppg_steps'] == 2
    initial = _fingerprint(l)
    original = l._grad
    records = []
    groups = np.arange(4).reshape(2, 2)
    metrics = dict(critic_steps=0, ppg_steps=0, actor_steps=0)

    def injected(which, b, q, sch, anchors=None):
        assert which == phase
        records.append(_fingerprint(l))
        if len(records) == 2:
            random.random()
            np.random.rand()
            torch.rand(3)
            torch.rand(3, device='cuda')
            if kind != 'kl':
                p = next(l.optimizers[phase].model.parameters())
                handle = p.register_hook(lambda g: g*float(kind))
                try:
                    return original(which, b, q, sch, anchors)
                finally:
                    handle.remove()
        result = original(which, b, q, sch, anchors)
        if kind == 'kl' and len(records) == 2:
            # Deliberately violate the *post-step* KL gate on the real candidate.
            with torch.no_grad():
                l.actor.p['4_heads/wait_bias'].add_(30.)
        return result

    monkeypatch.setattr(l, '_grad', injected)
    if phase == 'critic':
        l._critic(y, l.schedule(), metrics)
    else:
        getattr(l, '_'+phase)(x, groups, l.schedule(), metrics)
    assert len(records) == 2
    assert l.rollbacks[phase] == 1 and l.rollbacks['nonfinite'] == int(kind != 'kl')
    assert records[1][0] != initial[0]
    assert _fingerprint(l) == (records[1] if phase == 'ppo' else initial)
    assert metrics['actor_steps'] == int(phase == 'ppo')
    assert metrics['ppg_steps'] == metrics['critic_steps'] == 0
    print('rollback exact', phase, kind)


def test_magnet(real, tmp_path):
    l, x, y = _small(real)
    off, xx, yy = _small(real, magnet='none')
    assert l.ema is off.ema is None
    assert 'ema' not in off.state_dict()
    state = random_state()
    prev = torch.are_deterministic_algorithms_enabled()
    # Match gradients and RNG under the same deterministic kernels as the trainer.
    try:
        torch.use_deterministic_algorithms(True)
        from crrlv2.training.learner import restore_random
        calls = []
        for model in (l.actor, off.actor):
            counter = []
            model.register_forward_hook(lambda *args, c=counter: c.append(1))
            calls.append(counter)
        l.update(x, y)
        expected = _fingerprint(l)
        restore_random(state)
        off.update(xx, yy)
        assert expected == _fingerprint(off)
        assert calls[0] == calls[1]
        from crrlv2.models.export import export_actor
        base = export_actor(tmp_path/'base.npz', l.actor, update=1)
        explicit = export_actor(tmp_path/'off.npz', off.actor, update=1)
        assert base['actor_sha256'] == explicit['actor_sha256']
    finally:
        torch.use_deterministic_algorithms(prev)
    alpha = .03
    z = torch.randn(7, 7, device='cuda', requires_grad=True)
    t = torch.randn(7, 4, 576, device='cuda', requires_grad=True)
    anchor = tuple(torch.randn_like(a, requires_grad=True).log_softmax(-1) for a in (z, t))
    lp = z.log_softmax(-1), t.log_softmax(-1)
    free = torch.ones(7, device='cuda', dtype=torch.bool)
    val = alpha*ppo.emagnet_fwd(anchor, lp, free, free.sum())
    gz, gt, ga = torch.autograd.grad(val, (z, t, anchor[0]), allow_unused=True)
    assert ga is None
    q = anchor[0].exp()
    torch.testing.assert_close(gz, alpha*(z.softmax(-1)-q)/7)
    torch.testing.assert_close(gt, alpha*q[:, 1:5, None]*(t.softmax(-1)-anchor[1].exp())/7)
    on, x, y = _small(real, magnet='emagnet_fwd', alpha=alpha)
    start = _hash_tensors(*on.ema.parameters())
    assert on.update(x, y)['ppo']['magnet'] >= 0.
    assert _hash_tensors(*on.ema.parameters()) != start
    assert all(p.grad is None for p in on.ema.parameters())


def test_real_cached_outputs_and_tick_order(real):
    from crrlv2.training.collector import _cache_expanded
    from crrlv2.training.learner import microbatches
    actor, _, _, x, y = real
    ticks = [41, 43, 42, 40]
    for data in (x,y):
        width = data['valid'].shape[0]*data['valid'].shape[2]
        small = list(microbatches(data, ticks, width//2))
        wide = list(microbatches(data, ticks, width*2))
        assert len(wide) == 2
        for k in data:
            assert torch.equal(torch.cat([b[k] for b in small]),torch.cat([b[k] for b in wide]))
    snapshot = deepcopy(actor).requires_grad_(False).eval()
    sample = next(microbatches(x, ticks, 24))
    ref = snapshot(sample['packed'], sample['oracle'])
    _cache_expanded(snapshot)
    out = snapshot(sample['packed'], sample['oracle'])
    assert torch.equal(ref.act,out.act) and torch.equal(ref.tile,out.tile)
    assert not hasattr(actor,'_rollout_weights')


@pytest.mark.parametrize('candidate,forced_tail', [(0,False),(1,False),(1,True)])
def test_post_step_every_macro(real, monkeypatch, candidate, forced_tail):
    """Inject after the real optimizer step with pre-step k3 far below the gate."""
    learner, x, _ = _small(real, magnet='emagnet_fwd')
    groups = [[0,1], [2,3], [0,1]]
    if forced_tail:
        groups[-1] = [4,5]
        x = {k:torch.cat((v,v[:,:2]),1) for k,v in x.items()}
        x['packed'][:,4:, :,176] = 0
        x['actions'][:,4:] = 0
        assert not ppo.legal_masks(x['packed'][:,4:])[0].any()
    grad = learner._grad
    before = []

    def fingerprint():
        return _fingerprint(learner), _hash_tensors(*learner.ema.parameters())

    def inject(*args):
        before.append(fingerprint())
        result = grad(*args)
        assert result['signal'] and result['good']
        assert np.all(np.asarray(result['k3']) < .75*np.array(ppo.KL_LIMITS))
        if len(before) == candidate+1:
            with torch.no_grad():
                learner.actor.p['4_heads/wait_bias'].add_(30)
        return result

    monkeypatch.setattr(learner, '_grad', inject)
    stats = {}
    learner._ppo(x, groups, learner.schedule(), stats)
    assert stats['actor_steps'] == candidate and len(before) == candidate+1
    assert learner.rollbacks['ppo'] == 1 and fingerprint() == before[-1]
    assert stats['k3_max'][0] == stats['ppo_rejected_k3'][0] > ppo.KL_LIMITS[0]
    print('post-step rejected', candidate, forced_tail, stats['k3_max'])
