"""Loss geometry, exact masks, clock alignment and unbiased probabilities."""
import math
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from crrl.models.critic import ValueOutput
from crrl.training import ppo,ppg
from crrl.training.learner import normalize_advantages
from crrl.training.returns import gae,compute_returns
from crrl.training.schedules import training_schedule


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
    x = torch.tensor([.001, .003, 29., 44.], device='cuda')
    adv, m = normalize_advantages(x, x < 1)
    torch.testing.assert_close(adv, x.new_tensor([-.05, .05, 0., 0.]))
    torch.testing.assert_close(m, x.new_tensor([2., .002, .001]))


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
    out = SimpleNamespace(act=z,tile=t,act_raw=z, zloss_act=z.new_zeros(4), zloss_tile=zt)
    lp = ppo.logps(out, opt, tiles)
    selected = ppo.selected(lp, actions)
    assert not selected[1:, 1].any()
    b['old_logp'] = selected.detach().clone()
    b['old_logp'][0] -= z.new_tensor([.5, -.45])
    n = ppo.actor_counts(b)
    # Both the played card and the activated ability had multiple legal options.
    assert n[:7].tolist() == [3, 1, 4, 6, 6, 1, 2]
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


def test_dual_emagnet_direction_and_gradients():
    u = torch.zeros(2, 3712, device='cuda', dtype=torch.int32)
    u[:, 1] = 65537
    u[:, 176] = 1
    u[:, 104] = 3
    masks = ppo.legal_masks(u)
    def output(x):
        z = torch.zeros(2, 7, device='cuda')
        t = torch.zeros(2, 4, 576, device='cuda')
        z[:, 0] = x
        t[:, 0, 1] = -x
        return SimpleNamespace(act=z.requires_grad_(), tile=t.requires_grad_())
    out = output(.2)
    lp = ppo.logps(out, *masks)
    actions = u.new_tensor([[1, 0], [1, 1]])
    b = dict(packed=u, actions=actions, adv=torch.zeros(2, device='cuda'),
             old_logp=ppo.selected(lp, actions).detach(), valid=u.new_ones(2).bool())
    with torch.no_grad():
        fast, slow = [ppo.logps(output(x), *masks) for x in (-.8, 1.1)]
    loss, parts = ppo.ppo_loss(out, b, ppo.actor_counts(b), 0., 0., ema=fast, alpha=.01,
                               slow_ema=slow, slow_alpha=.001, ppo_z_weight=0., card_uniform_kl_weight=0.)
    def joint(pair):
        a, t = pair
        return torch.cat((a[:, :1], a[:, 1:2]+t[:, 0, :2]), 1)
    ref = 0.
    for name, w, anchor in [('magnet', .01, fast), ('slow_magnet', .001, slow)]:
        expected = (joint(anchor).exp()*(joint(anchor)-joint(lp))).sum(1).mean()
        torch.testing.assert_close(parts[name], expected)
        ref = ref + w*expected
    torch.testing.assert_close(loss, ref)
    params = (out.act, out.tile)
    torch.testing.assert_close(torch.autograd.grad(loss, params, retain_graph=True),
                               torch.autograd.grad(ref, params))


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
    anchor = ppo.logps(SimpleNamespace(act=z,tile=t), opt, tile)
    z[0, 0] = np.log(2.)
    t[0, 0, 0] = np.log(3.)
    t[0, 1, 2] = np.log(4.)
    current = ppo.logps(SimpleNamespace(act=z,tile=t), opt, tile)
    sums, counts = ppg.ppg_kl_sums(anchor, current, opt, tile, valid)
    act = (np.log(2/3)+2*np.log(4/3))/3
    cell = (np.log(2/3)+np.log(2))/2+(2*np.log(2)+np.log(.5))/3
    assert counts.tolist() == [2, 3]
    torch.testing.assert_close(sums/counts, sums.new_tensor([act/2, cell/3]))


def test_weighted_diagnostics():
    from crrl.training.learner import _records
    rows = [dict(h_gate=.1, counts=[1], loss=.2, ev_sums=[1, 1, 1, 0, 0]),
            dict(h_gate=.9, counts=[3], loss=.6, ev_sums=[3, -1, 1, 0, .5])]
    result = _records(rows)
    assert result['wait_entropy'] == pytest.approx(.7)
    assert result['sample_counts']['free_decisions'] == 4
    assert result['loss'] == pytest.approx(.4)
    assert result['actor_value_explained_variance'] == pytest.approx(.75)



def test_zero_sum_gae_and_nonterminal_bootstrap():
    shape = (1,6,2)
    r = dict(done=np.zeros(shape,bool),fault=np.zeros(shape,bool),v=np.ones(shape)*.3,
             accepted=np.ones(shape+(2,),bool), winner=np.zeros(shape), episode_id=np.ones(shape),
             decision_index=np.broadcast_to((np.arange(6)//2)[None,:,None],shape),
             first_side=np.broadcast_to([0,1],shape),tail_v=np.ones((1,2,2))*.7)
    r['done'][:,4]=True
    r['winner'][:,4]=1
    targets = compute_returns(r)
    gamma=.9998
    np.testing.assert_allclose(targets.g[0,::2],[[gamma**2,-gamma**2],[gamma,-gamma],[1.,-1.]])
    np.testing.assert_allclose(targets.g[0,1::2,0],np.array([gamma**3,gamma**2,gamma])*.7)
    assert not np.allclose(targets.adv+r['v'],targets.g)


def test_21_bins_and_auxiliary_masks():
    x = torch.tensor([0.,.5,5.,9.5,10.],device='cuda')
    y = ppo.elixir_targets(x)
    assert y.shape==(5,21) and y.argmax(-1).tolist()==[0,1,10,19,20]
    torch.testing.assert_close(y,y.flip((0,1)))
    torch.testing.assert_close(y.sum(-1),torch.ones_like(x))
    # A bucket contains integrated probability, including truncated boundary mass.
    cdf = lambda t: .5 * (1 + math.erf(t / (.35 * math.sqrt(2))))
    assert y[0,0].item() == pytest.approx((cdf(.25)-cdf(-.25))/(cdf(10.25)-cdf(-.25)))
    assert y[2,10].item() == pytest.approx(cdf(.25)-cdf(-.25))
    def score(*shape):
        return torch.zeros(*shape,device='cuda',requires_grad=True)
    out=SimpleNamespace(value_logits=score(2,51),opp_deck_logits=score(2,124),
                        opp_cycle_logits=score(2,124,5),opp_elixir_logits=score(2,21),self_cycle_logits=None)
    b=dict(valid=x[:2]>=0,belief_valid=x[:2]==0,opp_elixir=x[:2],g=x[:2],
           opp_deck=score(2,124).detach(),opp_cycle=torch.full((2,124),-1,device='cuda'))
    b['opp_cycle'][0,:2]=torch.tensor([0,4],device='cuda')
    b['opp_deck'][:,:8]=1
    n=x.new_tensor([0,0,2,0,0,0,0,1,2])
    aux=ppo.auxiliary_losses(out,b,n)
    assert aux['opp_deck'].item()==pytest.approx(124*math.log(2)/8)
    assert aux['opp_cycle'].item()==pytest.approx(math.log(5))
    sum(aux[k] for k in ('value','opp_deck','opp_cycle','opp_elixir')).backward()
    assert out.value_logits.grad[1].abs().sum()>0
    for z in (out.opp_deck_logits,out.opp_elixir_logits,out.opp_cycle_logits):
        assert z.grad[0].abs().sum()>0 and not z.grad[1].any()
    assert not out.opp_cycle_logits.grad[:,2:].any()


def test_self_cycle_mask_is_independent_and_normalized_over_the_macro():
    z = torch.zeros((4,6), device='cuda', requires_grad=True)
    out = SimpleNamespace(value_logits=None, opp_deck_logits=None, opp_cycle_logits=None,
                          opp_elixir_logits=None, self_cycle_logits=z)
    b = dict(valid=torch.tensor([True,True,True,False],device='cuda'),
             self_cycle=torch.tensor([0,5,-1,1],device='cuda'),
             belief_valid=torch.zeros(4,device='cuda',dtype=torch.bool),
             actions=torch.zeros(4,2,device='cuda',dtype=torch.long),
             packed=torch.zeros(4,177,device='cuda',dtype=torch.int32))
    n = ppo.actor_counts(b)
    assert n[ppo.SELF_CYCLE] == 2 and n[ppo.BELIEF] == 0
    aux = ppo.auxiliary_losses(out,b,n)
    assert aux['self_cycle'].item() == pytest.approx(math.log(6))
    assert aux['self_cycle_accuracy'].item() == .5
    aux['self_cycle'].backward()
    assert z.grad[0,0] < 0 and z.grad[1,5] < 0 and not z.grad[2:].any()
    b['self_cycle'].fill_(-1)
    assert ppo.auxiliary_losses(out,b,ppo.actor_counts(b))['self_cycle'] == 0


def test_score_denominator_and_draw():
    x = torch.zeros(100,device='cuda')
    out = ValueOutput(x.new_zeros(100,51),x.new_zeros(100,1,requires_grad=True))
    valid = x==0
    known = valid.clone()
    known[1:]=False
    b=dict(valid=valid,win_loss_valid=known,win_loss=x.clone(),y=x,is_replay=known.clone())
    loss,terms=ppo.critic_loss(out,b,ppo.critic_counts(b))
    assert terms['win_loss'].item()==pytest.approx(math.log(2)/2.5)
    assert terms['replay_win_loss'].item()==pytest.approx(math.log(2))
    assert terms['replay_brier'].item()==pytest.approx(.25)
    loss.backward()
    assert out.win_loss.grad[0].item()==pytest.approx(.3*.5/2.5)
    assert not out.win_loss.grad[1:].any()
    b['win_loss'][0]=.5
    loss,_=ppo.critic_loss(out,b,ppo.critic_counts(b))
    assert not torch.autograd.grad(loss,out.win_loss)[0].any()
    b['win_loss'][0]=1.
    b['is_replay'].zero_()
    loss,terms=ppo.critic_loss(out,b,ppo.critic_counts(b))
    assert not terms['win_loss'] and not torch.autograd.grad(loss,out.win_loss)[0].any()


def test_schedule_and_exact_forward_kl():
    def sch(f):
        return training_schedule(40,f,120_000_000,elixir_prior_kl_weight=.04,
                                 tile_entropy_weight=.008,tile_entropy_mid_ratio=.25,tile_entropy_end_ratio=.0625)
    assert [sch(i)['beta_prior'] for i in (15_000_000,52_500_000,90_000_000)]==pytest.approx([.04,.02,0.])
    assert [sch(i)['beta_tile'] for i in (15_000_000,30_625_000,90_000_000)]==pytest.approx([.008,.002,.0005])
    a = torch.tensor([[.9,.1]],device='cuda')
    b = torch.tensor([[.3,.7]],device='cuda')
    torch.testing.assert_close(ppo.exact_kl(a.log(),b.log()),(a*(a/b).log()).sum(-1))
