"""Conditional exploration must not push on WAIT or abilities."""
import numpy as np
import pytest
import torch
from types import SimpleNamespace
from crrlv2.training import ppo
from crrlv2.policy import centered_soft_cap


def _entropy_case(device):
    # Empty, ability only, one playable card + ability, two and four cards.
    x = torch.zeros(5,3712,dtype=torch.int32,device=device)
    x[:,1:5] = 65537
    x[:,104:176:18] = 3
    x[:,176] = torch.tensor([0,16,17,51,63],device=device)
    raw = torch.arange(35,device=device,dtype=torch.float).reshape(5,7).sin().requires_grad_()
    return x,raw


def _regularizer(packed,raw,beta,uniform):
    opt,tile = ppo.legal_masks(packed)
    mask = torch.cat((torch.ones_like(opt[:,:1]),opt),1)
    act,z = centered_soft_cap(raw,mask,8.,zloss_thresh=6.)
    out = SimpleNamespace(act=act,tile=raw.new_zeros(len(raw),4,576),zloss_act=z,
                       zloss_tile=raw.new_zeros(len(raw),4),act_raw=raw)
    b = dict(packed=packed,valid=mask[:,0],adv=z.detach()*0,
             actions=packed[:,:2]*0,old_logp=act[:,:2].detach()*0)
    loss,terms = ppo.ppo_loss(out,b,ppo.actor_counts(b),0.,0.,full_elixir_leak_weight=0.,
                              card_entropy_weight=0. if uniform else beta,
                              card_uniform_kl_weight=beta if uniform else 0.)
    key = 'weighted_card_uniform_kl' if uniform else 'chain_card_entropy'
    return terms.get(key,raw.new_zeros(())),loss


@pytest.mark.cuda
def test_chain_exact_entropy_raw_gradient_and_singletons():
    packed,raw = _entropy_case('cuda')
    h,loss = _regularizer(packed,raw,.006,False)
    g, = torch.autograd.grad(h,raw)
    assert g.isfinite().all() and not g[:3].any()
    assert not g[:,[0,5,6]].any() and g[3:,1:5].abs().sum()>0
    opt,_ = ppo.legal_masks(packed)
    act,_ = centered_soft_cap(raw,torch.cat((torch.ones_like(opt[:,:1]),opt),-1),8.)
    expected = 0.
    for i,k in ((3,2),(4,4)):
        p = act[i,1:1+k].softmax(-1)
        expected -= act[i].softmax(-1)[1:5].sum()*(p*p.log()).sum()/np.log(k)
    torch.testing.assert_close(h,expected/4)
    assert loss.isfinite()


@pytest.mark.cuda
def test_uniform_kl_exact_value_sign_and_gradient_isolation():
    packed,raw = _entropy_case('cuda')
    kl,loss = _regularizer(packed,raw,.002,True)
    _,neutral = _regularizer(packed,raw,0.,True)
    opt,_ = ppo.legal_masks(packed)
    mask = torch.cat((torch.ones_like(opt[:,:1]),opt),-1)
    # Independent reference using uniform targets and explicit legal slices.
    stopped = torch.where(raw.new_tensor([1,0,0,0,0,1,1]).bool(),raw.detach(),raw)
    act,_ = centered_soft_cap(stopped,mask,8.)
    expected = 0.
    for i,k in ((3,2),(4,4)):
        p = act[i,1:1+k].softmax(-1)
        expected += act[i].detach().softmax(-1)[1:5].sum()*(-p.log().mean()-np.log(k))/np.log(k)
    expected = expected/4
    torch.testing.assert_close(kl,expected)
    torch.testing.assert_close(loss,neutral+.002*kl)
    assert kl > 0 and loss > neutral
    g, = torch.autograd.grad(kl,raw)
    torch.testing.assert_close(g,torch.autograd.grad(expected,raw)[0])
    assert torch.isfinite(g).all() and not g[:3].any() and not g[:,[0,5,6]].any()
    assert not g[3,3:5].any() and g[3:,1:5].abs().sum()>0
    # A rare card still receives a restoring gradient, even if WAIT is sampled.
    x = torch.zeros_like(raw)
    x[4,1] = -6
    x.requires_grad_()
    k,_ = _regularizer(packed,x,.002,True)
    grad, = torch.autograd.grad(k,x)
    assert grad[4,1] < -.01 and not grad[:4].any()


@pytest.mark.cuda
@pytest.mark.parametrize('uniform',[False,True])
def test_cuda_chain_graph_exact(uniform):
    from crrlv2.training.graphs import _Graph
    packed,raw = _entropy_case('cuda')
    def step(b):
        x = b['raw'].detach().requires_grad_()
        h,loss = _regularizer(b['packed'],x,b['beta'],uniform)
        return h,loss,torch.autograd.grad(loss,x)[0]
    b = dict(packed=packed,raw=raw.detach(),beta=raw.new_tensor(.006))
    graph = _Graph(step,b)
    for value in (.006, .001, 0.):
        b['beta'].fill_(value)
        assert all(torch.equal(x,y) for x,y in zip(graph.replay(b),step(b)))
