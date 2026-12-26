"""Raw Actor contract and antisymmetry of the privileged value heads."""
import numpy as np
import pytest
import torch

from crrlv2.env.engine import CrSimVecEnvV2
from crrlv2.env.decks import fixed
from crrlv2.models import DualLaneCritic, registry
from crrlv2.models._parameters import AUX_DIMS, AUX_KEYS
from crrlv2.models.distribution import hl_targets
from crrlv2.policy import distribution,legal_masks
from crrlv2.training.learner import AdamW


@pytest.fixture(scope="module")
def inputs():
    with CrSimVecEnvV2(2,include_privileged=True) as env:
        for i in range(2):
            env.set_env_decks(i, fixed(),fixed('hog-cycle'))
            env.set_env_next_seed(i, 8101+i)
        env.reset()
        z=np.zeros(2,np.int32)
        for _ in range(26):
            env.step_v4(z,z,z,z)
        def take(private, board=False):
            packet = env.pack_v4(include_privileged=private, board=board).packed.copy()
            return torch.from_numpy(packet.view(np.int32)).cuda()
        return take(False), take(True).view(2,2,-1), take(False,True)


@pytest.mark.parametrize("profile",registry.PROFILES)
def test_actor(inputs,profile):
    u = inputs[2] if registry.is_board(profile) else inputs[0]
    model=registry.build(profile,enabled_aux=AUX_DIMS).cuda()
    params = registry.parameter_map(model)
    if profile in registry.VARIANTS:
        with pytest.raises(ValueError, match='WAIT'):
            registry.build(profile, wait_bias_init=1.)
    else:
        wait = ('readout.wait_bias' if profile == 'board_tf_v2' else
                'readout.wait.bias' if registry.is_board(profile) else '4_heads/wait_bias')
        assert params[wait].item() == 0.
    b=len(u)
    state=model.initial_state(b,u.device)
    assert isinstance(state,dict) and all(x.size(0)==b for x in state.values())
    reset=torch.ones(b,1,dtype=torch.bool,device=u.device)
    raw,next_state=model(u[:,None],state,state['echo'][:,None],reset,AUX_DIMS)
    for key,shape in dict(action=(7,),tile=(4,576),value=(51,),opp_deck=(124,),
                          opp_cycle=(124,5),opp_elixir=(21,),self_cycle=(6,)).items():
        x=getattr(raw,key+'_logits')
        assert x.shape==(b,1,*shape) and x.isfinite().all()
    assert next_state.keys()==state.keys()
    p=distribution(raw.flatten_time(),u)
    opt,tile=legal_masks(u)
    assert torch.all(p.act[:,1:][~opt] < -1e6)
    assert torch.all(p.act[:,1:][opt].abs()<=8.)
    assert torch.all(p.tile[tile].abs()<=10.)
    assert torch.all(p.tile.masked_select(~tile) < -1e6)
    assert torch.all(raw.tile_logits.abs()<1.e6)
    sum(x.square().mean() for k,x in vars(raw).items() if k.endswith('_logits')).backward()
    heads = set(params) - registry.public_parameter_keys(model)
    if registry.is_board(profile):
        assert {k.split('.')[1] for k in heads} == set(AUX_DIMS)
    else:
        assert heads == AUX_KEYS
    for key in heads:
        assert params[key].grad.isfinite().all() and params[key].grad.abs().sum()>0
    pure=registry.build(profile).cuda()
    only = registry.parameter_map(pure)
    assert not (set(only)&heads)
    assert all(torch.equal(x,params[k]) for k,x in only.items())
    with torch.no_grad():
        q,_=registry.step(pure,u)
        assert torch.equal(p.act,q.act) and torch.equal(p.tile,q.tile)
        assert all(v is None for k,v in vars(q).items() if k.endswith('_logits'))


def test_self_cycle_ablation_preserves_initialization():
    base = registry.build('rs_3m_gru', seed=642, enabled_aux=AUX_DIMS.keys() - {'self_cycle'})
    extra = registry.build('rs_3m_gru', seed=642, enabled_aux=AUX_DIMS)
    assert set(extra.p) - set(base.p) == {'aux/self_cycle'}
    assert all(torch.equal(x, extra.p[k]) for k, x in base.p.items())


def test_phase_exclusive_head_unchanged():
    model=registry.build("rs_3m_gru",enabled_aux={"value","opp_cycle"}).cuda()
    opt=AdamW(model,enabled_aux={"value"},adam_weight_decay=.1)
    frozen=model.p['aux/opp_cycle'].detach().clone()
    updated=model.p['aux/value'].detach().clone()
    opt.step(.1)
    assert torch.equal(model.p['aux/opp_cycle'],frozen)
    assert not torch.equal(model.p['aux/value'],updated)


def test_value(inputs):
    _,pair,_=inputs
    critic=DualLaneCritic(seed=103).cuda()
    a,b=critic(pair),critic(pair.flip(1))
    assert a.value_main_51.shape==(2,51) and a.win_loss.shape==(2,1)
    assert torch.equal(a.value_main_51,b.value_main_51.flip(-1))
    assert torch.equal(a.value,-b.value) and torch.equal(a.win_loss,-b.win_loss)
    assert a.value.abs().max()<=1
    torch.testing.assert_close(a.win_loss.sigmoid()+b.win_loss.sigmoid(),torch.ones_like(a.win_loss))
    a.value.sum().backward()
    assert all(x.grad is None or x.grad.isfinite().all() for x in critic.parameters())
    target=hl_targets(a.value)
    torch.testing.assert_close(target,hl_targets(-a.value).flip(-1),atol=3e-6,rtol=1e-5)
