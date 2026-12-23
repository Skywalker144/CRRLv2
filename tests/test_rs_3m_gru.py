"""Scale only the recurrent actor. Exercise the same native A1 paths as 10M."""
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import test_base_arms as base
import test_recurrent_spatial_gates as gates
import test_wave5_eval_knobs_arena as arena
from test_recurrent_spatial_gates import packet

from crrlv2 import probes
from crrlv2.env.decks import fixed
from crrlv2.models import registry as reg
from crrlv2.models._parameters import _actor_parameters
from crrlv2.models.primitives import BF16, COMPENSATED, FP32
from crrlv2.models.recurrent_state import GRU_WIDTHS, GRU_PROFILE, GRU_WIDTH
from crrlv2.profiles import load_profile
from crrlv2.publication import publish
from crrlv2.training import graphs, health
from crrlv2.training.trainer import _actions

NAME = 'rs_3m_gru'


@pytest.fixture(autouse=True,scope='module')
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def actor():
    return reg.build(NAME,seed=642,use_action_prior=False).eval()


def test_dimensions_and_init(actor):
    c = actor.cfg
    assert (c.d_ent,c.d_plan,c.ent_layers,c.plan_layers,c.ent_heads,c.plan_heads)==(192,192,2,2,4,4)
    assert (c.ent_ff,c.plan_ff,c.grid_c,c.c_tile)==(384,480,64,16)
    assert actor.deploy_count==3_023_549
    assert sum(w.numel() for w in actor.parameters())==3_089_469
    assert GRU_WIDTHS[GRU_PROFILE]==GRU_WIDTH==384 and GRU_WIDTHS[NAME]==160
    assert reg.PROFILES[-1]=='rs_10m_full'
    s = reg.initial_state(actor,2)
    assert s.h_inv.shape==(2,160) and not s.h_l.numel() and not s.h_r.numel()
    assert s.g_ema_slow.shape==s.g_ema_fast.shape==s.g_prev.shape==(2,32,18,24)
    assert not actor.p['gru/planner'].count_nonzero() and not actor.p['4_heads/wait_bias'].item()
    assert reg.build(NAME).p['4_heads/wait_bias'].item()==2.75
    expected = _actor_parameters(c,np.random.default_rng(642),use_action_prior=False)
    for key in expected.keys() & actor.p.keys():
        assert torch.equal(torch.from_numpy(expected[key]),actor.p[key]),key
    cfg = replace(load_profile(base.BASE2),profile=NAME,pool='fixed',deck='xbow')
    assert cfg.observation==reg.A1 and cfg.sequence_length==32
    with pytest.raises(ValueError,match='Strict Human-S0'):
        reg.build(NAME,use_oracle=True)


@torch.no_grad()
def test_previous_profiles(packet):
    # 4563bdd, seed 642. Pin architecture and initialization, compare logits
    # locally so floating-point CPU kernels need not match between machines.
    fingerprint = sha256()
    profiles = ('apex_6m','apex_10m','apex_18m_7way','apex_10m_echo',
                'rs_10m_grid32','rs_10m_ema','rs_10m_gru','anci_10m_full',
                'anci_v2_10m','anci_v2n_10m','anci_loop_10m','rs_10m_mem',
                'anci_10m_mem','rs_loop_10m','rs_10m_full')
    for name in profiles:
        actor = reg.build(name,observation=reg.A1,seed=642,mode=FP32)
        init = sha256()
        for key in sorted(actor.p):
            init.update(actor.p[key].numpy().tobytes())
        fingerprint.update(f'{name} {reg.layout_digest(name)} {init.hexdigest()}\n'.encode())
        y,s = reg.step(actor,packet,packet[:,:0],auxiliary=True)
        z,t = reg.step(actor.eval(),packet,packet[:,:0],auxiliary=False)
        assert torch.equal(y.act,z.act) and torch.equal(y.tile,z.tile),name
        if s is not None:
            gates.assert_state(s,t)
    assert fingerprint.hexdigest()=='468b4d9f5de9c9c938ea88e3c87cb2faa5f0019cf4056cc878b24cd363451cfc'


@pytest.mark.parametrize('gate',[
    gates.test_01_delay_isolation,gates.test_02_current_action_cannot_affect_current_outputs,
    gates.test_06_row_reset_gather_scatter,gates.test_10_hidden_isolation,
    gates.test_11_multistep_exact_z2,gates.test_12_symmetric_frame_preserves_history,
    gates.test_16_auxiliary_isolation],ids=lambda f:f.__name__)
def test_protocol(actor,packet,gate):
    gate(actor,packet)


def test_sequence(actor,packet,monkeypatch):
    gates.test_14_sequence_step_gradient_and_geometry(actor,packet,monkeypatch)


def test_publish_and_browser(actor,packet,tmp_path,monkeypatch):
    gates.test_15_v4_roundtrip_and_whitelist(actor,packet,tmp_path)
    monkeypatch.setattr(base,'GRU',NAME)
    base.test_browser_stale_keeps_original_echo_and_resets(tmp_path,monkeypatch)


def test_card_accounting():
    # Four environments, two additional self-play perspectives. The other
    # seat may be stale while our own submission was accepted.
    packed = torch.zeros((1,1,8,3712),dtype=torch.int32)
    actions = torch.tensor([[[[1,9],[4,1],[2,7],[1,9],[3,5],[5,0]]]],dtype=torch.int32)
    accepted = torch.ones((1,1,4,2),dtype=torch.bool)
    accepted[0,0,0,0] = False
    stale = ~accepted
    faults = torch.tensor([[[0,0,0,1]]])
    info = packed[:,:,:6,176:187:10]
    info[...,0] = 63
    info[...,1] = torch.tensor([90000,60000,71234,90000,80000,50000])
    names = probes.load_schema_v2().name_to_v2_card
    for i,slot in enumerate(actions[0,0,:,0]):
        card = 'Tesla' if i==2 else 'Fireball'
        packed[0,0,i,slot] = 65536+123  # display ID differs from base f22
        packed[0,0,i,384+32*slot+11] = torch.tensor(names[card]/256).view(torch.int32)>>16
    b = SimpleNamespace(actions=actions,packed=packed,accepted=accepted,stale_rejected=stale,
                        faults=faults,action_info=info,hand_cost_u16=torch.zeros(1,1,6,4))
    stats = _actions(b)
    assert stats['played']==5 and stats['play_by_card']=={'Fireball':[2,7.0],'Tesla':[1,7.1234]}
    plain = health.opening(dict(action_info=info.numpy(),accepted=(accepted|stale).numpy(),
                                actions=actions.numpy(),fault=faults.numpy()))
    assert plain['play_by_card']=={} and plain['played']==stats['played']
    actions.zero_()
    assert _actions(b)['play_by_card']=={}


def test_fixed_hand_ranks_only_deck_cards(monkeypatch):
    # An unconstrained ridge can give a hand card a negative score, while
    # every absent card has score zero on this fixed matchup.
    ids = fixed('xbow').card_ids
    deck = np.tile(np.isin(np.arange(1,125),ids),(2,1))
    hand = np.tile(np.isin(np.arange(1,125),ids[:4]),(2,1))
    data = dict(game=np.arange(2),deck=deck,hand=hand,bucket=np.zeros(2,int),
                elixir=np.ones(2),seen=hand,time=np.zeros(2),hidden=np.ones((2,1)),
                due=np.repeat(hand[:,None],3,axis=1))
    def predict(x,y,train,val):
        p = y[val].copy()
        if p.shape[1]>248:
            p[:,124:248] -= 2*deck[val]
        return p
    monkeypatch.setattr(probes,'_ridge',predict)
    scores = probes._belief_report({k:[v] for k,v in data.items()},[1,2],fixed_ids=ids)['hidden']
    assert scores['hand_ap']==scores['hand_f1']==1
    assert scores['hand_return_seconds']['20']['accuracy']==1


def test_fixed_cli(actor,tmp_path,capsys):
    path = publish(tmp_path,actor,0)
    args = [str(path),'--pool','fixed','--deck','xbow','--work-dir',str(tmp_path),
            '--device','cpu','--openings','3','--steps','64','--workers','1',
            '--probes','memory_zeroing','belief_probe']
    probes.main(args)
    report = json.loads(capsys.readouterr().out)
    assert json.loads((tmp_path/'probes.json').read_text())==report
    data = report['pools']['fixed']
    assert data['deck']=='xbow' and data['decks']==[[list(fixed().card_ids)]*2]*3
    assert data['memory']['macro']['applicable']
    for key in ('planner','hidden'):
        scores = data['linear_belief']['obs_truth'][key]
        assert scores['recall_at_8']==1 and 0<=scores['hand_ap']<=1 and 0<=scores['hand_f1']<=1
        assert np.isfinite(scores['elixir']['mae'])
        assert all(item['samples']==0 for item in scores['hand_return_seconds'].values())
    with pytest.raises(ValueError):
        probes.run_probes(path,tmp_path,pool='fixed',deck='unknown')
    with pytest.raises(ValueError,match='holdout'):
        probes.run_probes(path,tmp_path,pool='fixed',seed=97300)


@pytest.mark.cuda
@pytest.mark.parametrize('mode',[BF16,COMPENSATED])
def test_cuda_eval_graph(tmp_path,mode):
    arena.test_cuda_graph_switch_reset_padding(tmp_path,arena._trajectory(60),NAME,mode)


@pytest.mark.cuda
def test_cuda_capture_survives_cyclic_gc():
    import gc
    from weakref import ref
    from crrlv2.cuda_graph import capture

    x = torch.ones(10,device='cuda')
    previous,_ = capture(lambda: x.sum(),warmup=1)
    owner = ref(previous)
    cycle = [previous]
    cycle.append(cycle)
    del previous
    def forward():
        nonlocal cycle
        if torch.cuda.is_current_stream_capturing():
            del cycle
            gc.collect()
            assert owner() is not None
        return x.sum()
    graph,out = capture(forward,warmup=1)
    assert owner() is None
    x.fill_(3.)
    graph.replay()
    assert out.item()==30.


@pytest.mark.cuda
def test_cuda_graph_bptt32(packet):
    m = gates.wake(reg.build(NAME,seed=642)).cuda()
    u = packet[:2,None].repeat(1,32,1).cuda()
    b = dict(packed=u,reset=torch.zeros((2,32),dtype=torch.bool,device='cuda'))
    def step(batch):
        x = batch['packed']
        out,s = reg.forward_sequence(m,x,None,actions=x.new_zeros((2,32,2)),
                                      reset_before=batch['reset'],auxiliary=True)
        grad, = torch.autograd.grad(out.aux_val[:,-1,0].sum(),m.p['gru/inv/h'])
        return out.act.detach(),out.tile.detach(),s.h_inv.detach(),grad
    graph = graphs._Graph(step,b)
    for t in (0,15):
        b['reset'][0,t] = True
        eager = step(b)
        assert eager[-1].abs().sum()>0
        assert all(torch.equal(x,y) for x,y in zip(eager,graph.replay(b)))


@pytest.mark.cuda
def test_cuda_resume_twins(tmp_path,monkeypatch):
    recipe = tmp_path/'small'
    recipe.mkdir()
    (recipe/'run.cfg').write_text(f'@include "{base.BASE2}/run.cfg"\n[run]\nprofile={NAME}\n'
        '[rollout]\npool=fixed\ndeck=xbow\n[league]\nopponent_sampling=balanced\nsharp_frac=0\n'
        '[learner]\nbelief_label_clock=obs\nopt_entropy_mode=chain_card\nopt_entropy_beta=0.006\n')
    monkeypatch.setattr(base,'BASE2',recipe)
    base.test_cuda_base_resume_twins(tmp_path,recipe)
