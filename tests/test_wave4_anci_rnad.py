"""ANCI geometry, policy isolation, reference transactions and frozen A1 imports."""
from dataclasses import asdict, replace
import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2 import autoelo, eval_suite, evaluation
from crrlv2.env.decks import fixed
from crrlv2.env.engine import vector
from crrlv2.env.reaction import Reaction
from crrlv2.env.schema import ROOT
from crrlv2.models import DualLaneCritic, anci, registry, world_model
from crrlv2.models.primitives import BF16, FP32
from crrlv2.models.recurrent_state import mirror_state, mirror_echo, reset_rows
from crrlv2.models.symmetry import even_hands, mirror_public, mirror_tiles
from crrlv2.probes import run_probes
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config
from crrlv2.publication import policy, publish, exploiter_weights
from crrlv2.training import (Collector, League, Learner, TerminalReplay, checkpoint,
                             prepare_targets, ppo, sequences)
from crrlv2.training.learner import microbatches

# Reuse Wave 3's real two-bank transition fixture, including public actions,
# hidden labels and independent engine truth before and after the first play.
from test_world_model_and_probes import batch, trace

NAME = anci.PROFILE
BASE = 'rs_10m_full'
SMOKE = ROOT/'configs/human_s0_smoke'
CONFIGS = ROOT/'configs/wave4'


@pytest.fixture(scope='module',autouse=True)
def deterministic():
    old,n = torch.are_deterministic_algorithms_enabled(),torch.get_num_threads()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(old)
    torch.set_num_threads(n)


@pytest.fixture(scope='module')
def frame():
    deck = fixed('GoblinBarrel Fireball Tesla Poison Ghost Knight Archer Skeletons'.split())
    with vector(2) as env:
        for i in range(2):
            env.set_env_decks(i,deck,deck)
            env.set_env_next_seed(i,3)
        env.reset()
        z = np.zeros(2,np.int32)
        for _ in range(18):
            env.step_v4(z,z,z,z,oracle_mode=0,include_privileged=False,strict_human_obs=True)
        pkt = env.pack_v4(oracle_mode=0,include_privileged=False,strict_human_obs=True)
        return torch.from_numpy(pkt.packed.copy().view(np.int32))


def assert_state(a,b):
    for key,v in vars(a).items():
        assert torch.equal(v,getattr(b,key)),key


@torch.no_grad()
def active(seed=642,mode='legacy'):
    actor = registry.build(NAME,seed=seed,aux_mode=mode)
    gen = torch.Generator().manual_seed(922)
    for k in (*anci.ZERO,'gru/grid','gru/planner','echo/tile','echo/decision'):
        actor.p[k].normal_(0,.03,generator=gen)
    return actor


def test_cold_start_preserves_every_proposal_and_state(frame):
    actor = registry.build(NAME,seed=99,use_action_prior=False)
    base = registry.build(BASE,seed=99,use_action_prior=False)
    assert 11_200_000<=actor.deploy_count<=11_800_000
    assert all(torch.equal(t,actor.p[k]) for k,t in base.p.items())
    assert all(not actor.p[k].any() for k in anci.ZERO)
    assert set(actor.p)==registry.training_parameter_keys(actor)
    assert set(anci.shapes(actor.cfg))<=registry.public_parameter_keys(actor)
    assert registry.state_schema(actor)==registry.state_schema(base)
    assert registry.layout_digest(actor)!=registry.layout_digest(base)
    a,sa = actor.step(frame,None,auxiliary=True)
    with torch.no_grad():
        b,sb = base.step(frame,None,auxiliary=True,exact_z2=True)
    for key,t in vars(a).items():
        if isinstance(t,torch.Tensor):
            assert torch.equal(t,getattr(b,key)),key
    assert_state(sa,sb)
    (a.act[:,0].sum()+a.tile.masked_fill(a.tile< -100,0).square().mean()).backward()
    for key in anci.ZERO:
        assert actor.p[key].grad.abs().sum()>0


def test_geometry_topk_and_full_gradient():
    legal = torch.zeros(1,4,576,dtype=torch.bool)
    legal[0,1,19] = True
    legal[0,2,51:56] = True
    legal[0,3,60:140] = True
    even = torch.tensor([[False,True,False,False]])
    score = torch.arange(576,dtype=torch.float32).repeat(1,4,1).requires_grad_()
    index,mask,xy = anci.candidates(score,legal,even)
    assert mask.sum(-1).tolist()==[[0,1,5,anci.K]]
    assert torch.equal(xy[0,1,0],torch.tensor([-8.,1.]))
    assert torch.equal(xy[0,3,0],torch.tensor([4.5,7.5]))
    assert not xy[~mask].any()
    entities = torch.tensor([[[-2.,4.5],[1.,1.],[float('nan'),-99.]]])
    ok = torch.tensor([[True,True,False]])
    points = xy.flatten(1,2)
    pair = anci.relative_geometry(points,entities,ok)
    flip = torch.tensor([-1.,1.])
    assert torch.equal(pair,anci.relative_geometry(points*flip,entities*flip,ok))
    assert not pair[:,:,2].any() and pair.isfinite().all()
    dx,dy = -6.,-3.5
    r2 = dx*dx+dy*dy
    np.testing.assert_allclose(pair[0,anci.K,0].numpy(),[6/18,dy/32,r2**.5/32,
        np.exp(-r2/4),np.exp(-r2/16),np.tanh(4*16/81),1],rtol=1.e-6)
    actor = active()
    inputs = torch.randn(1,4,576,actor.cfg.c_tile,requires_grad=True)
    dec = torch.randn(1,24,actor.cfg.d_plan)
    bank = torch.randn(1,3,2*anci.WIDTH)
    def review(local,enabled=True):
        return anci.review(score,local,legal,dec,even,~even,bank,entities,ok,
                           lambda x,k:x@actor.p[k],FP32,enabled)
    corrected,card = review(inputs)
    assert not card[0,0].any()
    selected = torch.zeros_like(legal).scatter_(2,index,mask)
    assert torch.equal(corrected[~selected],score[~selected])
    other,alternate = review(inputs.masked_fill(~legal[...,None],1.e4))
    assert torch.equal(corrected,other) and torch.equal(card,alternate)
    corrected.sum().backward()
    assert torch.equal(score.grad,torch.ones_like(score))
    assert inputs.grad[~selected].count_nonzero()==0 and inputs.grad[selected].abs().sum()>0
    blank,c = review(inputs,torch.tensor([False]))
    assert torch.equal(blank,score) and not c.any()


@torch.no_grad()
def test_nonzero_residual_history_ties_even_and_privacy(frame):
    actor = active().eval()
    u = frame
    assert torch.equal(u,mirror_public(u,u[:,:0])[0])
    assert (even_hands(u)&ppo.legal_masks(u)[0][:,:4]).any()
    # Force an exact top-K cutoff tie at every legal location, including even cards.
    actor.p['4_heads/tile_local'].zero_()
    actor.p['4_heads/home_half'].zero_()
    blank = Reaction().push(u.numpy().view(np.uint32),None).packed
    blank = torch.from_numpy(blank.view(np.int32))
    asymmetric = u.clone()
    asymmetric[:,192] = (asymmetric[:,192]&-65536)|3200
    s = t = None
    for j,x in enumerate((blank,u,asymmetric,u,u)):
        flipped = mirror_public(x,x[:,:0])[0]
        noisy = flipped.clone()
        for a,b in ((88,104),(366,384),(3200,3712)):
            noisy[:,a:b] ^= 0x7fffffff
        noisy[:,40:88] ^= 0x7ff80000
        y,s = actor.step(x,None,s,exact_z2=True)
        z,t = actor.step(noisy,None,t)  # deployment default must also canonicalize
        assert torch.equal(y.act,z.act)
        assert torch.equal(y.tile,mirror_tiles(z.tile,even_hands(x)))
        assert_state(s,mirror_state(t))
        if j<=1:
            assert not s.orientation.any()
            assert torch.equal(y.tile,mirror_tiles(y.tile,even_hands(x)))
        else:
            assert s.orientation.all()
        if j==1:
            base,_ = actor.step(u,None,exact_z2=True,anci_residual=False)
            assert not torch.equal(y.tile,base.tile)
        chosen = torch.zeros((len(x),2),dtype=torch.int32)
        if j>=2:
            chosen[:,0] = even_hands(x).int().argmax(1)+1
            chosen[:,1] = 43
        s = registry.record_action(s,x,chosen)
        t = registry.record_action(t,flipped,mirror_echo(s.echo)[:,:2])
        assert_state(s,mirror_state(t))
    mask = torch.tensor([True,False,True,False])
    cleared = reset_rows(s,mask)
    for k,v in vars(cleared).items():
        assert not v[mask].any() and torch.equal(v[~mask],getattr(s,k)[~mask])
    a,h = actor.step(u,None,s,reset_before=mask,exact_z2=True)
    b,q = actor.step(u,None,None,exact_z2=True)
    assert torch.equal(a.tile[mask],b.tile[mask]) and torch.equal(a.act[mask],b.act[mask])
    for k,v in vars(h).items():
        assert torch.equal(v[mask],getattr(q,k)[mask])


def test_sequence_nonzero_residual_causality_and_gradient(frame,monkeypatch):
    actor = active()
    b,k = 2,16
    u = frame[:b,None].repeat(1,k,1)
    u[:,1::2,192] = (u[:,1::2,192]&-65536)|4200
    actions = u.new_zeros(b,k,2)
    actions[:,::3] = actions.new_tensor([3,29])
    initial = registry.initial_state(actor,b)
    initial.h_inv.requires_grad_()
    resets = torch.zeros((b,k),dtype=torch.bool)
    resets[0,5] = True
    monkeypatch.setattr(torch.nn.functional,'unfold',lambda *a,**kw:pytest.fail('im2col'))
    out,state = registry.forward_sequence(actor,u,None,initial,actions=actions,
                                          reset_before=resets,mode=FP32)
    with torch.no_grad():
        s = initial
        for i in range(k):
            y,s = actor.step(u[:,i],None,s,mode=FP32,reset_before=resets[:,i])
            torch.testing.assert_close(y.tile,out.tile[:,i],atol=4.e-5,rtol=4.e-5)
            torch.testing.assert_close(y.act,out.act[:,i],atol=4.e-5,rtol=4.e-5)
            s = registry.record_action(s,u[:,i],actions[:,i])
        for name,v in vars(s).items():
            torch.testing.assert_close(v,getattr(state,name),atol=3.e-5,rtol=3.e-5)
        changed = actions.clone()
        changed[:,-1] = 0
        other,after = registry.forward_sequence(actor,u,None,initial,actions=changed,
                                                reset_before=resets,mode=FP32)
        assert torch.equal(out.act,other.act) and torch.equal(out.tile,other.tile)
        assert not torch.equal(after.echo,state.echo)
        future = u.clone()
        future[:,9:,192] ^= 512
        shifted,_ = registry.forward_sequence(actor,future,None,initial,actions=actions,
                                               reset_before=resets,mode=FP32)
        assert torch.equal(shifted.tile[:,:9],out.tile[:,:9])
        assert torch.equal(shifted.act[:,:9],out.act[:,:9])
    (out.act[:,-1,0].sum()+out.tile[:,-1].masked_fill(out.tile[:,-1]< -100,0).square().mean()).backward()
    for name in ('anci/evolve/qkv','anci/geometry','anci/review1/kv','anci/planner',*anci.ZERO):
        grad = actor.p[name].grad
        assert grad is not None and grad.isfinite().all() and grad.abs().sum()>0,name
    assert not initial.h_inv.grad[0].any() and initial.h_inv.grad[1].abs().sum()>0


def test_delayed_frame_and_proposal_only(frame):
    actor = active().eval()
    streams = Reaction(),Reaction()
    now = frame.numpy().view(np.uint32).copy()
    for delay in streams:
        delay.push(now,None)
    altered = now.copy()
    altered[:,192] ^= 1000
    x,y = (torch.from_numpy(stream.push(data,None).packed.view(np.int32))
           for stream,data in zip(streams,(now,altered)))
    with torch.no_grad():
        full,state = actor.step(x,None)
        enable = torch.tensor([True,False,True,False])
        mixed,control = actor.step(y,None,anci_residual=enable)
        base,history = actor.step(y,None,anci_residual=False)
    assert_state(state,control)
    assert_state(state,history)
    for key in ('act','tile'):
        a,b,c = [getattr(obj,key) for obj in (full,mixed,base)]
        assert not torch.equal(a,c)
        assert torch.equal(a[enable],b[enable]) and torch.equal(c[~enable],b[~enable])


def learner_config(mode='legacy',magnet='none',graphs=False):
    return replace(load_profile(SMOKE),profile=NAME,aux_mode=mode,actor_micro=96,mode=magnet,
                   refresh_updates=2,cuda_graphs=graphs,fast_data=True,fast_embedding=True,
                   actor_value_distill=False,ppg_every=1)


@pytest.mark.parametrize('mode',world_model.MODES[1:])
def test_world_loss_and_public_snapshot(tmp_path,batch,frame,mode):
    cfg = learner_config(mode)
    actor = active()
    learner = Learner(actor,DualLaneCritic(seed=42),**cfg.learner())
    x = prepare_targets(batch,TerminalReplay(),seed=9,fast_data=True,aux_mode=mode,
                        spr_ema=learner.spr_ema)[0]
    ticks = np.arange(0,32,2)
    ref = learner._anchors(x,[ticks])[0]
    record = learner._grad('ppg',x,ticks,learner.schedule(),ref)
    assert record['good'] and record['aux_loss']>0
    if mode in world_model.SPR:
        assert record['spr']>0 and 'aux_wm/anci_future' in actor.p
    if mode in world_model.BELIEF:
        assert record['cycle_ce']>0
    path = publish(tmp_path,actor,2)
    doc = json.loads(path.with_suffix('.json').read_text())
    assert doc['architecture']==NAME and doc['layout_sha256']==registry.layout_digest(NAME)
    with np.load(path) as z:
        assert set(z.files)==registry.public_parameter_keys(NAME)
        assert not any(key.startswith(world_model.PREFIXES) for key in z.files)
    loaded = policy(path,'cpu',BF16).model
    with torch.no_grad():
        a,old = actor.step(frame,None,auxiliary=True)
        b,new = loaded.step(frame,None,auxiliary=False)
    assert torch.equal(a.act,b.act) and torch.equal(a.tile,b.tile)
    assert_state(old,new)


def test_rnad_config_and_prior_identity():
    cfg = load_profile(CONFIGS/'anci_10m_rnad.cfg')
    assert cfg.mode=='rnad' and cfg.refresh_updates==50 and cfg.learner()['refresh_updates']==50
    for x in (0,-1,True,3.5):
        with pytest.raises(ValueError):
            replace(cfg,refresh_updates=x)
    legacy = load_profile(ROOT/'configs/wave2_fast/rs_10m_full.cfg')
    saved = asdict(legacy)
    saved.pop('refresh_updates')
    assert effective_config(legacy,saved)==saved
    assert effective_config(replace(legacy,refresh_updates=2),saved)!=saved


def flat(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach()


def test_rnad_rejected_transaction_and_clock(batch,monkeypatch,tmp_path):
    # Only CUDA RNG calls are substituted in this CPU optimizer test.
    monkeypatch.setattr(torch.cuda,'get_rng_state',lambda:None)
    monkeypatch.setattr(torch.cuda,'set_rng_state',lambda _:None)
    cfg = learner_config('legacy','rnad')
    learner = Learner(active(),DualLaneCritic(seed=9),**cfg.learner())
    a = prepare_targets(batch,TerminalReplay(),seed=932,fast_data=True)[0]
    q = np.arange(0,32,2)
    assert flat(learner.actor).equal(flat(learner.ema))
    assert not learner.ema.training and not any(p.requires_grad for p in learner.ema.parameters())
    with torch.no_grad():
        learner.actor.p['4_heads/wait_bias'].add_(.4)
        b, = microbatches(a,q,96)
        a['old_logp'][:,q] = ppo.selected(learner._logp(learner.actor,b),b['actions']).view(1,3,16,2).transpose(1,2)
    frozen = flat(learner.ema)
    stats = {}
    learner._ppo(a,[q],learner.schedule(),stats)
    assert stats['actor_steps']==1 and stats['ppo']['magnet']>0
    assert torch.equal(frozen,flat(learner.ema))
    learner.update_index = 1
    assert not learner._refresh_reference()
    before = flat(learner.actor)
    original = learner._score
    def reject(*args):
        learner.ema.p['anci/tile'].fill_(42.)
        return np.ones(3)
    monkeypatch.setattr(learner,'_score',reject)
    learner._ppo(a,[q],learner.schedule(),{})
    assert learner.rollbacks['ppo']==1
    assert torch.equal(flat(learner.ema),frozen) and torch.equal(flat(learner.actor),before)
    monkeypatch.setattr(learner,'_score',original)
    checkpoint.save(tmp_path,dict(learner=learner.state_dict()),update=1,
                    config=asdict(cfg),hashes={},summary={})
    addresses = [p.data_ptr() for p in learner.ema.parameters()]
    learner.update_index = 2
    assert learner._refresh_reference() and torch.equal(flat(learner.ema),before)
    assert [p.data_ptr() for p in learner.ema.parameters()]==addresses
    state,info = checkpoint.load(tmp_path,mapped=True)
    learner.load_state_dict(state['learner'])
    assert learner.update_index==info['update']==1 and torch.equal(flat(learner.ema),frozen)
    assert not learner._refresh_reference()
    damaged = dict(state['learner']['ema'])
    damaged['4_heads/wait_bias'] = np.array([np.nan],np.float32)
    with pytest.raises(ValueError,match='periodic reference'):
        learner.load_state_dict(dict(state['learner'],ema=damaged))
    with pytest.raises(ValueError,match='schedule'):
        learner.load_state_dict(dict(state['learner'],rnad_refresh_updates=3))


@pytest.mark.parametrize('name',['apex_10m',BASE,NAME])
def test_a1_exploiter_exact_public_and_zero_private(name,tmp_path,frame):
    source = registry.build(name,seed=60,observation=registry.A1)
    target = registry.build(name,seed=87,observation=registry.A1,
                            aux_mode='legacy' if name=='apex_10m' else 'hybrid')
    path = publish(tmp_path,source,50)
    live = flat(target)
    league = League(642,4)
    oid = league.register_exploiter(path,target)
    assert league.snapshots[oid]['kind']=='exploiter' and league.snapshots[oid]['version']==50
    tree = league.weights(oid)
    assert set(tree)==set(target.p)
    public = registry.public_parameter_keys(source)
    for key,item in tree.items():
        assert item.dtype==np.float32 and not item.flags.writeable
        if key in public:
            assert np.array_equal(item,source.p[key].detach().numpy())
        else:
            assert not item.any()
    assert torch.equal(live,flat(target))
    assert not any(p.grad is not None for p in target.parameters())
    clone = registry.build(name,observation=registry.A1,aux_mode=getattr(target,'aux_mode','legacy'))
    clone.p.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in tree.items()})
    clone.eval().requires_grad_(False)
    clone._rollout_weights = registry.expand_frozen_weights(clone)
    with torch.no_grad():
        a,_ = registry.step(source,frame,frame[:,:0],auxiliary=False)
        b,_ = registry.step(clone,frame,frame[:,:0],auxiliary=False)
    assert torch.equal(a.act,b.act) and torch.equal(a.tile,b.tile)


@pytest.mark.parametrize('name',['apex_10m',NAME])
def test_exploiter_rejects_contract_layout_and_corruption(name,tmp_path):
    actor = registry.build(name,observation=registry.A1)
    other = registry.build(BASE)
    path = publish(tmp_path,actor,10)
    manifest = path.with_suffix('.json')
    doc = json.loads(manifest.read_text())
    with pytest.raises(ValueError):
        exploiter_weights(path,other)
    wrong = replace(registry.A1,reaction_delay_ticks=0)
    league = League(9,4)
    for patch in (dict(layout_sha256='f'*64),dict(architecture=BASE),
                  dict(npz_sha256='0'*64),dict(**asdict(wrong),**wrong.versions)):
        manifest.write_text(json.dumps({**doc,**patch}))
        with pytest.raises(ValueError):
            league.register_exploiter(path,actor)
        assert not league.pool
    with np.load(path) as z:
        tensors = dict(z)
    tensors['4_heads/wait_bias'][0] = np.nan
    np.savez(path,**tensors)
    manifest.write_text(json.dumps(dict(doc,npz_sha256=checkpoint.digest(path))))
    with pytest.raises(ValueError,match='parameter'):
        league.register_exploiter(path,actor)
    assert not league.snapshots


def test_public_anci_probe_pairing_and_oracle(tmp_path):
    # Two real openings, same trajectories for both sets of candidate scores.
    # Complete paired games are separately exercised in the CUDA CLI test.
    from crrlv2.env.decks import sample_pair
    from crrlv2.probes import _games
    snapshot = policy(publish(tmp_path,active(),3),'cpu',BF16)
    games = [(seed,sample_pair('classic6',np.random.default_rng(seed))) for seed in (7301,7302)]
    r = _games(snapshot,games,1,98,4,False)
    p = r['anci_residual']
    assert p['policy']['decisions'] and p['policy']['wait_abs']>0 and p['policy']['tile_js']>0
    assert sum(v['informative'] for v in r['oracle'].values())>0
    for kind,base in p['proposal_oracle'].items():
        assert r['oracle'][kind]['informative']==base['informative']
        for key in ('top1','top5','spearman'):
            assert p['oracle_delta'][kind][key]==r['oracle'][kind][key]-base[key]
    json.dumps(r,allow_nan=False)


def test_cuda_anci_forced_wait_three_drivers(tmp_path,monkeypatch):
    # Reuse strict public frames from a real Collector. Two decisions, no
    # legal plays, identical batch geometry in all three policy drivers.
    cfg = replace(learner_config(),envs_per_chip=8,ticks=4,macro_ticks=4)
    model = active().eval().cuda()
    n = 2*cfg.rollout().learners
    assert 2*n==evaluation.RECURRENT_BLOCK
    path = publish(tmp_path,model,0)
    calls = []
    record = registry.record_action
    def capture(s,u,a):
        updated = record(s,u,a)
        if len(u)==2*n:
            assert not a.any()
            calls.append(updated.map(lambda x:x.cpu().clone()))
        return updated
    monkeypatch.setattr(registry,'record_action',capture)
    with Collector(model,DualLaneCritic().cuda(),cfg.rollout()) as collector:
        result = collector.collect()
    expected = [calls[0],calls[2]]
    assert expected[1].g_init.all() and expected[1].echo[:,-1].all()
    calls.clear()
    u = result.packed[:,2,:cfg.rollout().learners].flatten(0,1).cpu().numpy().view(np.uint32)
    pkt = SimpleNamespace(packed=u.copy(),oracle=None,fault=np.zeros(n,np.uint8),
                          accepted=np.ones((n,2),np.uint8))
    class TwoSteps:
        t = 0
        def reset(self):
            self.t = 0
        def pack_v4(self,**kw):
            return pkt
        def get_env_state_hash(self,i):
            return 1
        def step_v4(self,*wire,out,**kw):
            self.t += 5
            out.packed[:,177] = self.t
            out.meta = dict(done=np.full(n,self.t==10),winner=np.zeros(n),tick=np.full(n,self.t))
    games = [dict(seed=i//2,blue=0,red=0,plays=[0,0]) for i in range(n)]
    evaluation.play(TwoSteps(),games,[policy(path,'cuda',BF16)],['standard'],
                    reaction_delay_ticks=5,strict_human_obs=True)
    for got,want in zip(calls,expected,strict=True):
        assert_state(got,want)
    calls.clear()
    entries = list(eval_suite._entries([f'a={path}',f'b={path}']).values())
    pool = evaluation.InferencePool(entries,dict(autoelo.DEFAULTS,precision=BF16,pool_envs=n))
    states,delay = evaluation.SeatMemory(n),Reaction()
    monkeypatch.setattr(evaluation,'sample_gpu',lambda *a,**k:pytest.fail('forced WAIT sampled'))
    with torch.no_grad():
        for t in (0,5):
            current = u.copy()
            current[:,177] = t
            move = pool.act(delay.push(current,None),np.zeros(2*n,np.int32),
                            np.zeros((2*n,3),np.uint64),states)
            assert not move.any()
    for got,want in zip(calls,expected,strict=True):
        assert_state(got,want)


@pytest.mark.parametrize('mode',['legacy','spr_self','belief_v2'])
def test_cuda_graph_and_anchor_updates(mode):
    cfg = replace(learner_config(mode,'rnad',True),ticks=96,prepack=True,value_micro=8,
                  frozen_graph_rows=16)
    learner = Learner(registry.build(NAME).cuda(),DualLaneCritic(seed=19).cuda(),**cfg.learner())
    before = flat(learner.ema)
    pointers = [p.data_ptr() for p in learner.ema.parameters()]
    replay = TerminalReplay()
    with Collector(learner.actor,learner.critic,cfg.rollout()) as col:
        for i in (1,2):
            b = col.collect()
            x,y,stats = prepare_targets(b,replay,seed=i,fast_data=True,aux_mode=mode,spr_ema=learner.spr_ema)
            metrics = learner.update(x,y)
            assert metrics['rnad_refreshed']==(i==2)
            assert metrics['actor_steps'] and metrics['ppg_steps']==6
            assert learner.graphs.training is not None and metrics['ppo']['magnet']>=0
            assert not any(metrics['rollback'].values()) and not stats['faults']
            if mode!='legacy':
                assert metrics['ppg']['aux_loss']>0
            assert max(metrics['mb0_k3'])<1.e-4
            assert torch.equal(flat(learner.ema),before if i==1 else flat(learner.actor))
            assert not torch.equal(before,flat(learner.actor))
            assert pointers==[p.data_ptr() for p in learner.ema.parameters()]
            del b,x,y


@pytest.mark.parametrize('phase,kind',[('ppo','kl'),('ppg','nan')])
def test_cuda_graph_rollback(phase,kind,monkeypatch):
    cfg = replace(learner_config('hybrid','rnad',True),ticks=96)
    l = Learner(registry.build(NAME).cuda(),DualLaneCritic().cuda(),**cfg.learner())
    with Collector(l.actor,l.critic,cfg.rollout()) as collector:
        b = collector.collect()
    x,_,_ = prepare_targets(b,TerminalReplay(),seed=7,aux_mode='hybrid',fast_data=True,spr_ema=l.spr_ema)
    opt = l.optimizers[phase]
    original = opt.step
    before = flat(l.actor),flat(l.ema),opt.m.clone(),opt.v.clone(),opt.t,l.rng
    teacher = {k:v.clone() for k,v in l.spr_ema.items()}
    @torch.no_grad()
    def inject(lr):
        if kind=='nan':
            l.actor.p['anci/card'].grad[0,0] = torch.nan
        status = original(lr)
        if kind=='kl':
            l.actor.p['4_heads/wait_bias'].add_(100.)
        l.ema.p['anci/tile'].add_(.4)
        for w in l.spr_ema.values():
            w.zero_()
        return status
    monkeypatch.setattr(opt,'step',inject)
    getattr(l,'_'+phase)(x,[np.arange(64,96,2)],l.schedule(),{})
    assert l.graphs.training is not None
    assert l.rollbacks[phase]==1 and l.rollbacks['nonfinite']==int(kind=='nan')
    assert torch.equal(flat(l.actor),before[0]) and torch.equal(flat(l.ema),before[1])
    assert torch.equal(opt.m,before[2]) and torch.equal(opt.v,before[3])
    assert (opt.t,l.rng)==before[4:]
    assert all(torch.equal(w,teacher[k]) for k,w in l.spr_ema.items())


@pytest.mark.parametrize('name',['apex_10m',NAME])
def test_cuda_cli_exploiter_and_reference_twins(name,tmp_path):
    recurrent = name==NAME
    model = registry.build(name,seed=397,observation=registry.A1)
    path = publish(tmp_path/'injection',model,50)
    cfg = tmp_path/'run.cfg'
    cfg.write_text(f'@include "{SMOKE}/run.cfg"\n[run]\nprofile={name}\n'
                   '[magnet]\nmode=rnad\nrefresh_updates=2\n'
                   '[learner]\nactor_micro=96\nppg_every=1\n'+
                   ('aux_mode=hybrid\nactor_value_distill=false\n[train]\nfast_data=true\n'
                    'cuda_graphs=true\nfast_embedding=true\n' if recurrent else ''))
    cli = ['bash','scripts/run.sh']
    subprocess.check_output([*cli,'check-config','--config',cfg],cwd=ROOT)
    def run(d,*args):
        return subprocess.check_output([*cli,'run','--config',cfg,'--run-dir',d,
                                        '--publish-history','--updates','1',*args],cwd=ROOT,text=True)
    left,right = tmp_path/'left',tmp_path/'right'
    run(left,'--inject-exploiter',path)
    state,_ = checkpoint.load(left/'checkpoints',mapped=True)
    ex, = [v for v in state['league']['snapshots'].values() if v['kind']=='exploiter']
    assert ex['version']==50 and 'ema' in state['learner']
    public = registry.public_parameter_keys(model)
    for k,v in ex['actor'].items():
        if k in public:
            assert np.array_equal(v,model.p[k].detach().numpy())
        else:
            assert not v.any()
    assert not json.loads((left/'metrics.jsonl').read_text().splitlines()[0])['learn']['rnad_refreshed']
    if not recurrent:
        return
    shutil.copytree(left,right)
    keys = []
    for d in (left,right):
        assert 'new-games' in run(d,'--resume')
        state,info = checkpoint.load(d/'checkpoints',mapped=True)
        metrics = json.loads((d/'metrics.jsonl').read_text().splitlines()[-1])['learn']
        assert metrics['rnad_refreshed'] and not any(metrics['rollback'].values())
        tree = state['learner']
        assert all(np.array_equal(v,tree['actor']['p'][k]) for k,v in tree['ema'].items())
        assert info['update']==2
        keys.append(info['key'])
    assert keys[0]==keys[1]
    assert checkpoint.digest(left/'policies/actor_u000002.npz')==checkpoint.digest(right/'policies/actor_u000002.npz')
    print('ANCI hard reference new-games',*keys)


def test_cuda_anci_residual_probe(tmp_path):
    path = publish(tmp_path,active(),5)
    report = run_probes(path,tmp_path,pool='core80',openings=2,steps=100,stride=4,workers=2)
    p = report['pools']['core80']['anci_residual']
    assert p['duel']['games']==4 and len(p['duel']['full_verdicts'])==4
    assert p['policy']['wait_abs']>0 and p['policy']['tile_js']>0
    assert set(p['oracle_delta'])=={'spell','building','unit'}
    assert json.loads((tmp_path/'probes.json').read_text())==report
    assert 'anci_residual.duel.win_rate_gap' in (tmp_path/'probes.md').read_text()


def test_cuda_graph_live_reference_and_fixed_gradients():
    """A captured forward KL must see new anchor contents without recapturing."""
    cfg = replace(learner_config('legacy','rnad',True),ticks=96)
    actor,critic = active().cuda(),DualLaneCritic(seed=200).cuda()
    l = Learner(actor,critic,**cfg.learner())
    with Collector(actor,critic,cfg.rollout()) as collector:
        b = collector.collect()
    x,_,_ = prepare_targets(b,TerminalReplay(),seed=77,fast_data=True)
    q = np.arange(64,96,2)
    opt = l.actor_ppo_opt
    saved = []
    def capture(lr):
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                       for p in actor.parameters()])
        saved.append(g.clone())
        return g.norm(),g.isfinite().all()
    opt.step = capture
    graphs = l.graphs
    l.ema.p['4_heads/wait_bias'].add_(.5)
    logps = []
    for engine in (None,graphs):
        l.graphs = engine
        mb = next(microbatches(x,q,96))
        logps.append(l._logp(actor,mb))
        r = l._grad('ppo',x,q,l.schedule())
        assert r['good'] and r['magnet']>0
    assert all(torch.equal(a,b) for a,b in zip(*logps))
    error = (saved[0]-saved[1]).norm()/saved[0].norm().clamp_min(1.e-12)
    assert error<3.e-5
    captured = l.graphs.training
    assert captured is not None
    l.update_index = 2
    assert l._refresh_reference()
    r = l._grad('ppo',x,q,l.schedule())
    assert r['good'] and 0<=r['magnet']<1.e-6
    assert l.graphs.training is captured
    assert not torch.equal(saved[1],saved[2])


@torch.no_grad()
def test_physical_anci_world_features_and_cold_mirrors(frame):
    from crrlv2.models.recurrent_state import mirror_grid
    x = frame.clone()
    x[:,192] = (x[:,192]&-65536)|3100
    z = mirror_public(x,x[:,:0])[0]
    actor = active(mode='spr_self')
    a,_ = actor.step(x,None,return_features=True)
    b,_ = actor.step(z,None,return_features=True)
    left = a.features['board'].unflatten(1,(16,9))
    right = b.features['board'].unflatten(1,(16,9))
    assert torch.equal(left,mirror_grid(right))
    assert torch.equal(a.features['anci_future'],b.features['anci_future'])
    base,cold = [registry.build(name,seed=55) for name in (BASE,NAME)]
    for row in (frame,x,z):
        before,old = base.step(row,None,exact_z2=True)
        after,new = cold.step(row,None)
        assert torch.equal(before.act,after.act) and torch.equal(before.tile,after.tile)
        assert_state(old,new)

