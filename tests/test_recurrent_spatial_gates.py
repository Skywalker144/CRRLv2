"""A1 recurrent gates. Run the device-independent subset with -k 'not cuda'."""
from dataclasses import replace
from pathlib import Path
import json
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pytest
import torch

from crrlv2 import autoelo, eval_suite, evaluation
from crrlv2.env.decks import fixed
from crrlv2.env.engine import vector
from crrlv2.env.reaction import Reaction, legal_intents, stale_rejections
from crrlv2.env.schema import ROOT
from crrlv2.models import DualLaneCritic, registry as reg, spatial
from crrlv2.models._parameters import AUX_KEYS
from crrlv2.models.primitives import BF16, FP32
from crrlv2.models.recurrent_state import (PROFILES, action_echo, gather_rows, mirror_echo,
                                          mirror_state, reset_rows, scatter_rows)
from crrlv2.models.symmetry import even_hands, mirror_public, mirror_tiles
from crrlv2.profiles import load_profile
from crrlv2.publication import RECURRENT, policy, publish
from crrlv2.training import Collector, Learner, TerminalReplay, checkpoint as cp, ppo, sequences
from crrlv2.training.learner import _macro
from crrlv2.training.returns import compute_returns, prepare_targets, _learners

STRICT = dict(strict_human_obs=True, oracle_mode=0, include_privileged=False)
DECK = fixed('GoblinBarrel Fireball Tesla Poison Ghost Knight Archer Skeletons'.split())
FULL = PROFILES[-1]
PROFILE = ROOT/'configs/human_s0_smoke'


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def folder():
    parent = ROOT/'data/tmp'
    parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=parent) as tmp:
        yield Path(tmp)


def opening(env):
    for i in range(env.num_envs):
        env.set_env_decks(i,DECK,DECK)
        env.set_env_next_seed(i,3)
    env.reset()
    z = np.zeros(env.num_envs,np.int32)
    for _ in range(18):
        env.step_v4(z,z,z,z,**STRICT)
    return z


@pytest.fixture(scope='module')
def packet():
    with vector(2) as env:
        opening(env)
        batch = env.pack_v4(**STRICT)
        return torch.from_numpy(batch.packed.copy()).view(torch.int32)


@pytest.fixture(scope='module', params=PROFILES)
def model(request):
    return reg.build(request.param,seed=642,wait_bias_init=0.).eval()


def assert_state(a,b, exact=True):
    for name,v in vars(a).items():
        w = getattr(b,name)
        if exact:
            assert torch.equal(v,w), name
        else:
            torch.testing.assert_close(v,w,rtol=1e-5,atol=1e-5,msg=name)


def asymmetric(u):
    out = u.clone()
    out[:,192] = (out[:,192] & -65536) | 3200
    return out


def wake(model):
    # Test nonzero residuals as well as the deliberately silent initialization.
    with torch.no_grad():
        gen = torch.Generator().manual_seed(643)
        for key in ('echo/decision','echo/tile','gru/planner','gru/grid'):
            if key in model.p:
                model.p[key].normal_(0,.02,generator=gen)
    return model


@torch.no_grad()
def test_01_delay_isolation(model,packet):
    streams = [Reaction(),Reaction()]
    original = packet.numpy().view(np.uint32)
    for stream in streams:
        stream.push(original,None)
    a,b = [torch.from_numpy(s.push(current,None).packed).view(torch.int32)
           for s,current in zip(streams,(original,asymmetric(packet).numpy().view(np.uint32)))]
    y,h = reg.step(model,a,a[:,:0])
    z,j = reg.step(model,b,b[:,:0])
    assert torch.equal(y.act,z.act) and torch.equal(y.tile,z.tile)
    assert_state(h,j)


@torch.no_grad()
def test_02_current_action_cannot_affect_current_outputs(model,packet):
    seq = packet[:,None].repeat(1,3,1)
    acts = packet.new_zeros(len(packet),3,2)
    a,s = reg.forward_sequence(model,seq,seq[:,:,:0],actions=acts)
    acts[:,-1] = acts.new_tensor([4,199])
    b,t = reg.forward_sequence(model,seq,seq[:,:,:0],actions=acts)
    assert torch.equal(a.act,b.act) and torch.equal(a.tile,b.tile)
    assert not torch.equal(s.echo,t.echo)


@torch.no_grad()
def test_03_public_intent_echo_and_zero_residual(packet):
    actor = reg.build(PROFILES[0],seed=32,wait_bias_init=0.).eval()
    base = reg.build('apex_10m',observation=reg.A1,seed=32,wait_bias_init=0.).eval()
    assert actor.p['4_heads/wait_bias'].item() == 0.
    acts = packet.new_tensor([[4,199],[4,199],[0,0],[5,0]])
    state = reg.record_action(reg.initial_state(actor,4),packet,acts)
    assert state.echo[0,2] == (packet[0,4]&65535) and state.echo[0,3] > 0
    assert state.echo[2].tolist() == [0,0,0,0,0,0,1]
    assert state.echo[3,4].item() == 2
    before = base(packet,packet[:,:0])
    y,_ = reg.step(actor,packet,packet[:,:0],state)
    assert torch.equal(y.act,before.act) and torch.equal(y.tile,before.tile)
    wake(actor)
    y,s = reg.step(actor,packet,packet[:,:0],state)
    z,_ = reg.step(actor,packet,packet[:,:0],reg.initial_state(actor,4))
    assert not torch.equal(y.act,z.act) and not torch.equal(y.tile,z.tile)
    assert torch.equal(state.echo,s.echo)


@torch.no_grad()
def test_04_real_stale_keeps_submitted_intent():
    model = wake(reg.build(FULL)).eval()
    with vector(2) as env:
        z = opening(env)
        delay = Reaction()
        delay.push(env.pack_v4(**STRICT).packed,None)
        b = env.step_v4(z,z,z,z,**STRICT)
        delay.push(b.packed,None)
        b = env.step_v4(z+4,z+199,z,z,**STRICT)
        old = delay.push(b.packed,None).packed
        u = torch.from_numpy(old).view(torch.int32)
        _,s = reg.step(model,u,u[:,:0])
        acts = u.new_tensor([[4,199],[0,0],[0,0],[0,0]])
        s = reg.record_action(s,u,acts)
        eligible = legal_intents(old,*acts.numpy().T).reshape(2,2).T
        after = env.step_v4([4,0],[199,0],z,z,**STRICT)
        assert stale_rejections(eligible,after.accepted,after.fault)[0,0]
        assert env.get_env_state_hash(0) == env.get_env_state_hash(1)
        nxt = torch.from_numpy(delay.push(after.packed,None).packed).view(torch.int32)
        out,h = reg.step(model,nxt,nxt[:,:0],s)
        assert h.echo[0,:2].tolist() == [4,199] and h.g_init.all()
        assert not torch.equal(h.h_inv,s.h_inv) and not torch.equal(out.act[0],out.act[1])


@torch.no_grad()
def test_05_empty_wait_and_tick_zero(model):
    with vector(2) as env:
        opening(env)
        env.reset()
        first = env.pack_v4(**STRICT).packed.copy()
    delay = Reaction()
    blank = torch.from_numpy(delay.push(first,None).packed).view(torch.int32)
    initial = reg.initial_state(model,4)
    _,s = reg.step(model,blank,blank[:,:0],initial)
    assert not s.echo.any() and not s.g_init.any()
    s = reg.record_action(s,blank,blank.new_zeros(4,2))
    first[:,177] = 5
    u = torch.from_numpy(delay.push(first,None).packed).view(torch.int32)
    assert not u[:,177].any()
    _,s = reg.step(model,u,u[:,:0],s)
    assert s.echo[:,6].all() and not s.echo[:,:6].any()
    if model.motion:
        assert s.g_init.all()
        assert torch.equal(s.g_prev,s.g_ema_fast) and torch.equal(s.g_prev,s.g_ema_slow)


@torch.no_grad()
def test_06_row_reset_gather_scatter(model,packet):
    _,s = reg.step(model,asymmetric(packet),packet[:,:0],exact_z2=True)
    s = reg.record_action(s,packet,packet.new_tensor([[4,199]]*4))
    mask = torch.tensor([True,False,True,False])
    cleared = reset_rows(s,mask)
    assert_state(gather_rows(cleared,mask),reg.initial_state(model,2))
    assert_state(gather_rows(cleared,~mask),gather_rows(s,~mask))
    assert_state(scatter_rows(cleared,mask.nonzero().flatten(),gather_rows(s,mask)),s)
    _,actual = reg.step(model,packet,packet[:,:0],s,reset_before=mask,exact_z2=True)
    _,fresh = reg.step(model,packet,packet[:,:0],exact_z2=True)
    assert_state(gather_rows(actual,mask),gather_rows(fresh,mask))


@torch.no_grad()
def test_07_auto_reset_clears_entire_bank_state(packet):
    model = reg.build(FULL).eval()
    jobs = [dict(actors=(0,0),decks=(DECK,DECK),seed=201+i) for i in range(2)]
    done = []
    with vector(1) as env:
        bank = evaluation._bank(env,jobs,0,lambda j,r:done.append(r),reg.A1)
        frame,owners,keys,memory = next(bank)
        memory.prepare()
        _,s = reg.step(model,asymmetric(packet[:2]),packet[:2,:0],exact_z2=True)
        memory.states[FULL] = reg.record_action(s,packet[:2],packet.new_tensor([[4,199]]*2))
        assert s.g_init.all() and s.h_inv.any() and s.orientation.all()
        while not done:
            frame,owners,keys,memory = bank.send(np.zeros((2,2),np.int32))
        assert memory.reset_before.all() and not keys[:,2].any()
        memory.prepare()
        assert_state(memory.states[FULL],reg.initial_state(model,2))
        assert not frame.packed[:,0].any()
        # One active physical row in a padded block must not update its peer.
        rows = torch.tensor([1])
        out,s = memory.forward(model,packet[:1],rows)
        assert out.act.shape == (1,7)
        memory.commit(model,packet[:1],rows,s,packet.new_tensor([[4,199]]))
        assert_state(gather_rows(memory.states[FULL],slice(1)),reg.initial_state(model,1))
        assert memory.states[FULL].echo[1,0] == 4


@torch.no_grad()
def test_08_cuda_cross_collect_and_sequence_replay():
    cfg = replace(load_profile(PROFILE),profile=FULL,actor_micro=96)
    actor = reg.build(FULL).cuda().eval()
    with Collector(actor,DualLaneCritic().cuda(),cfg.rollout()) as col:
        first = col.collect()
        assert first.sequences.reset_before[:,:2].all()
        assert not first.sequences.reset_before[:,2:].any()
        assert len(first.sequences.starts) == 4
        states = [bank.learner_state for bank in col.banks]
        for bank in col.banks:
            assert bank.frozen_states[FULL].g_init.all()
        batch = col.collect()
        for i,state in enumerate(states):
            assert_state(state,batch.sequences.starts[i])
            assert not batch.sequences.reset_before[:,i].any()
            assert torch.equal(batch.sequences.prev_actions[:,i,:,:2],first.actions[:,-2+i])
        data,_,metrics = prepare_targets(batch,TerminalReplay(),seed=42)
        assert not metrics['engine_faults']
        groups = sequences.groups(48,16,16,np.random.default_rng(0))
        assert len(groups)==3 and sorted(np.concatenate(groups))==list(range(48))
        for q in groups:
            for b in sequences.microbatches(data,q,96):
                out = sequences.forward(actor,b,False)
                lp = ppo.selected(ppo.logps(out,*ppo.legal_masks(b['packed'])),b['actions'])
                assert (lp-b['old_logp']).abs().max() < .005


def test_09_cuda_checkpoint_new_games_and_twins(folder):
    cfg = folder/'run.cfg'
    cfg.write_text(f'@include "{PROFILE}/run.cfg"\n[run]\nprofile={FULL}\n'
                   '[learner]\nseq_len=16\nactor_micro=96\nwait_bias_init=0\nmana_prior_kl_weight=0\nfull_elixir_leak_weight=0\n')
    cmd = ['bash','scripts/run.sh']
    subprocess.check_output([*cmd,'check-config','--config',cfg],cwd=ROOT)
    left,right = folder/'left',folder/'right'
    def train(run, *extra):
        return subprocess.check_output([*cmd,'run','--config',cfg,'--run-dir',run,'--updates','1',
                                        '--publish-history',*extra],cwd=ROOT,text=True)
    train(left)
    shutil.copytree(left,right)
    for run in (left,right):
        log = train(run,'--resume')
        assert 'new-games' in log
        rows = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
        assert rows[-1]['learn']['ppg_attempted'] and not any(rows[-1]['learn']['rollback'].values())
        assert rows[-1]['collector']['state_reset_rows'] == 48
    heads = [cp.load(path/'checkpoints',verify_only=True)[1] for path in (left,right)]
    assert heads[0] == heads[1] and heads[0]['update']==2
    assert cp.digest(left/'policies/actor_u000002.npz') == cp.digest(right/'policies/actor_u000002.npz')


@torch.no_grad()
def test_10_hidden_isolation(model,packet):
    altered = packet.clone()
    for start,stop in ((88,104),(366,384),(3200,3712)):
        altered[:,start:stop] ^= 0x7fff1234
    altered[:,40:88] ^= 0x7ff80000
    y,h = reg.step(model,packet,packet[:,:0],exact_z2=True)
    z,j = reg.step(model,altered,altered[:,:0],exact_z2=True)
    assert torch.equal(y.act,z.act) and torch.equal(y.tile,z.tile)
    assert_state(h,j)
    altered[:,178] = 0
    with pytest.raises(RuntimeError,match='Strict'):
        reg.step(model,altered,altered[:,:0])


@torch.no_grad()
def test_11_multistep_exact_z2(model,packet):
    from copy import deepcopy
    actor = wake(deepcopy(model))
    s = t = None
    for u in (packet,asymmetric(packet),packet,asymmetric(packet)):
        o = u[:,:0]
        v,_ = mirror_public(u,o)
        y,s = reg.step(actor,u,o,s,exact_z2=True,auxiliary=True)
        z,t = reg.step(actor,v,o,t,exact_z2=True,auxiliary=True)
        assert torch.equal(y.act,z.act) and torch.equal(y.tile,mirror_tiles(z.tile,even_hands(u)))
        assert torch.equal(y.aux_spatial,z.aux_spatial.view(4,16,9,8).flip(2).flatten(1,2))
        assert_state(s,mirror_state(t))
        a = u.new_tensor([[4,199],[1,50],[0,0],[2,43]])
        s = reg.record_action(s,u,a)
        t = reg.record_action(t,v,mirror_echo(s.echo)[:,:2])
        assert_state(s,mirror_state(t))
    seq = torch.stack((packet,asymmetric(packet),packet,packet,packet),1)
    acts = a[:,None].expand(-1,seq.size(1),-1)
    reset = torch.zeros(seq.shape[:2],dtype=torch.bool)
    reset[::2,2] = True
    mirrored = mirror_public(seq.flatten(0,1),o)[0].view_as(seq)
    opposite = mirror_echo(action_echo(seq,acts))[...,:2]
    y,s = reg.forward_sequence(actor,seq,None,actions=acts,exact_z2=True,reset_before=reset)
    z,t = reg.forward_sequence(actor,mirrored,None,actions=opposite,exact_z2=True,reset_before=reset)
    assert torch.equal(y.act,z.act)
    assert torch.equal(y.tile.flatten(0,1),mirror_tiles(z.tile.flatten(0,1),even_hands(seq.flatten(0,1))))
    assert_state(s,mirror_state(t))
    e = packet.new_tensor([[1,41,9,3,0,1,1],[1,41,9,3,0,0,1]])
    assert mirror_echo(e)[:,1].tolist() == [49,48]
    assert torch.equal(mirror_echo(mirror_echo(e)),e)


@torch.no_grad()
def test_12_symmetric_frame_preserves_history(model,packet):
    o = packet[:,:0]
    assert torch.equal(packet,mirror_public(packet,o)[0])
    _,s = reg.step(model,asymmetric(packet),o,exact_z2=True)
    assert s.orientation.all()
    _,t = reg.step(model,packet,o,s,exact_z2=True)
    assert torch.equal(s.orientation,t.orientation)
    _,j = reg.step(model,packet,o,reset_rows(t,torch.ones(4,dtype=torch.bool)),exact_z2=True)
    assert not j.orientation.any()

@torch.no_grad()
def test_13_cuda_forced_wait_collect_play_and_pool(folder,monkeypatch):
    from types import SimpleNamespace
    model = reg.build(FULL).eval().cuda()
    cfg = replace(load_profile(PROFILE),profile=FULL,envs_per_chip=8,ticks=4,macro_ticks=4)
    n = 2*cfg.rollout().learners
    assert 2*n == evaluation.RECURRENT_BLOCK
    path = publish(folder,model,0)
    calls = []
    original = reg.record_action
    def trace(state,u,actions):
        result = original(state,u,actions)
        if result is not None and len(u)==2*n:
            assert not actions.any()
            calls.append(result.map(lambda x:x.cpu().clone()))
        return result
    monkeypatch.setattr(reg,'record_action',trace)
    with Collector(model,DualLaneCritic().cuda(),cfg.rollout()) as col:
        batch = col.collect()
    expected = [calls[0],calls[2]]
    calls.clear()
    # Feed exactly the same tick-zero public frames to both evaluation drivers.
    public = batch.packed[:,2,:cfg.rollout().learners].flatten(0,1).cpu().numpy().view(np.uint32)
    frame = SimpleNamespace(packed=public.copy(),oracle=None,fault=np.zeros(n,np.uint8),
                            accepted=np.ones((n,2),np.uint8))
    class Env:
        tick = 0
        def reset(self):
            self.tick = 0
        def pack_v4(self,**kw):
            return frame
        def get_env_state_hash(self,i):
            return 1
        def step_v4(self,*wire,out,**options):
            self.tick += 5
            out.packed[:,177] = self.tick
            out.meta = dict(done=np.full(n,self.tick==10),winner=np.zeros(n),tick=np.full(n,self.tick))
            return out
    records = [dict(seed=i//2,blue=0,red=0,plays=[0,0]) for i in range(n)]
    loaded = policy(path,'cuda',mode=BF16)
    evaluation.play(Env(),records,[loaded],['standard'],reaction_delay_ticks=5,strict_human_obs=True)
    assert len(calls)==2
    for actual,want in zip(calls,expected):
        assert_state(actual,want)
    calls.clear()
    def forbidden(*args):
        pytest.fail('sampled a forced WAIT')
    monkeypatch.setattr(evaluation,'sample_gpu',forbidden)
    entries = list(eval_suite._entries([f'a={path}',f'b={path}']).values())
    pool = evaluation.InferencePool(entries,dict(autoelo.DEFAULTS,precision=BF16,pool_envs=n))
    memory = evaluation.SeatMemory(n)
    stream = Reaction()
    for tick in (0,5):
        current = public.copy()
        current[:,177] = tick
        obs = stream.push(current,None)
        assert not pool.act(obs,np.zeros(2*n,np.int32),np.zeros((2*n,3),np.uint64),memory).any()
    assert len(calls)==2 and not pool.active
    for actual,want in zip(calls,expected):
        assert_state(actual,want)


def test_14_sequence_step_gradient_and_geometry(model,packet,monkeypatch):
    from copy import deepcopy
    actor = wake(deepcopy(model))
    if actor.native:
        monkeypatch.setattr(torch.nn.functional,'unfold',lambda *a,**kw:pytest.fail('im2col'))
    b,k = 2,16
    u = packet[:b,None].repeat(1,k,1)
    u[:,1::2] = asymmetric(packet[:b])[:,None]
    actions = packet.new_zeros(b,k,2)
    actions[:,::3] = actions.new_tensor([4,199])
    reset = torch.zeros(b,k,dtype=torch.bool)
    reset[0,7] = True
    initial = reg.initial_state(actor,b)
    if actor.motion:
        initial.g_init.fill_(True)
        initial.g_ema_slow.requires_grad_()
    if actor.memory:
        initial.h_inv.requires_grad_()
    out,final = reg.forward_sequence(actor,u,u[:,:,:0],initial,actions=actions,reset_before=reset,
                                     auxiliary=True,mode=FP32)
    with torch.no_grad():
        state = initial
        for t in range(k):
            y,state = reg.step(actor,u[:,t],u[:,t,:0],state,reset_before=reset[:,t],mode=FP32)
            state = reg.record_action(state,u[:,t],actions[:,t])
            torch.testing.assert_close(out.act[:,t],y.act,rtol=2e-5,atol=2e-5)
            torch.testing.assert_close(out.tile[:,t],y.tile,rtol=2e-5,atol=2e-5)
        assert_state(final,state,False)
    (out.act[:,-1,0].sum()+out.aux_val[:,-1].square().mean()).backward()
    assert actor.p['echo/decision'].grad.abs().max() > 0
    for x in (initial.h_inv,initial.g_ema_slow):
        if x.numel():
            assert x.grad is not None and not x.grad[0].any() and x.grad[1].abs().sum() > 0
    xy = torch.tensor([[[-9.,0.],[9.,32.],[.25,5.],[-99.,-99.]]])
    weights = spatial.splat_weights(xy,torch.tensor([[True,True,True,False]]))
    torch.testing.assert_close(weights.sum(1),torch.tensor([[1.,1.,1.,0.]]))
    for ticks in (48,128):
        gs = sequences.groups(ticks,16,16,np.random.default_rng(642))
        assert len(gs)==ticks//16 and np.array_equal(np.sort(np.concatenate(gs)),np.arange(ticks))
        assert all(len(g)*4*192==12288 for g in gs)
    # A 48-tick rollout ends with two eight-step bank tails. Every row must
    # appear once, and each denominator must count the whole candidate.
    cfg = replace(load_profile(PROFILE),profile=model.cfg.name).rollout()
    seq = sequences.SequenceRollout(cfg,'cpu')
    n = 4*cfg.learners
    state = reg.initial_state(model,n)
    for t in range(cfg.ticks):
        seq.save(t,state,torch.full((n,),t<2))
    shape = (4,cfg.ticks,cfg.learners)
    data = dict(packed=packet[:,None,None,:].expand(*shape,3712), oracle=packet.new_empty(*shape,0),
                actions=packet.new_zeros(*shape,2), valid=torch.ones(shape,dtype=torch.bool),
                row_id=torch.arange(n*cfg.ticks).view(shape),sequences=seq)
    seen = []
    for q in sequences.groups(48,16,16,np.random.default_rng(5)):
        batches = list(sequences.microbatches(data,q,96))
        assert torch.equal(_macro(data,q,'ppo'),sum(ppo.actor_counts(m) for m in batches))
        for m in batches:
            ids = m['row_id'].view_as(m['reset_before'])
            assert (ids.diff(dim=1) == 2*cfg.learners).all()
            seen.extend(ids.flatten().tolist())
    assert sorted(seen) == list(range(n*cfg.ticks))


@torch.no_grad()
def test_15_v4_roundtrip_and_whitelist(model,packet,folder):
    path = publish(folder,model,1)
    doc = json.loads(path.with_suffix('.json').read_bytes())
    assert doc['format']==RECURRENT and doc['layout_sha256']==reg.layout_digest(model)
    with np.load(path) as z:
        assert set(z.files) == reg.public_parameter_keys(model) and not AUX_KEYS.intersection(z.files)
    assert reg.training_parameter_keys(model)==set(model.p)
    assert len(list(model.parameters()))==len(model.p)
    if model.cfg.name == 'rs_3m_gru':
        assert model.deploy_count == 3_023_549
    else:
        assert 9_000_000 <= model.deploy_count <= 12_000_000
    replay = policy(path,'cpu',mode=BF16).model
    replay._rollout_weights = reg.expand_frozen_weights(replay)
    s = j = None
    for u in (packet,asymmetric(packet)):
        y,s = reg.step(model,u,u[:,:0],s)
        z,j = reg.step(replay,u,u[:,:0],j)
        assert torch.equal(y.act,z.act) and torch.equal(y.tile,z.tile)
        assert_state(s,j)
        s,j = [reg.record_action(h,u,u.new_tensor([[4,199]]*4)) for h in (s,j)]
    for key,value in (('layout_sha256','0'*64),('architecture','apex_10m'),('reaction_delay_ticks',0)):
        path.with_suffix('.json').write_bytes(cp.canonical(dict(doc,**{key:value})))
        with pytest.raises(ValueError):
            policy(path,'cpu')
    if model.memory:
        with np.load(path) as archive:
            params = {k:archive[k] for k in archive.files}
        key = '4_heads/wait_bias'
        for invalid in (np.array([np.nan],np.float32),np.zeros(2,np.float32),np.zeros(1,np.float64)):
            np.savez(path,**{**params,key:invalid})
            path.with_suffix('.json').write_bytes(cp.canonical(dict(doc,npz_sha256=cp.digest(path))))
            with pytest.raises(ValueError,match='parameter'):
                policy(path,'cpu')


@torch.no_grad()
def test_16_auxiliary_isolation(model,packet):
    from copy import deepcopy
    poisoned = deepcopy(model)
    for key in AUX_KEYS:
        poisoned.p[key].fill_(float('nan'))
    y,s = reg.step(model,packet,packet[:,:0],auxiliary=True)
    z,t = reg.step(poisoned,packet,packet[:,:0],auxiliary=True)
    assert torch.isnan(z.aux_val).all() and torch.isnan(z.aux_spatial).all()
    assert torch.equal(y.act,z.act) and torch.equal(y.tile,z.tile)
    assert_state(s,t)


def test_17_main_reward_isolation():
    shape = (4,16,4)
    zero = np.zeros(shape)
    done = np.zeros(shape,bool)
    done[:,-2:] = True
    winner = np.where(done,1,0)
    r = dict(v=zero,vs=zero,tail_v=zero[:,:2],tail_vs=zero[:,:2],first_side=zero,
             decision_index=np.broadcast_to(np.arange(16)[None,:,None]//2,shape),
             episode_id=zero,accepted=np.ones((*shape,2)),fault=zero,done=done,winner=winner,
             short_rewards=zero)
    a = compute_returns(r)
    b = compute_returns(dict(r,short_rewards=zero-1,aux_spatial=zero+123,actions=zero+1))
    assert not np.array_equal(a.gs,b.gs)
    assert np.array_equal(a.adv,b.adv) and np.array_equal(a.g,b.g)
    assert (a.adv[:,-2:]==1).all()
    signed = _learners(a.adv,True)
    assert np.array_equal(signed[:,:,:2],-signed[:,:,4:])


def test_18_cuda_training_rollback_selfplay_cross_pool(folder,monkeypatch):
    for name in PROFILES:
        cfg = replace(load_profile(PROFILE),profile=name,actor_micro=96,ppg_every=1,mode='emagnet_fwd')
        actor,critic = reg.build(name).cuda(),DualLaneCritic().cuda()
        learner = Learner(actor,critic,**cfg.learner())
        with Collector(actor,critic,cfg.rollout()) as col:
            start = perf_counter()
            batch = col.collect()
        x,y,targets = prepare_targets(batch,TerminalReplay(),seed=5)
        metrics = learner.update(x,y)
        elapsed = perf_counter()-start
        peak = torch.cuda.max_memory_reserved()/2**30
        cap = 13.5 if torch.cuda.get_device_properties(0).total_memory <= 16*2**30 else 20.
        assert peak <= cap
        print(name,dict(public_params=actor.deploy_count,peak_reserved_gib=peak,
                        rollout_sps=col.metrics['learner_sps'],valid_sps=targets['valid_seats']/elapsed,
                        seconds=elapsed,mb0_k3=metrics['mb0_k3']))
        assert max(metrics['mb0_k3']) < 1.e-4 and not any(metrics['rollback'].values())
        assert metrics['actor_steps'] and metrics['ppg_steps']
        if name != FULL:
            del learner,actor,critic,x,y,batch
            torch.cuda.empty_cache()
    group = [np.r_[32:48:2,33:48:2]]
    for phase in ('ppo','ppg'):
        opt = learner.optimizers[phase]
        before = opt.vector().clone(),opt.m.clone(),opt.v.clone(),opt.t,learner.rng
        original = learner._grad
        def inject(*args,**kw):
            result = original(*args,**kw)
            with torch.no_grad():
                actor.p['4_heads/wait_bias'].add_(40.)
            return result
        with monkeypatch.context() as m:
            m.setattr(learner,'_grad',inject)
            getattr(learner,'_'+phase)(x,group,learner.schedule(),{})
        assert learner.rollbacks[phase] == 1
        assert torch.equal(before[0],opt.vector()) and torch.equal(before[1],opt.m) and torch.equal(before[2],opt.v)
        assert before[3:] == (opt.t,learner.rng)
    opt = learner.actor_ppo_opt
    before = opt.vector().clone(), opt.m.clone(), opt.v.clone(), opt.t, learner.rng
    hook = actor.p['4_heads/wait_bias'].register_hook(lambda g:g*float('nan'))
    try:
        learner._ppo(x,group,learner.schedule(),{})
    finally:
        hook.remove()
    assert learner.rollbacks['nonfinite']==1
    assert torch.equal(before[0],opt.vector()) and torch.equal(before[1],opt.m) and torch.equal(before[2],opt.v)
    assert before[3:] == (opt.t,learner.rng)
    paths = [publish(folder,actor,1)]
    with torch.no_grad():
        actor.p['4_heads/wait_bias'].add_(1.)
    paths.append(publish(folder,actor,2))
    entries = list(eval_suite._entries(paths).values())
    # _clusters groups undirected pairs, so alternate weights *inside* the
    # same pair to guarantee an A -> B -> A switch on each physical seat.
    jobs = [dict(actors=p,seed=8312,decks=(DECK,DECK),index=i)
            for i,p in enumerate(((0,0),(1,1),(0,1),(1,0),(0,1),(0,0)))]
    results = {}
    evaluation.play_pooled(entries,jobs,dict(autoelo.DEFAULTS,precision=BF16,workers=1,pool_envs=1),
                           lambda j,r:results.update({j['index']:r}))
    assert len(results)==6 and results[0]==results[5] and results[0] != results[1]
    assert results[2] == results[4]
    for pool in ('classic6','core80'):
        report = eval_suite.run_suite(paths,folder/pool,pool=pool,pairs=1,seed=8311,bootstrap=20,
                                      pool_envs=2,workers=1,deck_matrix_pairs=0,precision=BF16)
        assert report['performance']['simulated_games']==2
        assert all(row['architecture']==FULL for row in report['timeline'])
        assert bool(report['archetypes']) == (pool=='core80')
