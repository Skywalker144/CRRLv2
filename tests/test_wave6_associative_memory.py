"""CPU-only Wave 6 gates. Use native Strict frames, explicit state and no device runtime."""
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from crrlv2 import evaluation as ev, probes
from crrlv2.env.engine import vector
from crrlv2.env.reaction import Reaction, legal_intents, stale_rejections
from crrlv2.env.schema import ROOT
from crrlv2.models import DualLaneCritic, anci, associative_memory as mem, registry as reg
from crrlv2.models.apex_deploy import temperatures
from crrlv2.models.primitives import BF16, COMPENSATED, FP32
from crrlv2.models.recurrent_state import (State, action_echo, gather_rows, mirror_echo, mirror_grid,
                                          mirror_state, reset_rows, scatter_rows)
from crrlv2.models.symmetry import even_hands, mirror_public, mirror_tiles
from crrlv2.profiles import load_profile
from crrlv2.publication import RECURRENT, policy, publish
from crrlv2.training import Learner, TerminalReplay, checkpoint, graphs, ppo, sequences
from crrlv2.training.returns import prepare_targets

from test_recurrent_spatial_gates import DECK, STRICT, asymmetric, opening, packet
from test_world_model_and_probes import batch, targets, trace


@pytest.fixture(scope='module',autouse=True)
def cpu_math():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope='module',params=mem.PROFILES)
def profile(request):
    return request.param


@torch.no_grad()
def active(name,aux_mode='legacy',seed=642):
    actor = reg.build(name,seed=seed,aux_mode=aux_mode).eval()
    rng = torch.Generator().manual_seed(876)
    for key in ('mem/out','echo/decision','echo/tile','gru/planner','gru/grid',*anci.ZERO):
        if key in actor.p:
            actor.p[key].normal_(0,.03,generator=rng)
    return actor


@pytest.fixture(scope='module')
def model(profile):
    return active(profile)


def equal_state(a,b):
    assert vars(a).keys()==vars(b).keys()
    for key,x in vars(a).items():
        assert torch.equal(x,getattr(b,key)),key


def equal_logits(a,b):
    assert torch.equal(a.act,b.act) and torch.equal(a.tile,b.tile)


def test_01_parent_identity_and_learning(profile,packet):
    parent = profile.replace('_mem','_full')
    base = reg.build(parent,seed=642,use_action_prior=False).eval()
    actor = reg.build(profile,seed=642,use_action_prior=False).eval()
    assert reg.state_schema(actor)==dict(reg.state_schema(base),mem=[8,32,32])
    assert reg.initial_state(base,2).mem is None and 'mem' not in vars(reg.initial_state(base,2))
    assert reg.layout_digest(actor)!=reg.layout_digest(base)
    assert not actor.p['4_heads/wait_bias'].any() and not actor.p['mem/out'].any()
    assert all(torch.equal(v,actor.p[k]) for k,v in base.p.items())
    assert actor.deploy_count-base.deploy_count==460804
    assert reg.training_parameter_keys(actor)==set(actor.p)
    assert set(mem.shapes(actor.cfg))<=reg.public_parameter_keys(actor)
    torch.testing.assert_close(actor.p['mem/retention_bias'].sigmoid(),torch.tensor(mem.RETENTION))

    u = asymmetric(packet)
    with torch.no_grad():
        ref,old = base.step(u,None,mode=FP32,exact_z2=True)
    out,s = actor.step(u,None,mode=FP32)
    equal_logits(ref,out)
    equal_state(old,replace(s,mem=None))
    assert s.mem.dtype==torch.float32 and s.mem.shape==(4,8,32,32) and s.mem.any()
    # A zero readout blocks the very first upstream gradient by construction.
    out.act[:,0].sum().backward()
    for k in mem.shapes(actor.cfg):
        grad = actor.p[k].grad
        assert grad.isfinite().all() and bool(grad.any())==(k=='mem/out')
    with torch.no_grad():
        actor.p['mem/out'].add_(actor.p['mem/out'].grad,alpha=-.02)
    actor.zero_grad(set_to_none=True)
    s = None
    for _ in range(3):
        post,s = actor.step(u,None,s,mode=FP32)
    assert not torch.equal(ref.act,post.act)
    post.act[:,0].sum().backward()
    for k in mem.shapes(actor.cfg):
        grad = actor.p[k].grad
        assert grad.isfinite().all() and grad.abs().sum()>0,k


@torch.no_grad()
def test_02_delay_and_current_intent(model,packet):
    frame = packet.numpy().view(np.uint32)
    streams = [Reaction(),Reaction()]
    for delay in streams:
        delay.push(frame,None)
    a,b = [torch.from_numpy(r.push(x,None).packed.view(np.int32))
           for r,x in zip(streams,[frame,asymmetric(packet).numpy().view(np.uint32)])]
    actions = a.new_zeros(4,1,2)
    left,s = reg.forward_sequence(model,a[:,None],None,actions=actions)
    actions[:] = a.new_tensor([4,199])
    right,t = reg.forward_sequence(model,b[:,None],None,actions=actions)
    equal_logits(left,right)
    assert torch.equal(s.mem,t.mem) and not torch.equal(s.echo,t.echo)


@torch.no_grad()
def test_03_future_cannot_rewrite_prefix(model,packet,monkeypatch):
    # Record actual intermediate writes from the batched scan.
    writes = []
    delta = mem.delta_step
    def record(*args):
        m,y = delta(*args)
        writes.append(m.clone())
        return m,y
    monkeypatch.setattr(mem,'delta_step',record)
    x = packet[:2,None].repeat(1,6,1)
    a = x.new_zeros(2,6,2)
    y,_ = reg.forward_sequence(model,x,None,actions=a)
    x[:,3:] = asymmetric(packet[:2])[:,None]
    a[:,2:] = a.new_tensor([4,199])
    z,_ = reg.forward_sequence(model,x,None,actions=a)
    assert torch.equal(y.act[:,:3],z.act[:,:3]) and torch.equal(y.tile[:,:3],z.tile[:,:3])
    assert all(torch.equal(writes[i],writes[6+i]) for i in range(3))
    assert not torch.equal(writes[5],writes[11])


@torch.no_grad()
def test_04_rejected_intent_is_retained(model):
    with vector(2,workers=1) as env:
        z = opening(env)
        stream = Reaction()
        stream.push(env.pack_v4(**STRICT).packed,None)
        stream.push(env.step_v4(z,z,z,z,**STRICT).packed,None)
        frame = stream.push(env.step_v4(z+4,z+199,z,z,**STRICT).packed,None).packed
        u = torch.from_numpy(frame.view(np.int32))
        _,s = model.step(u,None)
        a = u.new_tensor([[4,199],[0,0],[0,0],[0,0]])
        s = reg.record_action(s,u,a)
        eligible = legal_intents(frame,*a.numpy().T).reshape(2,2).T
        result = env.step_v4([4,0],[199,0],z,z,**STRICT)
        assert stale_rejections(eligible,result.accepted,result.fault)[0,0]
        assert env.get_env_state_hash(0)==env.get_env_state_hash(1)
        nxt = torch.from_numpy(stream.push(result.packed,None).packed.view(np.int32))
        _,t = model.step(nxt,None,s)
        assert torch.equal(s.echo,action_echo(u,a)) and torch.equal(t.echo,s.echo)
        assert t.mem.any() and not torch.equal(s.mem,t.mem)


@torch.no_grad()
def test_05_empty_wait_and_zero_tick(model):
    with vector(2,workers=1) as env:
        z = opening(env)
        env.reset()
        raw = env.pack_v4(**STRICT).packed.copy()
        current = env.step_v4(z,z,z,z,**STRICT).packed.copy()
    delay = Reaction()
    blank,first = [torch.from_numpy(delay.push(x,None).packed.view(np.int32)) for x in (raw,current)]
    _,s = model.step(blank,None)
    assert not s.mem.any() and not s.echo.any() and not s.g_init.any()
    s = reg.record_action(s,blank,blank.new_zeros(4,2))
    _,t = model.step(first,None,s)
    assert not first[:,177].any() and torch.equal(t.echo,s.echo) and t.echo[:,6].all()
    assert t.g_init.all() and t.mem.any()


@torch.no_grad()
def test_06_row_reset_and_serialization(model,packet,tmp_path):
    _,s = model.step(asymmetric(packet),None)
    s = reg.record_action(s,packet,packet.new_tensor([[4,199]]*4))
    torch.save(vars(s),tmp_path/'state.pt')
    restored = State(**torch.load(tmp_path/'state.pt',map_location='cpu',weights_only=True))
    equal_state(s,restored)
    mask = torch.tensor([False,True,True,False])
    clear = reset_rows(restored,mask)
    equal_state(gather_rows(clear,mask),reg.initial_state(model,2))
    equal_state(scatter_rows(clear,torch.where(mask)[0],gather_rows(s,mask)),s)
    out,t = model.step(packet,None,s,reset_before=mask)
    ref,fresh = model.step(packet,None)
    assert torch.equal(out.act[mask],ref.act[mask])
    equal_state(gather_rows(t,mask),gather_rows(fresh,mask))


@torch.no_grad()
def test_07_native_auto_reset(model,packet):
    jobs = [dict(actors=(0,0),decks=(DECK,DECK),seed=i) for i in (7801,7802)]
    done = []
    with vector(1,workers=1) as env:
        bank = ev._bank(env,jobs,0,lambda j,r:done.append(r),reg.A1)
        _,_,_,seats = next(bank)
        seats.prepare()
        _,s = model.step(asymmetric(packet[:2]),None)
        seats.states[model.cfg.name] = reg.record_action(s,packet[:2],packet.new_tensor([[4,199]]*2))
        assert s.mem.any()
        while not done:
            frame,_,keys,seats = bank.send(np.zeros((2,2),np.int32))
        assert seats.reset_before.all() and not keys[:,2].any() and not frame.packed[:,0].any()
        seats.prepare()
        equal_state(seats.for_model(model),reg.initial_state(model,2))


@torch.no_grad()
def test_08_two_banks_chunk_boundaries_and_graph_inputs(model,packet):
    tape = sequences.SequenceRollout(SimpleNamespace(ticks=64,learners=1,seq_len=16),'cpu')
    bank = [reg.initial_state(model,4) for _ in range(2)]
    for t in range(64):
        side = t%2
        state = bank[side]
        tape.save(t,state,torch.full((4,),t<2))
        if t<2:
            _,bank[side] = model.step(asymmetric(packet) if side else packet,None,state)
    assert set(tape.starts)=={0,1,32,33}
    assert not torch.equal(tape.starts[32].mem,tape.starts[33].mem)
    data = dict(packed=packet[:,None,None].expand(4,64,1,-1),oracle=packet.new_empty(4,64,1,0),
                valid=torch.ones(4,64,1,dtype=torch.bool),sequences=tape)
    for i in range(2):
        b, = sequences.microbatches(data,np.arange(32+i,64,2),64)
        slots = graphs._inputs(b,graphs._OBS)
        assert 'mem' in slots and slots['mem'].dtype==torch.float32
        recovered = graphs._arguments(slots)
        equal_state(bank[i],recovered['state'])
        assert not recovered['reset_before'].any()
        assert 'mem' not in recovered and 'mem' in slots
        assert not tape.starts[i].mem.any()


def test_09_resume_new_game_twins(profile,packet,tmp_path):
    from crrlv2.training.learner import AdamW
    actor = active(profile)
    opt = AdamW(actor)
    def update():
        actor.zero_grad(set_to_none=True)
        fresh = reg.initial_state(actor,len(packet))
        assert all(not x.any() for x in vars(fresh).values())
        out,state = actor.step(packet,None,fresh)
        out.act[:,0].sum().backward()
        assert opt.step(1e-5)[1]
        return sha256(opt.vector().numpy().tobytes()).hexdigest(),state.mem.detach()
    update()
    checkpoint.save(tmp_path,opt.state_dict(),update=1,config={},hashes={},summary={})
    branches = []
    for _ in range(2):
        data,info = checkpoint.load(tmp_path,mapped=True)
        assert info['update']==1 and 'mem/write' in data['p']
        opt.load_state_dict(data)
        branches.append(update())
    assert branches[0][0]==branches[1][0] and torch.equal(branches[0][1],branches[1][1])


@torch.no_grad()
def test_10_hidden_and_inactive_entities(model,packet):
    x = asymmetric(packet)
    _,s = model.step(x,None)
    y = x.clone()
    for a,b in ((88,104),(366,384),(3200,3712)):
        y[:,a:b] ^= 0x7fffffff
    y[:,40:88] ^= 0x7ff80000
    a,t = model.step(x,None,s)
    b,h = model.step(y,None,s)
    equal_logits(a,b)
    equal_state(t,h)
    # A frame with no entities can only decay a prior association.
    empty = torch.from_numpy(Reaction().push(packet.numpy().view(np.uint32),None).packed.view(np.int32))
    _,h = model.step(empty,None,s)
    lam = model.p['mem/retention_bias'].sigmoid().repeat_interleave(2)
    torch.testing.assert_close(h.mem,s.mem*lam[None,:,None,None])


@torch.no_grad()
def test_11_multistep_z2_nonzero_residual(model,packet):
    s = t = None
    assert even_hands(packet).any()
    for i,x in enumerate((packet,asymmetric(packet),packet,packet,asymmetric(packet))):
        flip,_ = mirror_public(x,x[:,:0])
        a,s = model.step(x,None,s,exact_z2=True,return_features=True,mode=FP32)
        b,t = model.step(flip,None,t,return_features=True,mode=FP32)
        assert torch.equal(a.act,b.act)
        assert torch.equal(a.tile,mirror_tiles(b.tile,even_hands(x)))
        assert torch.equal(a.features['board'].unflatten(1,(16,9)),
                           mirror_grid(b.features['board'].unflatten(1,(16,9))))
        equal_state(s,mirror_state(t))
        assert torch.equal(s.mem[:,::2],t.mem[:,1::2])
        action = packet.new_zeros(4,2)
        if i:
            assert s.orientation.all()
            action[:,0] = even_hands(x).int().argmax(1)+1
            action[:,1] = 41
        s = reg.record_action(s,x,action)
        t = reg.record_action(t,flip,mirror_echo(s.echo)[:,:2])
        equal_state(s,mirror_state(t))


@torch.no_grad()
def test_12_exact_topk_ties(profile,packet):
    model = active(profile)
    model.p['4_heads/tile_local'].zero_()
    model.p['4_heads/home_half'].zero_()
    assert torch.equal(packet,mirror_public(packet,packet[:,:0])[0])
    s = None
    for _ in range(4):
        y,s = model.step(packet,None,s)
        assert not s.orientation.any() and s.mem.any()
        equal_state(s,mirror_state(s))
        assert torch.equal(y.tile,mirror_tiles(y.tile,even_hands(packet)))
        s = reg.record_action(s,packet,packet.new_zeros(4,2))
    if profile in anci.PROFILES:
        proposal,_ = model.step(packet,None,s,anci_residual=False)
        full,_ = model.step(packet,None,s)
        assert not torch.equal(proposal.tile,full.tile)


@torch.inference_mode()
def test_13_masked_executor_forced_wait_and_seat_isolation(profile,packet):
    actor = active(profile).requires_grad_(False)
    actor._rollout_weights = reg.expand_frozen_weights(actor)
    slot = ev._RecurrentExecutor(actor,ev._RecurrentExecutor.flatten(actor),temperatures('standard'))
    seats = ev.SeatMemory(2)
    seats.prepare()
    rows = torch.tensor([0,3])
    n = ev.RECURRENT_BLOCK
    slot.prev = reg.initial_state(actor,n)
    slot.can_act = torch.zeros(n,dtype=torch.bool)
    slot.can_act[1] = True
    slot.keys = torch.arange(3*n).view(n,3)
    slot.u = packet.new_zeros(n,3712)
    slot.u[:,178] = 1<<20
    slot.u[:,192:366] = -1
    staged = reg.initial_state(actor,4)
    for x in (packet[:2],asymmetric(packet[:2])):
        slot.u[:2].copy_(x)
        staged.gather_into(rows,slot.prev,n)
        before = staged.mem.clone()
        actions,next_state = slot.forward()
        assert not actions[0].any() and not actions[2:].any()
        assert next_state.echo[0].tolist()==[0,0,0,0,0,0,1]
        assert next_state.g_init[0] and next_state.h_inv[0].any() and next_state.g_ema_slow[0].any()
        assert next_state.mem[0].any() and not torch.equal(before[0],next_state.mem[0])
        assert not next_state.mem[2:].any() and next_state.mem.isfinite().all()
        out,state = seats.forward(actor,x,rows)
        sample = ev.sample_gpu(out.act,out.tile,slot.keys[:2],slot.temps)
        assert torch.equal(actions[1],sample[1])
        seats.commit(actor,x,rows,state,actions[:2])
        staged.scatter_from(rows,next_state)
        equal_state(staged,seats.for_model(actor))
        assert not staged.mem[1:3].any()
    seats.begin(0)
    seats.prepare()
    assert not seats.for_model(actor).mem[0::2].any()
    assert torch.equal(seats.for_model(actor).mem[3],staged.mem[3])


@pytest.mark.parametrize('b,mode',[(1,FP32),(2,FP32),(2,BF16),(2,COMPENSATED)])
@torch.no_grad()
def test_14_exact_sequence_and_chunk_replay(model,packet,b,mode):
    x = packet[:b,None].repeat(1,16,1)
    x[:,1::3] = asymmetric(packet[:b])[:,None]
    actions = packet.new_zeros(b,16,2)
    actions[:,2::3] = actions.new_tensor([4,199])
    reset = torch.zeros(b,16,dtype=torch.bool)
    reset[0,7] = True
    seq,final = reg.forward_sequence(model,x,None,actions=actions,reset_before=reset,mode=mode)
    s = reg.initial_state(model,b)
    prev = []
    for i in range(16):
        prev.append(s.echo)
        out,s = model.step(x[:,i],None,s,reset_before=reset[:,i],mode=mode)
        assert torch.equal(seq.act[:,i],out.act) and torch.equal(seq.tile[:,i],out.tile),i
        s = reg.record_action(s,x[:,i],actions[:,i])
    equal_state(s,final)
    # Training consumes previous intents, including the first echo of each chunk.
    h = None
    for lo in (0,8):
        j = slice(lo,lo+8)
        result,h = model(x[:,j],x[:,j,:0],state=h,prev_actions=torch.stack(prev,1)[:,j],
                         reset_before=reset[:,j],mode=mode)
        assert torch.equal(result.act,seq.act[:,j].flatten(0,1))
        h = reg.record_action(h,x[:,lo+7],actions[:,lo+7])
    equal_state(final,h)


@pytest.mark.parametrize('mode',['spr_self','hybrid'])
@torch.no_grad()
def test_15_publication_and_world_model(profile,packet,tmp_path,mode):
    actor = active(profile,mode)
    path = publish(tmp_path,actor,7)
    other = policy(path,'cpu',BF16)
    assert other.manifest['format']==RECURRENT
    assert other.manifest['layout_sha256']==reg.layout_digest(profile)
    with np.load(path) as weights:
        assert set(weights.files)==reg.public_parameter_keys(actor)
        assert 'mem/write' in weights and not any(k.startswith('aux_') for k in weights.files)
    s = t = None
    for u in (packet,asymmetric(packet),packet):
        a,s = actor.step(u,None,s)
        b,t = other.model.step(u,None,t)
        equal_logits(a,b)
        equal_state(s,t)


def test_16_bptt_boundary_and_aux_isolation(profile,packet):
    actor = active(profile,'hybrid')
    x = asymmetric(packet[:2])[:,None].repeat(1,16,1)
    reset = torch.zeros(2,16,dtype=torch.bool)
    reset[0,8] = True
    s = reg.initial_state(actor,2)
    s.mem.requires_grad_()
    out,t = reg.forward_sequence(actor,x,None,s,reset_before=reset,actions=x.new_zeros(2,16,2),
                                 auxiliary=True,mode=FP32)
    out.aux_val[:,-1].square().sum().backward()
    assert not s.mem.grad[0].any() and s.mem.grad[1].abs().sum()>0
    for key in mem.shapes(actor.cfg):
        assert actor.p[key].grad.isfinite().all() and actor.p[key].grad.any(),key
    with torch.no_grad():
        for key in actor.p:
            if key.startswith(('aux_','4_heads/aux_')):
                actor.p[key].fill_(float('nan'))
        clean,h = reg.forward_sequence(actor,x,None,s,reset_before=reset,actions=x.new_zeros(2,16,2),
                                       auxiliary=False,mode=FP32)
        equal_logits(out,clean)
        equal_state(t,h)


def training_table(batch,profile):
    starts = {t:reg.initial_state(profile,3) for t in batch.sequences.starts}
    seq = SimpleNamespace(**dict(vars(batch.sequences),starts=starts))
    return replace(batch,sequences=seq,old_logp=batch.old_logp.clone())


def test_17_aux_targets_and_pure_rewards(profile,batch):
    table = training_table(batch,profile)
    original = table.rewards.clone()
    base = prepare_targets(table,TerminalReplay(),seed=37,need_aux=False)[0]
    for mode in ('spr_self','hybrid'):
        actor = active(profile,mode)
        teacher = {k:v.detach() for k,v in actor.p.items() if k in ('0_input/ids','aux_wm/frame','aux_wm/project')}
        data = prepare_targets(table,TerminalReplay(),seed=37,fast_data=True,aux_mode=mode,
                               spr_ema=teacher)[0]
        assert 'wm_opp' not in data and ('bv_cycle' in data)==(mode=='hybrid')
        for k in ('adv','g'):
            assert torch.equal(base[k],data[k])
        assert torch.equal(original,table.rewards)


@pytest.mark.parametrize('mode',['spr_self','hybrid'])
def test_18_native_optimizer_ppo_ppg_and_rollback(profile,batch,mode,monkeypatch):
    from crrlv2.training import learner
    # A CPU transaction has no device RNG to capture.
    monkeypatch.setattr(learner,'random_state',torch.get_rng_state)
    monkeypatch.setattr(learner,'restore_random',torch.set_rng_state)
    cfg = replace(load_profile(ROOT/'configs/human_s0_smoke'),profile=profile,
                  aux_mode=mode,actor_micro=96,fast_data=True,fast_embedding=True,
                  actor_value_distill=False,ppg_every=1)
    actor = active(profile).train()
    trainer = Learner(actor,DualLaneCritic(seed=8),**cfg.learner())
    data = targets(training_table(batch,profile),trainer)
    ticks = np.arange(0,32,2)
    b, = sequences.microbatches(data,ticks,96)
    lp = trainer._logp(actor,b)
    data['old_logp'][0,ticks] = ppo.selected(lp,b['actions']).view(3,16,2).transpose(0,1)
    ppo_stats = {}
    trainer._ppo(data,[ticks],trainer.schedule(),ppo_stats)
    assert ppo_stats['actor_steps']==1 and not any(trainer.rollbacks.values())
    before = trainer.actor_ppg_opt.vector()
    original = trainer._post_kl
    def reject(*args):
        assert not torch.equal(before,trainer.actor_ppg_opt.vector())
        return original(*args)+(np.nan if mode=='hybrid' else 1.)
    monkeypatch.setattr(trainer,'_post_kl',reject)
    trainer._ppg(data,[ticks],trainer.schedule(),{})
    assert trainer.rollbacks['ppg']==1 and trainer.rollbacks['nonfinite']==int(mode=='hybrid')
    assert torch.equal(before,trainer.actor_ppg_opt.vector()) and trainer.actor_ppg_opt.t==0
    monkeypatch.setattr(trainer,'_post_kl',original)
    saved = actor.p['mem/write'].detach().clone()
    stats = {}
    trainer._ppg(data,[ticks],trainer.schedule(),stats)
    assert stats['ppg_steps']==1 and stats['ppg']['spr']>0
    assert not torch.equal(saved,actor.p['mem/write']) and actor.p['mem/write'].isfinite().all()
    if mode=='hybrid':
        assert stats['ppg']['cycle_ce']>0


def test_orthogonal_retention_and_long_run_stability():
    rng = torch.Generator().manual_seed(642)
    lam = mem.initialize('mem/retention_bias',(4,),None).sigmoid().repeat_interleave(2)[None]
    state = torch.zeros(1,*mem.SHAPE)
    query = torch.zeros(1,8,32)
    query[...,0] = 1
    value = query.roll(1,-1)
    state,read = mem.delta_step(state,query,value,torch.ones_like(lam),lam,query)
    assert torch.equal(read,value)
    peak = state.norm()
    for t in range(1,500):
        key = torch.randn(query.shape,generator=rng)
        if t<60:
            key[...,0] = 0  # Protect the original key from direct interference.
        key = F.normalize(key,dim=-1)
        other = F.normalize(torch.randn(value.shape,generator=rng),dim=-1)
        beta = torch.rand(lam.shape,generator=rng)
        state,read = mem.delta_step(state,key,other,beta,lam,query)
        peak = torch.maximum(peak,state.norm())
        if t==59:
            signal = (read*value).sum(-1)
            torch.testing.assert_close(signal,lam**59,atol=1e-6,rtol=1e-6)
            assert signal[0,6:].min()>.83 and signal[0,:2].max()<.003
            print('Step 60 read strengths',signal[0,::2].tolist())
        if t in (199,499):
            print('Max matrix Frobenius norm through step',t+1,peak.item())
            assert peak<20 and state.isfinite().all()


@torch.no_grad()
def test_paired_heads_without_canonicalization(model):
    # Validate the operator itself independently of the outer canonical history.
    rng = torch.Generator().manual_seed(763)
    def random(*shape):
        return torch.randn(*shape,generator=rng)
    p = dict(model.p)
    b,k = 2,5
    n = b*k
    e = random(n,48,352)
    valid = torch.rand((n,48),generator=rng)>.25
    valid[0] = False
    xy = random(n,48,2)
    dec,lanes = random(n,24,352),random(n,2,64)
    matrix = random(b,*mem.SHAPE)
    reset = torch.zeros(b,k,dtype=torch.bool)
    reset[0,3] = True
    a,s = mem.forward(e,valid,xy,dec,lanes,matrix,reset,None,p,torch.matmul)
    z,t = mem.forward(e,valid,xy*xy.new_tensor([-1.,1.]),dec,lanes.flip(1),
                      mem.mirror(matrix),reset,None,p,torch.matmul)
    torch.testing.assert_close(a,z,rtol=0,atol=1e-6)
    torch.testing.assert_close(s,mem.mirror(t),rtol=0,atol=1e-6)


@pytest.mark.parametrize('width',[10,48])
def test_matrix_ridge_matches_reference(width):
    rng = np.random.default_rng(801)
    x,y = rng.normal(size=(40,width)),rng.normal(size=(40,7))
    x[:,0] = 1
    train = np.arange(40)<25
    expected = probes._ridge(x,y,train,~train)
    predicted = probes._matrix_ridge(x,y,train,~train)
    np.testing.assert_allclose(expected,predicted,atol=1e-10,rtol=1e-10)


@torch.no_grad()
def test_matrix_intervention_and_belief_probe(model,packet,tmp_path):
    _,s = model.step(asymmetric(packet),None)
    cleared = probes.intervene(s,'mem')
    equal_state(cleared,replace(s,mem=torch.zeros_like(s.mem)))
    assert s.mem.any()
    path = publish(tmp_path,model,1)
    result = probes.run_probes(path,tmp_path/'probe',pool='core80',openings=2,seed=7301,
                               steps=88,stride=8,workers=1,device='cpu',
                               probes=['memory_zeroing','belief_probe'])
    scores = result['pools']['core80']
    row = scores['memory']['mem']
    assert row['applicable'] and row['decisions'] and row['card_js']>0
    assert row['tile_js']>0 and row['wait_abs']>0
    linear = scores['linear_belief']
    assert linear['gru']==linear['hidden']
    assert set(linear['train_seeds']).isdisjoint(linear['validation_seeds'])
    for key in ('planner','gru','mem'):
        assert 0<=linear[key]['recall_at_8']<=1
        assert np.isfinite(linear[key]['elixir']['mae'])


def test_wave6_configs_and_legacy_wire():
    for name,mode in [('rs_10m_mem','spr_self'),('anci_10m_mem','spr_self'),('anci_10m_mem','hybrid')]:
        cfg = load_profile(ROOT/f'configs/wave6/{name}_{mode}.cfg')
        assert cfg.profile==name and cfg.aux_mode==mode and cfg.observation==reg.A1
        assert cfg.cuda_graphs and cfg.fast_data and cfg.seq_len==16 and not cfg.actor_value_distill
    cfg = load_profile(ROOT/'configs/exp_s1_w4_anci_hybrid_10m')
    assert cfg.profile=='anci_10m_full' and cfg.aux_mode=='hybrid' and not cfg.actor_value_distill
    assert (cfg.seed,cfg.updates,cfg.checkpoint_every)==(642,300,25)
    for name in set(reg.PROFILES)-set(mem.PROFILES):
        state = reg.initial_state(name,2)
        assert 'mem' not in reg.state_schema(name) and state.mem is None
        assert 'mem' not in vars(state)
        equal_state(state,graphs._arguments(vars(state))['state'])


@torch.inference_mode()
def test_forced_wait_collector_play_and_pool(profile,monkeypatch,tmp_path):
    """Exercise the three real forward paths on CPU without constructing a device collector."""
    from crrlv2.training.collector import Collector, _Bank
    model = active(profile).requires_grad_(False)
    model._rollout_weights = reg.expand_frozen_weights(model)
    block = ev.RECURRENT_BLOCK
    n = block//2
    with vector(1,workers=1) as env:
        opening(env)
        env.reset()
        first = env.pack_v4(**STRICT).packed.copy()
    public = np.repeat(first,n,axis=0)
    assert not (public[:,176]&63).any() and not public[:,177].any()

    class TwoFrames:
        def reset(self):
            self.tick = 0
        def get_env_state_hash(self,i):
            return 1
        def pack_v4(self,**kwargs):
            return SimpleNamespace(packed=public.copy(),oracle=None,fault=np.zeros(n,np.uint8),
                                   accepted=np.ones((n,2),np.uint8))
        def step_v4(self,*wire,out,**kwargs):
            self.tick += 5
            out.packed[:,177] = self.tick
            out.meta = dict(done=np.full(n,self.tick==10),winner=np.zeros(n),tick=np.full(n,self.tick))

    snapshots = []
    record = reg.record_action
    def observe(s,u,actions):
        assert not actions.any()
        t = record(s,u,actions)
        snapshots.append(t)
        return t
    monkeypatch.setattr(reg,'record_action',observe)
    players = [policy(publish(tmp_path,model,0),'cpu',BF16)]
    games = [dict(blue=0,red=0,seed=7301+i//2,plays=[0,0]) for i in range(n)]
    ev.play(TwoFrames(),games,players,['standard'],reaction_delay_ticks=5,strict_human_obs=True)
    assert len(snapshots)==2

    e = block//6
    owner = SimpleNamespace(e=e,l=3*e//2,cache={0:model},frozen_graph=None,temperatures={},device='cpu')
    bank = SimpleNamespace(owner=owner,groups={(0,False):torch.arange(2*e)},
                           learner_state=reg.initial_state(model,block),frozen_states={})
    owner.banks = [bank]
    pool = ev._RecurrentExecutor(model,ev._RecurrentExecutor.flatten(model),temperatures('standard'))
    pool.keys = torch.zeros(block,3,dtype=torch.long)
    pool.can_act = torch.zeros(block,dtype=torch.bool)
    pool.prev = reg.initial_state(model,block)
    stream = Reaction()
    for i in range(2):
        public[:,177] = i*5
        x = torch.from_numpy(stream.push(public,None).packed.view(np.int32))
        pool.u = x
        intent,pool.prev = pool.forward()
        assert not intent.any()
        u = torch.cat((x.view(4,owner.l,-1),x[:2*e].view(4,e//2,-1)),1)
        Collector._policy(owner,model,bank,u,u[...,:0])
        bank.learner_state = record(bank.learner_state,x,intent)
        equal_state(pool.prev,bank.learner_state)
        equal_state(snapshots[i],bank.learner_state)
    assert bank.learner_state.mem.any() and bank.frozen_states[profile].mem.any()
    done = np.zeros((4,e),bool)
    done[1,0] = done[2,-1] = True
    _Bank._reset_states(bank,done)
    assert not bank.learner_state.mem[bank.reset_before].any()
    assert bank.reset_before.sum()==3 and bank.learner_state.mem[~bank.reset_before].any()
    assert not bank.frozen_states[profile].mem[3*(e//2)-1].any()


@torch.no_grad()
def test_moving_native_trace_exact_scan(model,trace):
    words,_,actions,_ = trace
    x = words[66:82].transpose(0,1).contiguous()
    intent = actions[66:82].transpose(0,1).contiguous()
    assert intent.any()
    y,t = reg.forward_sequence(model,x,None,actions=intent,mode=FP32)
    s = None
    for i in range(16):
        z,s = model.step(x[:,i],None,s,mode=FP32)
        assert torch.equal(y.act[:,i],z.act) and torch.equal(y.tile[:,i],z.tile)
        s = reg.record_action(s,x[:,i],intent[:,i])
    equal_state(t,s)


def test_parallel_tokens_and_scan_match_step_gradients(model):
    """Exercise the batched training projection geometry entirely on the host."""
    b,k = 3,16
    n = b*k
    rng = torch.Generator().manual_seed(2019)
    def rand(*dims):
        return torch.randn(*dims,generator=rng)
    valid = rand(n,48)>0
    valid[0] = False
    features = (rand(n,48,352),valid,rand(n,48,2),rand(n,24,352),rand(n,2,64))
    h0 = rand(b,*mem.SHAPE).requires_grad_()
    reset = torch.zeros(b,k,dtype=torch.bool)
    reset[0,7] = True
    ties = torch.zeros_like(reset)
    ties[0,7:9] = True
    p = {key:model.p[key] for key in mem.shapes(model.cfg)}
    tokens = mem._tokens(*features,p,torch.matmul)
    read,state = mem.scan(tokens,h0,reset,ties)
    parallel = read@p['mem/out']
    reference,h = mem.forward(*features,h0,reset,ties,p,torch.matmul)
    torch.testing.assert_close(state,h,rtol=2e-5,atol=2e-6)
    torch.testing.assert_close(parallel,reference,rtol=2e-5,atol=2e-6)
    args = (h0,*p.values())
    grads = [torch.autograd.grad(y.square().mean(),args) for y in (parallel,reference)]
    for a,z in zip(*grads):
        assert torch.isfinite(a).all() and a.any()
        torch.testing.assert_close(a,z,rtol=1e-4,atol=1e-7)
