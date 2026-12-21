"""CPU reference and dedicated CUDA acceptance for the two Wave 8 policies."""
from dataclasses import asdict, replace
import json

import numpy as np
import pytest
import torch

from crrlv2 import arena_report, autoelo, eval_suite, evaluation, probes
from crrlv2.env.schema import ROOT
from crrlv2.models import anci, registry as reg, DualLaneCritic
from crrlv2.models.apex_deploy import temperatures
from crrlv2.models.primitives import BF16, COMPENSATED, FP32
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config
from crrlv2.publication import observation_from_manifest, policy, publish
from crrlv2.training import Collector, Learner, TerminalReplay, graphs, learner, ppo, prepare_targets, sequences
from crrlv2.training.schedules import thinking_depth
import test_recurrent_spatial_gates as gates
import test_wave4_anci_rnad as w4
import test_wave5_eval_knobs_arena as w5
import test_wave6_associative_memory as w6
import test_wave7_stage3_coevolution as w7
from test_recurrent_spatial_gates import packet
from test_wave4_anci_rnad import frame, deterministic
from test_wave5_eval_knobs_arena import opening
from test_world_model_and_probes import batch, trace, targets

PROFILES = (anci.V2N,anci.LOOP)
DEPTHS = (1,2,4,6,8)


@pytest.fixture(params=PROFILES)
def actor(request):
    m = w6.active(request.param)
    with torch.no_grad():
        m.p['history/out'].normal_(0,.03,generator=torch.Generator().manual_seed(912))
    return m


@pytest.mark.parametrize('gate',[
    gates.test_01_delay_isolation,gates.test_02_current_action_cannot_affect_current_outputs,
    gates.test_06_row_reset_gather_scatter,gates.test_10_hidden_isolation,
    gates.test_11_multistep_exact_z2,gates.test_12_symmetric_frame_preserves_history,
    gates.test_16_auxiliary_isolation], ids=lambda f:f.__name__)
def test_public_gates(actor,packet,gate):
    gate(actor,packet)


@pytest.mark.parametrize('depth',[1,6])
def test_exact_history_at_other_depths(packet,depth):
    m = w6.active(anci.LOOP)
    m.think_loops_eval = depth
    gates.test_11_multistep_exact_z2(m,packet)
    gates.test_12_symmetric_frame_preserves_history(m,packet)


def test_echo_episode_stale_and_reward(actor,monkeypatch,packet):
    monkeypatch.setattr(gates,'FULL',actor.cfg.name)
    gates.test_04_real_stale_keeps_submitted_intent()
    gates.test_05_empty_wait_and_tick_zero(actor)
    gates.test_07_auto_reset_clears_entire_bank_state(packet)
    gates.test_17_main_reward_isolation()


def test_masked_executor_and_publication(actor,frame,tmp_path):
    w7.test_public_policy_masked_wait_and_residual_scale(actor,frame,tmp_path)


@pytest.mark.parametrize('mode',[FP32,BF16])
def test_sequence_carry(actor,packet,mode):
    w6.test_14_exact_sequence_and_chunk_replay(actor,packet,2,mode)


@pytest.mark.parametrize('profile',PROFILES)
def test_neutral_then_every_projection_learns(profile,frame):
    parent = reg.build(anci.V2,seed=57)
    m = reg.build(profile,seed=57)
    if profile==anci.V2N:
        assert all(torch.equal(w,m.p[k]) for k,w in parent.p.items())
    s = reg.record_action(reg.initial_state(m,4),frame,frame.new_tensor([[4,199]]*4))
    with torch.no_grad():
        want,t = parent.step(frame,None,s,mode=FP32)
    for step in range(2):
        y,h = m.step(frame,None,s,mode=FP32,auxiliary=False)
        if step==0:
            w6.equal_logits(want,y)
            w6.equal_state(t,h)
        gen = torch.Generator().manual_seed(7)
        value = sum((v.masked_fill(v < -1.e8,0)*torch.randn(v.shape,generator=gen)).sum()
                    for v in (y.act,y.tile))
        value.backward()
        for k,w in m.p.items():
            if not k.startswith(('anci/','history/')):
                continue
            assert w.grad is not None and w.grad.isfinite().all(),k
            output = k in (*anci.ZERO,'history/out')
            assert bool(w.grad.abs().sum()) == (step==1 or output),k
            if output and step==0:
                assert not w.any()
                with torch.no_grad():
                    w.add_(w.grad,alpha=-.001)
        m.zero_grad(set_to_none=True)


def test_soft_pool_exact_scale_and_cutoff():
    # Two legal supports with the same top-12 margin, including a completely
    # tied boundary. The basis makes every surviving candidate observable.
    x = torch.zeros(1,4,576)
    x[:,:,:12] = .5
    legal = torch.arange(576)[None,None] < torch.tensor([0,12,72,576])[None,:,None]
    ix,live,_,g = anci.candidates(x,legal,torch.zeros(1,4,dtype=torch.bool),smooth=True)
    q = torch.eye(12)[None,None].expand(1,4,-1,-1)
    def compare(x,ix,live,g,normalize):
        def lin(a,key):
            return a if key=='anci/card' else a[...,0:1]+1
        return anci._readout(x,legal,ix,live,[g],q,lin,True,None,normalize)
    raw,a = compare(x,ix,live,g,False)
    tile,b = compare(x,ix,live,g,True)
    assert torch.equal(raw,tile)
    torch.testing.assert_close(b,a/(.10+a.sum(-1,True)))
    assert not b[0,0].any()
    assert b[0,3].sum()/b[0,1].sum() > a[0,3].sum()/a[0,1].sum()
    def swap(eps):
        prop = x.clone()
        prop[:,2,11] = eps
        i,v,_,gate = anci.candidates(prop,legal,torch.zeros(1,4,dtype=torch.bool),smooth=True)
        return compare(prop,i,v,gate,True)
    for left,right in zip(swap(-1.e-4),swap(1.e-4)):
        assert (left-right).abs().max()<3.e-4


@torch.inference_mode()
@pytest.mark.parametrize('mode',[FP32,BF16,COMPENSATED])
def test_masked_dynamic_and_sweep_exact(frame,mode):
    model = w6.active(anci.LOOP)
    x = gates.asymmetric(frame)
    stats = dict(sweep=(1,2,3,4,6,8))
    y,s = model.step(x,None,mode=mode,think_loops=2,residual_stats=stats,return_features=True)
    for d,exit in stats['exits'].items():
        z,t = model.step(x,None,mode=mode,think_loops=d,return_features=True)
        w6.equal_logits(exit['output'],z)
        w6.equal_state(s,t)
        if d==2:
            w6.equal_logits(y,z)
            assert torch.equal(y.features['anci_future'],z.features['anci_future'])
        if d<=4:
            other,u = model.step(x,None,mode=mode,think_loops=torch.tensor(d),return_features=True)
            w6.equal_logits(z,other)
            w6.equal_state(t,u)
            assert torch.equal(z.features['anci_future'],other.features['anci_future'])
        assert torch.equal(exit['candidates'],stats['candidates'])
    assert not torch.equal(stats['exits'][1]['output'].tile,stats['exits'][8]['output'].tile)
    for d in (0,5):
        with pytest.raises(ValueError):
            model.step(x,None,think_loops=torch.tensor(d))


@torch.inference_mode()
def test_mode_prior_and_branch_independence(frame,monkeypatch):
    model = w6.active(anci.LOOP)
    original = anci._queries
    def intervene(*args):
        ix,valid,gates,q,bias = original(*args)
        q = q.clone()
        q[:,0,0] += 10.
        return ix,valid,gates,q,bias
    a,b = dict(trace=True),dict(trace=True)
    model.step(frame,None,residual_stats=a,think_loops=2)
    for depth,options in [(torch.tensor(2),dict(trace=True)),(2,dict(trace=True,sweep=DEPTHS))]:
        model.step(frame,None,residual_stats=options,think_loops=depth)
        assert torch.equal(options['response'],a['response'])
    monkeypatch.setattr(anci,'_queries',intervene)
    model.step(frame,None,residual_stats=b,think_loops=2)
    assert torch.equal(a['prior'],b['prior']) and torch.equal(a['entities'],b['entities'])
    for key in ('queries','response'):
        assert not torch.equal(a[key][:,0],b[key][:,0])
        assert torch.equal(a[key][:,1:],b[key][:,1:])
    for key in ('prior','response'):
        torch.testing.assert_close(a[key].sum(-1),torch.ones_like(a[key][...,0]))


def test_layout_and_legacy_identities():
    expected = {
        'apex_10m':'7c5b0b6f641fe24c3d7991be46e7b9df1a693ad0e6b0e7c0563f3fd67fc8c7fa',
        'apex_10m_echo':'b2ff07215db46f06782bfadce948a140d850a034fb6cbeaa5e107c88156184cf',
        'rs_10m_grid32':'e76f468753cc859a49ead72a571329339726486889298fe8a319b7cf952b1765',
        'rs_10m_ema':'b262674a48b6ab262e195ae2130e915b67042d9c641153738438fc762ccf8268',
        'rs_10m_full':'7203177d507afd0082bbd7631ad4bdd9bc857cee3ca8a017991183ee887ea0bf',
        'rs_10m_mem':'c398d169e8d6994a8ce95f0ec54009ba3384adbd8cd680f9573e6e8dcebaaed5',
        anci.PROFILE:'721989517adeaf05da6fba9c4548dc841637cc3c246d7037757cf311ac28832d',
        anci.V2:'9c461865258938a741a64faa13e77698b4f583707abd97b948a932208aab937f',
        anci.MEM_PROFILE:'b1e44983eb7c321f2727687eb3ab56f896b6076542b62855c71a32e2a42e1867',
    }
    assert {k:reg.layout_digest(k) for k in expected}==expected
    assert len({reg.layout_digest(k) for k in anci.SMOOTH})==3
    assert anci.layout(anci.V2N)==dict(anci.layout(anci.V2),card_pool='soft-norm-0.10')
    for p in PROFILES:
        assert reg.state_schema(p)==reg.state_schema(anci.V2)
    for cfg in (ROOT/'configs').glob('exp_s[23]*/run.cfg'):
        spec = load_profile(cfg)
        old = {k:v for k,v in asdict(spec).items() if not k.startswith('think_loops')}
        assert effective_config(spec,old)==old


def test_configs_and_one_based_curriculum():
    f = lambda u:thinking_depth(642,u,'curriculum',4)
    assert {f(i) for i in range(1,101)}=={2}
    assert {f(i) for i in range(101,301)}=={2,3}
    assert {f(i) for i in range(301,501)}=={1,2,3,4}
    assert [f(i) for i in range(280,310)]==[f(i) for i in range(309,279,-1)][::-1]
    assert thinking_depth(642,600,'fixed',3)==3
    p3,p4,big = [load_profile(ROOT/f'configs/exp_w8_{k}') for k in
                 ('anci_v2n_10m','anci_loop_10m','anci_loop_5090_10m')]
    assert replace(p3,profile=anci.LOOP,think_loops_mode='curriculum')==p4
    assert replace(p4,updates=900,actor_micro=192,critic_micro=256,value_micro=256)==big
    assert p4.aux_mode=='spr_self' and p4.actor_value_distill and p4.anci_diagnostics
    assert p4.opt_entropy_beta==.0015 and p4.tile_decay_end==90_000_000
    for kw in (dict(think_loops_mode='random'),dict(think_loops_max=3),dict(think_loops_eval=0),
               dict(think_loops_eval=True),dict(profile=anci.V2)):
        with pytest.raises(ValueError):
            replace(p4,**kw)
    assert replace(p4,think_loops_eval=8).think_loops_eval==8


def test_depth_replay_anchors_spr_and_transaction(batch,monkeypatch):
    # Exercise actual actor training and both rollback paths on a real CPU
    # two-bank trace. The transaction needs only host RNG state in this test.
    monkeypatch.setattr(learner,'random_state',torch.get_rng_state)
    monkeypatch.setattr(learner,'restore_random',torch.set_rng_state)
    cfg = replace(w4.learner_config('spr_self','rnad'),profile=anci.LOOP,
                  think_loops_mode='curriculum',think_loops_eval=6,actor_value_distill=True,
                  anci_diagnostics=True)
    actor = w6.active(anci.LOOP).train()
    l = Learner(actor,DualLaneCritic(seed=7),**cfg.learner())
    depth = l.next_depth()
    assert l.schedule()['think_loops']==depth==2
    table = w6.training_table(batch,anci.LOOP)
    table.sequences.think_loops = depth
    table.sequences.depth = torch.tensor(depth,dtype=torch.int32)
    data = targets(table,l)
    ticks = np.arange(0,32,2)
    b, = sequences.microbatches(data,ticks,96)
    inputs = graphs._inputs(b,graphs._OBS)
    assert graphs._arguments(inputs)['think_loops'].item()==depth
    assert graphs._Graph.key(inputs)==graphs._Graph.key(dict(inputs,think_loops=torch.tensor(4,dtype=torch.int32)))
    with torch.no_grad():
        # Dynamic collection versus static-maximum replay. Use actual one-step
        # forwards with the previous intent recorded on each step.
        state = b['state']
        lp = []
        for i in range(16):
            u = b['packed'].view(3,16,-1)[:,i]
            out,state = actor.step(u,None,state,auxiliary=False,think_loops=depth,
                                   prev_actions=b['prev_actions'][:,i:i+1])
            lp.append(ppo.selected(ppo.logps(out,*ppo.legal_masks(u)),b['actions'].view(3,16,2)[:,i]))
        data['old_logp'][0,ticks] = torch.stack(lp)
    called = []
    real = anci.loop_review
    def observe(*args):
        called.append((args[-2].item(),args[-1],args[11]['anci/card'].data_ptr()))
        return real(*args)
    monkeypatch.setattr(anci,'loop_review',observe)
    assert l._score(data,ticks).max()<1.e-10
    ref = l.ema.p['anci/card'].detach().clone()
    sch = l.schedule()
    before = l.actor_ppo_opt.vector()
    with monkeypatch.context() as m:
        score = l._score
        m.setattr(l,'_score',lambda *args:score(*args)+1.)
        row = {}
        l._ppo(data,[ticks],sch,row)
        assert row['actor_steps']==0 and l.rollbacks['ppo']==1
        assert torch.equal(before,l.actor_ppo_opt.vector()) and not l.actor_ppo_opt.t
    l._ppo(data,[ticks],sch,row)
    assert row['actor_steps']==1 and row['k3_pre'][0][0]<1.e-10
    assert row['anci_candidates'] and torch.equal(ref,l.ema.p['anci/card'])
    before = l.actor_ppg_opt.vector()
    teacher = {k:v.clone() for k,v in l.spr_ema.items()}
    with monkeypatch.context() as m:
        check = l._post_kl
        m.setattr(l,'_post_kl',lambda *args:check(*args)+np.nan)
        l._ppg(data,[ticks],sch,{})
        assert l.rollbacks['ppg']==1 and l.rollbacks['nonfinite']==1
        assert torch.equal(before,l.actor_ppg_opt.vector()) and not l.actor_ppg_opt.t
        assert all(torch.equal(teacher[k],v) for k,v in l.spr_ema.items())
    l._ppg(data,[ticks],sch,row)
    assert row['ppg_steps']==1 and row['ppg']['spr']>0
    assert all((d,n)==(2,4) for d,n,_ in called)
    assert {ptr for _,_,ptr in called}=={m.p['anci/card'].data_ptr() for m in (actor,l.ema)}
    l.update_index = 2
    assert l._refresh_reference() and torch.equal(actor.p['anci/card'],l.ema.p['anci/card'])
    l.update_index = 300
    saved = l.state_dict()
    l.update_index = 0
    l.load_state_dict(saved)
    assert l.next_depth()==thinking_depth(cfg.seed,301,'curriculum',4)


@torch.inference_mode()
def test_frozen_extrapolation_and_probe_sweep(tmp_path,frame,capsys):
    model = w6.active(anci.LOOP,'spr_self')
    model.think_loops_eval = 6
    path = publish(tmp_path,model,12)
    metadata = json.loads(path.with_suffix('.json').read_bytes())
    assert metadata['think_loops_eval']==6
    assert policy(path,'cpu').model.think_loops_eval==6
    with np.load(path) as f:
        assert set(f.files)==reg.public_parameter_keys(model)
    for d in DEPTHS:
        loaded = policy(f'{path}#L={d}','cpu',BF16)
        out,s = loaded.model.step(frame,None)
        ref,t = model.step(frame,None,think_loops=d)
        w6.equal_logits(out,ref)
        w6.equal_state(s,t)
    with pytest.raises(ValueError):
        observation_from_manifest(dict(metadata,think_loops_eval=0))
    with pytest.raises(ValueError):
        policy(f'{path}#L=0','cpu')
    for invalid in ('1','1,1','4,0','1,x'):
        with pytest.raises(ValueError):
            probes._depths(invalid)
    probes.main([str(path),'--think-loops','2','--loop-sweep','1,2,4,6,8',
                 '--pool','classic6','--device','cpu','--openings','2','--steps','36',
                 '--stride','4','--workers','1','--work-dir',str(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert report==json.loads((tmp_path/'probes.json').read_bytes())
    assert report['think_loops']==2 and report['loop_sweep']==list(DEPTHS)
    result = report['pools']['classic6']['loop_sweep']
    assert set(result)=={'1->2','2->4','4->6','6->8'}
    for row in result.values():
        assert row['decisions'] and row['multi_cell_cards'] and row['policy_kl']>0
        assert row['hidden_delta_l2']>0 and row['candidate_delta_l2']>0
        assert all(0<=v<=1 for k,v in row.items() if k.endswith('_rate'))
    assert 'loop_sweep.6->8' in (tmp_path/'probes.md').read_text()


def test_same_npz_arena_cache_autoelo_executor(tmp_path,monkeypatch):
    root = tmp_path/'one'
    path = publish(root/'policies',w6.active(anci.LOOP),9)
    roster = [f'd{i}={path}#L={d}' for i,d in enumerate(DEPTHS)]
    roster[-1] = f'd4={root}#L=8'
    entries = eval_suite._entries([f'{path}#L={n}' for n in DEPTHS])
    assert len({e['sha256'] for e in entries.values()})==1
    sigs = set()
    for n,e in zip(DEPTHS,entries.values()):
        m = evaluation.load_model(e,BF16,'cpu')
        assert m.think_loops_eval==n
        sigs.add(evaluation.recurrent_signature(m,BF16,temperatures('standard')))
    assert len(sigs)==5
    with pytest.raises(ValueError):
        eval_suite._entries([path,f'b={publish(root/"other",reg.build(anci.V2N),8)}#L=1'])
    calls = []
    monkeypatch.setattr(autoelo,'play_pooled',w5._simulate(calls))
    paths = [f'd{i}={path}#L={d}' for i,d in enumerate(DEPTHS)]
    auto = autoelo.run_autoelo(run_dir=paths,work_dir=tmp_path/'elo',dry_run=True)
    assert [e['think_loops'] for e in auto['selection'][0].values()]==list(DEPTHS)
    autoelo.run_autoelo(run_dir=paths[:2],work_dir=tmp_path/'elo')
    assert calls==[('core80',16)]
    calls.clear()
    folder = tmp_path/'arena'
    kwargs = dict(out_dir=folder,pairs=2,bootstrap=10,deck_matrix_pairs=0,pools=['classic6'])
    report = arena_report.run_arena(roster,**kwargs)
    assert [v['think_loops'] for v in report['runs'].values()]==list(DEPTHS)
    assert len(list((folder/'eval'/'classic6'/'cache_v2').glob('*.json')))==10
    assert calls==[('classic6',40)]
    arena_report.run_arena(roster,**kwargs)
    assert len(calls)==1
    # Same path, bytes, arm name, opening seeds and benchmark. Only L changes.
    roster[0] = f'd0={path}#L=3'
    arena_report.run_arena(roster,**kwargs)
    assert calls==[('classic6',40),('classic6',16)]
    assert ' L=3' in (folder/'REPORT.md').read_text()
    probe_depths = []
    def measure(file,target,**kw):
        probe_depths.append(kw['think_loops'])
        return dict(policy_sha256=next(iter(entries.values()))['sha256'])
    monkeypatch.setattr(probes,'run_probes',measure)
    for e in list(entries.values())*2:
        arena_report._probe(folder/'probes',e,{},False)
    assert probe_depths==list(DEPTHS)


@pytest.mark.cuda
@pytest.mark.parametrize('depth',[1,4,8])
def test_cuda_switch_reset_padding(tmp_path,opening,depth,monkeypatch):
    # Use the production mixed-seat test, with nonzero output heads at each depth.
    def publish_depth(folder,model,index):
        model.think_loops_eval = depth
        return publish(folder,model,index)
    monkeypatch.setattr(w5,'publish',publish_depth)
    monkeypatch.setattr(w5,'ANCI',anci.LOOP)
    w5.test_cuda_graph_switch_reset_padding(tmp_path,opening,anci.LOOP,COMPENSATED)


@pytest.mark.cuda
@torch.inference_mode()
def test_cuda_identical_snapshot_distinct_graphs(tmp_path,frame):
    from types import SimpleNamespace
    path = publish(tmp_path,w6.active(anci.LOOP),9)
    entries = list(eval_suite._entries([f'd{d}={path}#L={d}' for d in (1,4,8)]).values())
    settings = dict(autoelo.DEFAULTS,precision=COMPENSATED,pool_envs=12)
    fast = evaluation.InferencePool(entries,dict(settings,recurrent_cuda_graphs=True))
    slow = evaluation.InferencePool(entries,dict(settings,recurrent_cuda_graphs=False))
    a,b = evaluation.SeatMemory(12),evaluation.SeatMemory(12)
    u = frame.repeat(6,1).numpy().view(np.uint32)
    packet = SimpleNamespace(packed=u,oracle=None)
    for t in range(3):
        owners = (np.arange(24,dtype=np.int32)+t)%3
        keys = np.stack((np.arange(24)+74,np.arange(24)//12,np.full(24,t)),1).astype(np.uint64)
        assert np.array_equal(fast.act(packet,owners,keys,a),slow.act(packet,owners,keys,b))
        w5._check_state(a.states[anci.LOOP],b.states[anci.LOOP])
    assert len(fast.executors)==3


@pytest.mark.cuda
def test_cuda_masked_gradient_replays_all_depths(monkeypatch):
    cfg = replace(w4.learner_config('legacy','rnad',True),profile=anci.LOOP,ticks=96)
    actor = w6.active(anci.LOOP).train().cuda()
    l = Learner(actor,DualLaneCritic(seed=19).cuda(),**cfg.learner())
    engine = l.graphs
    q = np.arange(64,96,2)
    samples = []
    def capture(lr):
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                       for p in actor.parameters()])
        samples.append(g.clone())
        return g.norm(),g.isfinite().all()
    monkeypatch.setattr(l.actor_ppo_opt,'step',capture)
    with Collector(actor,l.critic,cfg.rollout()) as collector:
        b = collector.collect(think_loops=1)
    x,_,_ = prepare_targets(b,TerminalReplay(),seed=77,fast_data=True)
    slot = None
    for d in range(1,5):
        # Fixed-trajectory numerical comparison, without updating weights.
        b.sequences.depth.fill_(d)
        b.sequences.think_loops = d
        mb = next(learner.microbatches(x,q,96))
        with torch.no_grad():
            ref = sequences.forward(actor,dict(mb,think_loops=d),False)
            current = sequences.forward(actor,mb,False)
            w6.equal_logits(ref,current)
        logps = []
        samples.clear()
        for path in (None,engine):
            l.graphs = path
            logps.append(l._logp(actor,mb))
            assert l._grad('ppo',x,q,l.schedule())['good']
        assert all(torch.equal(a,b) for a,b in zip(*logps))
        assert engine.training is not None and engine.inference is not None
        if slot is not None:
            assert slot is engine.training
        slot = engine.training
        assert slot.slots['think_loops'].item()==engine.inference.slots['think_loops'].item()==d
        assert (samples[0]-samples[1]).norm()/samples[0].norm().clamp_min(1.e-12)<3.e-5


@pytest.mark.cuda
@pytest.mark.parametrize('profile',PROFILES)
def test_cuda_spr_ppo_ppg_anchor_updates(profile,monkeypatch):
    monkeypatch.setattr(w4,'NAME',profile)
    w4.test_cuda_graph_and_anchor_updates('spr_self')


@pytest.mark.cuda
def test_cuda_curriculum_rollout_and_replay():
    cfg = replace(w4.learner_config('spr_self','rnad',True),profile=anci.LOOP,
                  think_loops_mode='curriculum',think_loops_eval=6,actor_value_distill=True,
                  ticks=96,prepack=True,value_micro=8,frozen_graph_rows=16,anci_diagnostics=True)
    l = Learner(reg.build(anci.LOOP).cuda(),DualLaneCritic(seed=19).cuda(),**cfg.learner())
    replay = TerminalReplay()
    with Collector(l.actor,l.critic,cfg.rollout()) as collector:
        for u in (1,2):
            b = collector.collect(think_loops=l.next_depth())
            assert b.think_loops==collector.metrics['think_loops']==2
            assert l.actor.think_loops_eval==l.ema.think_loops_eval==6
            x,y,stats = prepare_targets(b,replay,seed=u,fast_data=True,
                                        aux_mode=cfg.aux_mode,spr_ema=l.spr_ema)
            row = l.update(x,y)
            assert row['think_loops']==2 and max(row['mb0_k3'])<1.e-4
            assert row['actor_steps'] and row['ppg_steps']==6 and row['ppg']['spr']>0
            assert row['rnad_refreshed']==(u==2) and not any(row['rollback'].values())
            assert not stats['faults'] and not collector.metrics['nonfinite']
            assert l.graphs.training.slots['think_loops'].item()==2
            assert l.graphs.inference.slots['think_loops'].item()==2
            del b,x,y


@pytest.mark.cuda
@pytest.mark.parametrize('phase,kind',[('ppo','kl'),('ppg','nan')])
def test_cuda_rollback(phase,kind,monkeypatch):
    monkeypatch.setattr(w4,'NAME',anci.LOOP)
    w4.test_cuda_graph_rollback(phase,kind,monkeypatch)


@pytest.mark.cuda
def test_cuda_resume_and_verify(tmp_path,monkeypatch):
    from crrlv2.verify import verify
    monkeypatch.setattr(w4,'NAME',anci.LOOP)
    w4.test_cuda_cli_exploiter_and_reference_twins(anci.LOOP,tmp_path)
    assert verify()['diff_bits']==0
