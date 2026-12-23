"""Wave 9. Fixed public trajectories, depth interventions and graph transactions."""
from dataclasses import asdict, replace
import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from crrlv2 import arena_report, autoelo, eval_suite, evaluation, probes
from crrlv2.env.schema import ROOT
from crrlv2.models import DualLaneCritic, registry as reg, rs_loop
from crrlv2.models.apex_deploy import temperatures
from crrlv2.models.primitives import BF16, COMPENSATED, FP32
from crrlv2.models.recurrent_state import mirror_grid
from crrlv2.models.symmetry import mirror_public, mirror_tiles, even_hands
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config, identity, validate_identity
from crrlv2.publication import policy, publish
from crrlv2.training import Collector, Learner, TerminalReplay, checkpoint, learner, prepare_targets, sequences
from crrlv2.training.schedules import option_entropy
import test_recurrent_spatial_gates as gates
import test_wave4_anci_rnad as w4
import test_wave5_eval_knobs_arena as w5
import test_wave6_associative_memory as w6
from test_recurrent_spatial_gates import packet
from test_wave4_anci_rnad import frame, deterministic
from test_wave5_eval_knobs_arena import opening

NAME = rs_loop.PROFILE
RECIPE = ROOT/'configs/wave9/recipe_w9_v1.cfg'
DEPTHS = (1,2,3,4,6,8)


@pytest.fixture
def actor():
    m = w6.active(NAME,'spr_self')
    rng = torch.Generator().manual_seed(72)
    with torch.no_grad():
        for key in (rs_loop.UP,'history/out'):
            m.p[key].normal_(0,.04,generator=rng)
    return m


@pytest.mark.parametrize('gate',[
    gates.test_01_delay_isolation,gates.test_02_current_action_cannot_affect_current_outputs,
    gates.test_06_row_reset_gather_scatter,gates.test_10_hidden_isolation,
    gates.test_16_auxiliary_isolation],ids=lambda f:f.__name__)
def test_public_gates(actor,packet,gate):
    gate(actor,packet)


@pytest.mark.parametrize('depth',DEPTHS)
@torch.no_grad()
def test_exact_z2_ties_and_physical_aux(actor,packet,depth):
    actor.think_loops_eval = depth
    gates.test_11_multistep_exact_z2(actor,packet)
    gates.test_12_symmetric_frame_preserves_history(actor,packet)
    u = gates.asymmetric(packet)
    v,_ = mirror_public(u,u[:,:0])
    x,_ = actor.step(u,None,return_features=True)
    y,_ = actor.step(v,None,return_features=True)
    assert torch.equal(x.tile,mirror_tiles(y.tile,even_hands(u)))
    assert torch.equal(x.features['decision'],y.features['decision'])
    board = y.features['board'].unflatten(1,(16,9))
    assert torch.equal(x.features['board'],mirror_grid(board).flatten(1,2))
    grid = torch.randn(2,4,3,24)
    assert torch.equal(rs_loop.upsample(grid.flatten(1,2)).flip(2),
                       rs_loop.upsample(grid.flip(2).flatten(1,2)))


def test_actual_echo_reset_stale_and_reward(actor,packet,monkeypatch):
    monkeypatch.setattr(gates,'FULL',NAME)
    gates.test_04_real_stale_keeps_submitted_intent()
    gates.test_05_empty_wait_and_tick_zero(actor)
    gates.test_07_auto_reset_clears_entire_bank_state(packet)
    gates.test_17_main_reward_isolation()


@pytest.mark.parametrize('mode',[FP32,BF16])
def test_sequence_chunk_carry(actor,packet,mode):
    w6.test_14_exact_sequence_and_chunk_replay(actor,packet,2,mode)


@pytest.mark.parametrize('mode',[FP32,BF16])
def test_initial_gate_chain_rule(frame,mode):
    actor = reg.build(NAME,seed=75,mode=mode,aux_mode='spr_self')
    assert actor.deploy_count == 10529289 and actor.think_loops_eval == 3
    assert not any(k.startswith('anci/') or k=='aux_wm/anci_future' for k in actor.p)
    assert reg.state_schema(actor)==reg.state_schema('rs_10m_full')
    up,down = actor.p[rs_loop.UP],actor.p['loop/gate_down']
    assert not up.any() and down.norm()>0
    with torch.no_grad():
        single,s = actor.step(frame,None,think_loops=1)
        for depth in DEPTHS[1:]:
            out,t = actor.step(frame,None,think_loops=depth)
            w6.equal_logits(out,single)
            w6.equal_state(s,t)
            assert torch.equal(out.aux_val,single.aux_val)
    for i in range(2):
        out,_ = actor.step(frame,None,think_loops=3)
        loss = out.act[:,0].mean()+out.tile[:,1,120].mean()+out.aux_val.square().mean()
        loss.backward()
        for key in [rs_loop.UP,'loop/geometry','loop/spatial','3_plan/1/down','3_plan/1/sqkv','3_plan/1/co']:
            grad = actor.p[key].grad
            assert grad.isfinite().all() and grad.norm()>0,key
        # The specified chain rule contains W_up.T, exactly zero at initialization.
        assert down.grad.isfinite().all() and bool(down.grad.norm()>0)==bool(i)
        if i==0:
            with torch.no_grad():
                up.add_(up.grad,alpha=-.003)
        actor.zero_grad(set_to_none=True)


@torch.no_grad()
def test_state_once_masking_and_messages(actor,frame):
    actor.think_loops_max = 4
    u = gates.asymmetric(frame)
    state = reg.initial_state(actor,len(u))
    for _ in range(3):
        stats = dict(sweep=DEPTHS)
        driver,s = actor.step(u,None,state,think_loops=3,residual_stats=stats)
        first = stats['exits'][1]['output']
        assert not torch.equal(driver.act,first.act)
        for d in DEPTHS:
            dynamic,t = actor.step(u,None,state,think_loops=d)
            w6.equal_state(s,t)
            w6.equal_logits(stats['exits'][d]['output'],dynamic)
            if d<=4:
                static,t = actor.step(u,None,state,think_loops=torch.tensor(d))
                w6.equal_logits(static,dynamic)
                w6.equal_state(s,t)
        disabled,t = actor.step(u,None,state,disable_loop_messages=True)
        w6.equal_logits(first,disabled)
        w6.equal_state(s,t)
        mixed,_ = actor.step(u,None,state,disable_loop_messages=torch.tensor([True,False]*2))
        for key in ('act','tile'):
            assert torch.equal(getattr(mixed,key)[::2],getattr(first,key)[::2])
            assert torch.equal(getattr(mixed,key)[1::2],getattr(driver,key)[1::2])
        state = reg.record_action(s,u,u.new_zeros(len(u),2))
        assert state.echo[:,-1].all() and not state.echo[:,:2].any()


@pytest.mark.parametrize('u,expected',[(1,.0015),(350,.0015),(450,.001380635621484342),
                                        (600,.000875),(850,.00025),(900,.00025)])
def test_one_based_schedule(u,expected):
    assert option_entropy(u,.0015,.00025,350,850)==pytest.approx(expected,abs=1.e-14)
    assert option_entropy(u,.0015,0,0,0)==.0015


def test_recipe_identity_and_validation():
    cfg = load_profile(RECIPE)
    direct = type(cfg)(profile=NAME,**asdict(reg.A1))
    assert direct.think_loops_max==direct.think_loops_eval==3
    variable = type(cfg)(profile=NAME,think_loops_mode='curriculum',**asdict(reg.A1))
    assert (variable.think_loops_max,variable.think_loops_eval)==(4,3)
    assert cfg == load_profile(ROOT/'configs/exp_w9_rs_loop_l3_5090_10m')
    assert cfg.think_loops_max==cfg.think_loops_eval==3 and cfg.actor_value_distill
    assert cfg.aux_mode=='spr_self' and cfg.updates==900
    assert replace(cfg,lr_scale=1.)==load_profile(ROOT/'configs/exp_w9_rs_loop_l3_lr1_5090_10m')
    small = replace(cfg,actor_micro=128,critic_micro=192,value_micro=192)
    assert replace(small,think_loops_max=1,think_loops_eval=1)==load_profile(ROOT/'configs/exp_w9_rs_loop_l1_5080_10m')
    assert replace(small,opt_entropy_decay_start=0,opt_entropy_decay_end=0,opt_entropy_floor=0.)==load_profile(
        ROOT/'configs/exp_w9_rs_loop_l3_const_5080_10m')
    for kw in (dict(opt_entropy_floor=-.1),dict(opt_entropy_floor=.002),dict(opt_entropy_floor=float('nan')),
               dict(opt_entropy_decay_start=850),dict(opt_entropy_decay_end=-1),dict(opt_entropy_decay_start=3.5)):
        with pytest.raises(ValueError):
            replace(cfg,**kw)
    for name in ('exp_s2_anci_spr_vd_rnad_10m','exp_s3_anci_v2_champ_10m','exp_w8_anci_loop_5090_10m'):
        old = load_profile(ROOT/'configs'/name)
        wire = asdict(old)
        for k in ('opt_entropy_floor','opt_entropy_decay_start','opt_entropy_decay_end',
                  'legacy_belief_aux','eval_heuristic','belief_label_clock','opt_entropy_mode','opponent_sampling'):
            del wire[k]
        assert effective_config(old)==effective_config(old,wire)==identity(old,{},None,[])['config']==wire
        manifest = ROOT/'data'/name/'config.json'
        if manifest.is_file():
            doc = json.loads(manifest.read_bytes())
            assert validate_identity(manifest,type(old)(**doc['config']),doc['hashes'])==doc
            assert reg.layout_digest(old.profile)==doc['hashes']['policy_layout']


@torch.inference_mode()
def test_frozen_weights_cache_and_aliases(actor,tmp_path,frame,monkeypatch):
    path = publish(tmp_path/'policies',actor,9)
    with np.load(path) as data:
        assert set(data.files)==reg.public_parameter_keys(actor)
    paths = [f'd{n}={path}#L={n}' for n in DEPTHS]
    entries = eval_suite._entries(paths)
    sigs = set()
    for d,e in zip(DEPTHS,entries.values()):
        model = evaluation.load_model(e,BF16,'cpu')
        sigs.add(evaluation.recurrent_signature(model,BF16,temperatures('standard')))
        ref,s = actor.step(frame,None,think_loops=d)
        got,t = model.step(frame,None)
        w6.equal_logits(ref,got)
        w6.equal_state(s,t)
    assert len(sigs)==6
    calls = []
    monkeypatch.setattr(autoelo,'play_pooled',w5._simulate(calls))
    paths = [paths[i] for i in (0,2,4)]
    plan = autoelo.run_autoelo(run_dir=paths,work_dir=tmp_path/'elo',dry_run=True)
    assert [e['think_loops'] for e in plan['selection'][0].values()]==[1,3,6]
    opts = dict(out_dir=tmp_path/'arena',pools=['classic6'],pairs=2,bootstrap=10,deck_matrix_pairs=0)
    for _ in range(2):
        report = arena_report.run_arena(paths,**opts)
        assert [a['think_loops'] for a in report['runs'].values()]==[1,3,6]
    assert calls==[('classic6',12)]
    paths[-1] = paths[-1].replace('#L=6','#L=8')
    arena_report.run_arena(paths,**opts)
    assert calls==[('classic6',12),('classic6',8)]


def test_probe_metrics(actor,tmp_path):
    path = publish(tmp_path/'policy',actor,7)
    result = probes.run_probes(path,tmp_path,pool='classic6',device='cpu',openings=2,steps=48,stride=4,
                               workers=1,loop_sweep='1,2,3,4,6',probes=('effect_oracle',))
    assert json.loads((tmp_path/'probes.json').read_text())==result
    p = result['pools']['classic6']
    assert p['loop_passes']['1']['gate_abs']==0 and len(p['loop_passes'])==6
    for v in list(p['loop_passes'].values())[1:]:
        assert 0<v['gate_abs']<=.5 and 0<v['gate_saturation']<=1
        assert v['message_rms']>0 and v['relative_delta']>0
    for v in [*p['loop_sweep'].values(),p['loop_messages']]:
        assert v['policy_kl']>0 and v['standard_policy_kl']>0
        assert v['policy_kl']==pytest.approx(v['slot_kl']+v['weighted_tile_kl'])
        assert v['conditional_tile_kl']>0
    assert sum(v['option_mass'] for v in p['oracle'].values())>0
    for v in p['oracle'].values():
        assert abs(v['option_weighted_spearman'])<=1.000001 and np.isfinite(v['expected_score'])


@pytest.mark.cuda
@pytest.mark.parametrize('depth',[1,3,6])
def test_cuda_switch_reset_padding(tmp_path,opening,depth,monkeypatch):
    # Exercise the production two-policy fixture with live gates at each depth.
    def publish_depth(folder,model,index):
        model.think_loops_eval = depth
        model.p[rs_loop.UP].normal_(0,.04,generator=torch.Generator().manual_seed(991+index))
        return publish(folder,model,index)
    monkeypatch.setattr(w5,'publish',publish_depth)
    w5.test_cuda_graph_switch_reset_padding(tmp_path,opening,NAME,COMPENSATED)


@pytest.mark.cuda
def test_cuda_forced_wait_three_drivers(tmp_path,monkeypatch):
    monkeypatch.setattr(gates,'FULL',NAME)
    gates.test_13_cuda_forced_wait_collect_play_and_pool(tmp_path,monkeypatch)


@pytest.mark.cuda
@torch.inference_mode()
def test_cuda_graph_depth_cache_and_duel(actor,frame,tmp_path):
    from types import SimpleNamespace
    path = publish(tmp_path/'policy',actor,4)
    entries = list(eval_suite._entries([f'p{d}={path}#L={d}' for d in (1,3,6)]).values())
    settings = dict(autoelo.DEFAULTS,precision=COMPENSATED,pool_envs=12)
    fast = evaluation.InferencePool(entries,dict(settings,recurrent_cuda_graphs=True))
    slow = evaluation.InferencePool(entries,dict(settings,recurrent_cuda_graphs=False))
    a,b = evaluation.SeatMemory(12),evaluation.SeatMemory(12)
    pkt = SimpleNamespace(packed=frame.repeat(6,1).numpy().view(np.uint32),oracle=None)
    for t in range(3):
        rows = np.arange(24)
        owners = ((rows+t)%3).astype(np.int32)
        keys = np.stack((rows+45,rows//12,rows*0+t),1).astype(np.uint64)
        assert np.array_equal(fast.act(pkt,owners,keys,a),slow.act(pkt,owners,keys,b))
        w5._check_state(a.states[NAME],b.states[NAME])
    assert len(fast.executors)==3
    report = probes.run_probes(path,tmp_path,openings=2,workers=1,steps=48,stride=4,
                               pool='classic6',loop_sweep='1,3,6',message_duel=True)
    result = report['pools']['classic6']['loop_messages']
    assert result['policy_kl']>0 and result['duel']['games']==4
    assert len(result['duel']['full_verdicts'])==4


def gpu_cfg(scheduled=True,mode='legacy'):
    return replace(w4.learner_config(mode,'rnad',True),profile=NAME,ticks=96,actor_value_distill=True,
                   opt_entropy_beta=.0015,opt_entropy_floor=.00025 if scheduled else 0.,
                   opt_entropy_decay_start=1 if scheduled else 0,opt_entropy_decay_end=3 if scheduled else 0,
                   think_loops_max=3,think_loops_eval=3)


@pytest.mark.cuda
@pytest.mark.parametrize('scheduled',[False,True])
def test_cuda_depth_and_live_betas(actor,scheduled,monkeypatch):
    cfg = gpu_cfg(scheduled,'spr_self')
    actor = actor.train().cuda()
    l = Learner(actor,DualLaneCritic(seed=19).cuda(),**cfg.learner())
    engine = l.graphs
    with Collector(actor,l.critic,cfg.rollout()) as c:
        batch = c.collect(think_loops=3)
    x,_,_ = prepare_targets(batch,TerminalReplay(),seed=77,fast_data=True,need_aux=False,
                            aux_mode=cfg.aux_mode,spr_ema=l.spr_ema)
    q = np.arange(64,96,2)
    samples = []
    def capture(lr):
        grad = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                          for p in actor.parameters()])
        samples.append(grad.clone())
        return grad.norm(),grad.isfinite().all()
    monkeypatch.setattr(l.actor_ppo_opt,'step',capture)
    slot = None
    for d,u in [(3,1),(3,3),(1,2),(2,1)]:
        batch.sequences.depth.fill_(d)
        batch.sequences.think_loops = d
        l.update_index = u-1
        sch = dict(l.schedule(),think_loops=d)
        mb = next(learner.microbatches(x,q,96))
        with torch.no_grad():
            ref = sequences.forward(actor,dict(mb,think_loops=d),False)
            current = sequences.forward(actor,mb,False)
            w6.equal_logits(ref,current)
        for path in (None,engine):
            l.graphs = path
            assert l._grad('ppo',x,q,sch)['good']
        assert (samples[-2]-samples[-1]).norm()/samples[-2].norm().clamp_min(1.e-12)<3.e-5
        if slot is not None:
            assert engine.training is slot
        slot = engine.training
        assert slot.slots['think_loops'].item()==d
        beta = slot.slots['betas']
        assert beta.shape==((3,) if scheduled else (2,))
        if scheduled:
            assert beta[2].item()==pytest.approx(sch['beta_opt'])
    # Weights and trajectories were held fixed. The two L3 gradients must differ
    # only for the live schedule, even with the same graph and storage addresses.
    assert torch.equal(samples[1],samples[3]) is (not scheduled)


@pytest.mark.cuda
@pytest.mark.parametrize('phase,kind',[('ppo','kl'),('ppg','nan')])
def test_cuda_graph_transaction(phase,kind,monkeypatch):
    cfg = gpu_cfg(True,'spr_self')
    l = Learner(reg.build(NAME).cuda(),DualLaneCritic().cuda(),**cfg.learner())
    with Collector(l.actor,l.critic,cfg.rollout()) as collector:
        b = collector.collect(think_loops=3)
    x,_,_ = prepare_targets(b,TerminalReplay(),seed=7,aux_mode=cfg.aux_mode,fast_data=True,spr_ema=l.spr_ema)
    opt = l.optimizers[phase]
    original = opt.step
    before = opt.vector(),opt.m.clone(),opt.v.clone(),opt.t,l.rng
    ref = l.ema.p[rs_loop.UP].clone()
    teacher = {k:v.clone() for k,v in l.spr_ema.items()}
    @torch.no_grad()
    def inject(lr):
        if kind=='nan':
            l.actor.p[rs_loop.UP].grad[0,0] = torch.nan
        status = original(lr)
        if kind=='kl':
            l.actor.p['4_heads/wait_bias'].add_(100.)
        l.ema.p[rs_loop.UP].add_(.4)
        for w in l.spr_ema.values():
            w.zero_()
        return status
    monkeypatch.setattr(opt,'step',inject)
    getattr(l,'_'+phase)(x,[np.arange(64,96,2)],l.schedule(),{})
    assert l.graphs.training is not None
    assert l.rollbacks[phase]==1 and l.rollbacks['nonfinite']==int(kind=='nan')
    assert all(torch.equal(a,b) for a,b in zip(before,(opt.vector(),opt.m,opt.v)))
    assert (opt.t,l.rng)==before[3:]
    assert torch.equal(ref,l.ema.p[rs_loop.UP])
    assert all(torch.equal(w,l.spr_ema[k]) for k,w in teacher.items())


@pytest.mark.cuda
def test_cuda_resume_twins(tmp_path):
    cfg = tmp_path/'run.cfg'
    cfg.write_text(f'@include "{w4.SMOKE}/run.cfg"\n[run]\nprofile={NAME}\n'
                   '[magnet]\nmode=rnad\nrefresh_updates=2\n'
                   '[learner]\nactor_micro=96\nppg_every=1\naux_mode=spr_self\nactor_value_distill=true\n'
                   'opt_entropy_beta=.0015\nopt_entropy_floor=.00025\n'
                   'opt_entropy_decay_start=1\nopt_entropy_decay_end=3\n'
                   '[train]\nfast_data=true\ncuda_graphs=true\nfast_embedding=true\n')
    def run(directory,*args):
        return subprocess.check_output(['bash','scripts/run.sh','run','--config',cfg,'--run-dir',directory,
                                        '--publish-history','--updates','1',*args],cwd=ROOT,text=True)
    left,right = tmp_path/'left',tmp_path/'right'
    run(left)
    shutil.copytree(left,right)
    keys = []
    for folder in (left,right):
        assert 'new-games' in run(folder,'--resume')
        state,index = checkpoint.load(folder/'checkpoints',mapped=True)
        row = json.loads((folder/'metrics.jsonl').read_text().splitlines()[-1])['learn']
        assert row['rnad_refreshed'] and not any(row['rollback'].values())
        assert row['beta_opt']==pytest.approx(.000875) and row['think_loops']==3
        assert max(row['mb0_k3'])<1.e-4 and row['ppg_steps']>0 and row['ppg']['spr']>0
        params = state['learner']['actor']['p']
        assert all(np.array_equal(v,params[k]) for k,v in state['learner']['ema'].items())
        assert np.linalg.norm(params[rs_loop.UP])>0
        keys.append((index['key'],checkpoint.digest(folder/'policies/actor_u000002.npz')))
    assert keys[0]==keys[1]
    print('RS loop new-games checkpoint and policy',*keys[0])


def test_bptt_reset_cuts_gradients(actor,packet,monkeypatch):
    gates.test_14_sequence_step_gradient_and_geometry(actor,packet,monkeypatch)


@pytest.mark.cuda
def test_cuda_cross_collect(monkeypatch):
    monkeypatch.setattr(gates,'FULL',NAME)
    gates.test_08_cuda_cross_collect_and_sequence_replay()


def test_factorized_kl_matches_enumerated_policy():
    from types import SimpleNamespace
    rng = torch.Generator().manual_seed(753)
    def random():
        return SimpleNamespace(act=torch.randn(4,7,generator=rng).double(),
                               tile=torch.randn(4,4,576,generator=rng).double())
    a,b = random(),random()
    free = torch.tensor([True,False,True,True])
    summary = probes._policy_report(probes._policy_sums(a,b,free,free[:,None].expand(-1,4)))
    def joint(x,temp):
        wait = x.act.softmax(-1)[:,:1]
        plays = (1-wait)*(x.act[:,1:]/temp).softmax(-1)
        cards = plays[:,:4,None]*(x.tile/temp).softmax(-1)
        return torch.cat((wait,plays[:,4:],cards.flatten(1)),1)
    for temp,prefix in [(1.,''),(.5,'standard_')]:
        p,q = joint(a,temp),joint(b,temp)
        assert summary[prefix+'policy_kl']==pytest.approx((p*(p/q).log()).sum(-1)[free].mean().item(),abs=1.e-12)


def test_oracle_probability_weighting():
    from collections import Counter, defaultdict
    # Two spells, each with two legal tiles. The sharp option and tile odds are 4:1.
    u = np.zeros(3712,np.uint32)
    u[176] = 3|(3<<12)
    u[1:3] = 65537
    u[104] = u[122] = 3
    ref = np.zeros((4,576,16),np.int8)
    ref[:2,0,0] = 32
    tiles = np.zeros((4,576))
    tiles[0,0] = tiles[1,1] = np.log(2.)
    a = np.array([0,np.log(2.),0,0,0,0,0])
    stats = defaultdict(Counter)
    probes._oracle(stats,u,tiles,ref,None,act=a)
    spell = probes._oracle_report(stats)['spell']
    assert spell['expected_score']==pytest.approx(.5)
    assert spell['option_mass']==pytest.approx(.75)
    assert spell['option_weighted_expected_score']==pytest.approx(.68)
    assert spell['option_weighted_spearman']==pytest.approx(.6)
    assert spell['option_weighted_top1']==pytest.approx(.8)
