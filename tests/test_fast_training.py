"""GPU acceptance on real delayed A1 packets for the opt-in training path."""
from copy import deepcopy
from dataclasses import replace
import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from crrlv2.env.decks import CLASSIC6, fixed
from crrlv2.env.engine import vector
from crrlv2.env.reaction import Reaction
from crrlv2.env.schema import ROOT
from crrlv2.models import DualLaneCritic, registry
from crrlv2.models.apex_deploy import extract_legal_masks
from crrlv2.profiles import load_profile
from crrlv2.training import Collector, Learner, TerminalReplay, checkpoint
from crrlv2.training.learner import microbatches, normalize_advantages, random_state
from crrlv2.training.returns import prepare_targets

PROFILE = ROOT/'configs/human_s0_smoke'
FULL = 'rs_10m_full'


@pytest.fixture(scope='module',autouse=True)
def deterministic():
    old = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(old)
    torch.set_num_threads(threads)


def error(label, ref, val):
    a,b = ref.detach().double(),val.detach().double()
    assert a.shape==b.shape and a.isfinite().all() and b.isfinite().all()
    diff = a-b
    norm = float(diff.norm()/a.norm().clamp_min(1.e-20))
    peak = float(diff.abs().max())
    print(label,'relative_l2',norm,'max_abs',peak)
    assert norm <= 1.e-4


def grads(model):
    return torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).ravel()
                      for p in model.parameters()])


def ability():
    # Delay the real public Queen frame through the same pre-submit buffer.
    deck = fixed(['ArcherQueen',*CLASSIC6['xbow'][1:]])
    with vector(1) as env:
        env.set_env_decks(0,deck,fixed())
        env.set_env_next_seed(0,2)
        env.reset()
        z = np.zeros(1,np.int32)
        opts = dict(strict_human_obs=True,oracle_mode=0,include_privileged=False)
        delay = Reaction()
        b = env.pack_v4(**opts)
        for t in range(132):
            u = delay.push(b.packed,None).packed
            if u[0,176] & 48:
                slot = 5 if u[0,176] & 16 else 6
                return torch.from_numpy(u[0].view(np.int32)).cuda(),slot
            if t==72:
                tile = np.flatnonzero(extract_legal_masks(u[0])[1][0])[0]
                b = env.step_v4(z+1,z+int(tile),z,z,**opts)
                assert b.accepted.all()
            else:
                b = env.step_v4(z,z,z,z,**opts)
    pytest.fail('missing real ability')


def _replay(pairs):
    ring = TerminalReplay(capacity=4096,seed=7)
    ring._allocate()
    ring._count = 4096
    ring._data['u'][:] = pairs[0,0,0].cpu().numpy().view(np.uint32)
    ring._data['winner'].fill(1)
    ring._data['steps_to_terminal'].fill(3)
    ring._data['decision_index'].fill(0)
    return ring


@pytest.fixture(scope='module')
def sample():
    cfg = replace(load_profile(PROFILE),profile=FULL,actor_micro=96,ticks=96,ppg_every=1)
    actor = registry.build(FULL,seed=642).cuda()
    critic = DualLaneCritic(seed=6).cuda()
    with Collector(actor,critic,cfg.rollout()) as col:
        batch = col.collect()
    assert batch.stale_rejected.any()
    assert batch.sequences.reset_before[:,:2].all()
    assert not (batch.packed[:,:2,:,176]&63).any()
    play = batch.packed[:,:,:,176]
    assert ((play & (play>>8) & 15)>0).any()
    return cfg,actor,critic,batch


def test_fast_targets(sample):
    cfg,actor,critic,batch = sample
    # Exercise both a committed terminal reservoir and still open rows.
    batch = replace(batch,dones=batch.dones.clone())
    batch.dones[:,-2:,:2] = True
    source = batch.critic_packed.clone()
    pairs = source.view(4,cfg.ticks,2,-1,3712).transpose(2,3)
    for aux in (False,True):
        a,b = _replay(pairs),_replay(pairs)
        before = prepare_targets(batch,a,seed=27,need_aux=aux)
        after = prepare_targets(batch,b,seed=27,need_aux=aux,fast_data=True)
        assert before[2]==after[2] and after[2]['replay_samples']>0
        assert after[2]['replay_inserted'] > 0
        for key,v in a._data.items():
            assert np.array_equal(v,b._data[key]),key
        assert torch.equal(batch.critic_packed,source)
        assert before[0]['sequences'] is after[0]['sequences']
        for left,right in zip(before[:2],after[:2]):
            assert left.keys()==right.keys()
            for k in left.keys()-{'sequences'}:
                assert torch.equal(left[k],right[k]),k
        assert a._pending.keys()==b._pending.keys()
        for key,game in a._pending.items():
            for old,new in zip(game.saved,b._pending[key].saved,strict=True):
                assert old['decision_index']==new['decision_index']
                assert np.array_equal(old['u'],new['u'])


def _targets(batch,fast):
    x,y,_=prepare_targets(batch,TerminalReplay(),seed=1,fast_data=fast)
    x['adv'],_=normalize_advantages(x['adv'],x['valid'] & ((x['packed'][...,176]&63)!=0))
    return x,y


def test_real_gradients(sample,monkeypatch):
    cfg,model,critic,batch = sample
    ref = {}
    for name,data,graph,emb in [('eager',False,False,False),('L1',True,False,False),
                                ('graph',True,True,False),('fast',True,True,True)]:
        x,y = _targets(batch,data)
        l = Learner(deepcopy(model),deepcopy(critic),**replace(cfg,cuda_graphs=graph,fast_embedding=emb).learner())
        # Include a real ability intent and its delayed echo in the gradient check.
        u,slot = ability()
        x['packed'] = x['packed'].clone()
        x['actions'] = x['actions'].clone()
        seq = x['sequences']
        x['sequences'] = deepcopy(seq)
        x['packed'][0,68,0] = u
        x['actions'][0,68,0,0] = slot
        x['actions'][0,68,0,1] = 0
        x['sequences'].prev_actions[0,70,0] = registry.record_action(
            registry.initial_state(l.actor,1),u[None],u.new_tensor([[slot,0]])).echo[0]
        got = {}
        # Reuse the same graph at distinct addresses, including blank and WAIT-only rows.
        for j,q in enumerate([np.arange(0,32,2),np.arange(64,96,2)]):
            with torch.no_grad():
                for i,b in enumerate(microbatches(x,q,96)):
                    lp = l._logp(l.actor,b)
                    for k,v in enumerate(lp):
                        got[f'policy{j}/{i}/{k}'] = v.masked_fill(v < -1.e8,0.).clone()
        with torch.no_grad():
            t=l.critic(y['u'][:,66].flatten(0,1))
            got['value']=torch.cat([t.long_51,t.short_51,t.wdl],-1)
        for phase in ('ppo','ppg','critic'):
            opt = l.optimizers[phase]
            def capture(lr):
                got[phase]=grads(opt.model).clone()
                return got[phase].norm(),got[phase].isfinite().all()
            monkeypatch.setattr(opt,'step',capture)
            group = q if phase!='critic' else q[:8]
            anchor = l._anchors(x,[q])[0] if phase=='ppg' else None
            assert l._grad(phase,y if phase=='critic' else x,group,l.schedule(),anchor)['good']
        if not ref:
            ref=got
        else:
            for key in ('policy','value','ppo','ppg','critic'):
                keys=[k for k in ref if k.startswith(key)]
                a,b=[torch.cat([result[k].flatten() for k in keys]) for result in (ref,got)]
                error(name+' '+key,a,b)
                if not emb or key in ('policy','value'):
                    assert torch.equal(a,b)


def test_graph_live_tensors(sample):
    # Reuse one capture across changed counts, prior, entropy, EMA and weights.
    cfg,actor,critic,batch = sample
    x,_ = _targets(batch,True)
    learners = [Learner(deepcopy(actor),deepcopy(critic),
                        **replace(cfg,cuda_graphs=g,mode='emagnet_fwd').learner())
                for g in (False,True)]
    first = None
    for start,beta in ((64,.04),(65,.009)):
        for l in learners:
            schedule = dict(l.schedule(),beta_prior=beta,beta_tile=beta/5)
            metrics = {}
            l._ppo(x,[np.arange(start,start+32,2)],schedule,metrics)
            assert metrics['actor_steps']==1
            assert not any(l.rollbacks.values())
        if first is None:
            first = learners[1].graphs.training
        assert first is not None and learners[1].graphs.training is first
        a,b = learners
        for left,right in ((a.actor,b.actor),(a.ema,b.ema)):
            assert all(torch.equal(p,q) for p,q in zip(left.parameters(),right.parameters(),strict=True))
        assert torch.equal(a.actor_ppo_opt.m,b.actor_ppo_opt.m)
        assert torch.equal(a.actor_ppo_opt.v,b.actor_ppo_opt.v)


def test_graph_phase_eviction_preserves_live_workspaces(sample, monkeypatch):
    """Cross a full CUDA stream pool rotation with two long-lived readers."""
    from weakref import WeakValueDictionary
    from crrlv2.training import graphs, ppo, sequences

    cfg, model, critic, batch = sample
    cfg = replace(cfg, cuda_graphs=True, fast_embedding=True)
    learner = Learner(deepcopy(model), deepcopy(critic), **cfg.learner())
    data, _ = _targets(batch, True)
    q = np.arange(64, 96, 2)
    b = next(microbatches(data, q, cfg.actor_micro))
    frozen = deepcopy(model).eval().requires_grad_(False)
    frozen._rollout_weights = registry.expand_frozen_weights(frozen)
    reader = graphs.FrozenGraph(64)
    u = b['packed'][:64].contiguous()
    state = registry.initial_state(frozen, len(u))

    # Detect aliasing *before* a graph destructor can poison the CUDA context.
    live = WeakValueDictionary()
    enter = torch.cuda.graph.__enter__
    def check(ctx):
        handle = ctx.capture_stream.cuda_stream
        assert handle not in live
        live[handle] = ctx.cuda_graph
        return enter(ctx)
    monkeypatch.setattr(torch.cuda.graph, '__enter__', check)

    with torch.no_grad():
        ref = reader.step(frozen, u, state)[0].act.clone()
    assert np.isfinite(learner._score(data, q)).all()
    for i in range(35):
        phase = 'ppg' if i % 2 else 'ppo'
        anchors = learner._anchors(data, [q])[0] if phase == 'ppg' else None
        result = learner._grad(phase, data, q, learner.schedule(), anchors)
        assert result['good'] and result['signal'] and len(live) == 3
        torch.cuda.empty_cache()
        assert np.isfinite(learner._score(data, q)).all()
        with torch.no_grad():
            assert torch.equal(reader.step(frozen, u, state)[0].act, ref)
            out = sequences.forward(learner.actor, b, False)
            expected = ppo.logps(out, *ppo.legal_masks(b['packed']))
            actual = learner._logp(learner.actor, b)
            assert all(torch.equal(x, y) for x, y in zip(actual, expected, strict=True))


@pytest.mark.parametrize('phase,kind',[('ppo','kl'),('ppg','kl'),('ppo','nan'),('ppg','inf'),('critic','nan')])
def test_fast_transaction(sample,monkeypatch,phase,kind):
    cfg,actor,critic,batch = sample
    x,y = _targets(batch,True)
    cfg = replace(cfg,cuda_graphs=True,fast_embedding=True,mode='emagnet_fwd')
    l = Learner(deepcopy(actor),deepcopy(critic),**cfg.learner())
    opt = l.optimizers[phase]
    original = opt.step
    before = (opt.vector().clone(),opt.m.clone(),opt.v.clone(),opt.t,l.rng,l.critic_rng,
              torch.nn.utils.parameters_to_vector(l.ema.parameters()).clone())
    random = random_state()
    @torch.no_grad()
    def inject(lr):
        if kind!='kl':
            next(p for p in opt.model.parameters() if p.grad is not None).grad.flatten()[0]=float(kind)
        result = original(lr)
        if kind=='kl':
            opt.model.p['4_heads/wait_bias'].add_(40.)
        torch.rand(8,device='cuda')
        return result
    monkeypatch.setattr(opt,'step',inject)
    if phase=='critic':
        l._critic(y,l.schedule(),{})
    else:
        getattr(l,'_'+phase)(x,[np.arange(64,96,2)],l.schedule(),{})
        assert l.graphs.training is not None
    assert l.rollbacks[phase]==1 and l.rollbacks['nonfinite']==int(kind!='kl')
    assert torch.equal(opt.vector(),before[0]) and torch.equal(opt.m,before[1]) and torch.equal(opt.v,before[2])
    assert (opt.t,l.rng,l.critic_rng)==before[3:6]
    assert torch.equal(torch.nn.utils.parameters_to_vector(l.ema.parameters()),before[6])
    now=random_state()
    assert random[0]==now[0] and np.array_equal(random[1][1],now[1][1])
    assert torch.equal(random[2],now[2]) and torch.equal(random[3],now[3])


def test_fast_twins(tmp_path):
    cfg=tmp_path/'run.cfg'
    cfg.write_text(f'@include "{PROFILE}/run.cfg"\n[run]\nprofile={FULL}\n'
                   '[train]\nfast_data=true\ncuda_graphs=true\nfast_embedding=true\n'
                   '[rollout]\nprepack=true\nfrozen_graph_rows=16\nvalue_micro=8\n'
                   '[learner]\nseq_len=16\nactor_micro=96\nwait_bias_init=0\nmana_prior_kl_weight=0\nfull_elixir_leak_weight=0\n')
    cmd=['bash','scripts/run.sh']
    subprocess.check_output([*cmd,'check-config','--config',cfg],cwd=ROOT)
    left,right = tmp_path/'left',tmp_path/'right'
    def run(folder,*extra):
        return subprocess.check_output([*cmd,'run','--config',cfg,'--run-dir',folder,
                                        '--updates','1','--publish-history',*extra],cwd=ROOT,text=True)
    run(left)
    shutil.copytree(left,right)
    for d in (left,right):
        assert 'new-games' in run(d,'--resume')
        row = json.loads((d/'metrics.jsonl').read_text().splitlines()[-1])
        assert row['collector']['state_reset_rows']==48 and row['learn']['ppg_steps']
        assert not any(row['learn']['rollback'].values())
    heads=[checkpoint.load(d/'checkpoints',verify_only=True)[1] for d in (left,right)]
    assert heads[0]==heads[1] and heads[0]['update']==2
    print('fast two-branch checkpoint',*[i['key'] for i in heads])
    assert checkpoint.digest(left/'policies/actor_u000002.npz')==checkpoint.digest(right/'policies/actor_u000002.npz')


@torch.no_grad()
def test_pipelined_rollout_and_frozen_switches():
    cfg=replace(load_profile(PROFILE),profile=FULL,ticks=48,envs_per_chip=8)
    actor=registry.build(FULL,seed=123).cuda()
    critic=DualLaneCritic(seed=456).cuda()
    other=registry.build(FULL,seed=312).cuda()
    other.p['4_heads/wait_bias'].add_(2.)
    opponents={0:actor,1:other}
    def play(fast):
        opt=replace(cfg,prepack=fast,frozen_graph_rows=16 if fast else 0,value_micro=16 if fast else 0)
        with Collector(actor,critic,opt.rollout(),opponents=opponents) as col:
            trajectory=[col.collect(),col.collect()]
            frozen=[bank.frozen_states[FULL] for bank in col.banks]
            assert len(col.cache)==2
            if fast:
                assert col.frozen_graph.capture is not None
        return trajectory,frozen
    old,prev=play(False)
    new,curr=play(True)
    for a,b in zip(old,new):
        for key in ('packed','critic_packed','both_actions','old_logp','accepted','stale_rejected',
                    'transition_mask','reset_before','prev_actions','dones'):
            left,right=getattr(a,key),getattr(b,key)
            assert torch.equal(left,right), key
        for key in ('v','vs','tail_v','tail_vs'):
            error('split '+key,getattr(a,key),getattr(b,key))
    for a,b in zip(prev,curr):
        for k in vars(a):
            assert torch.equal(getattr(a,k),getattr(b,k)),k

