"""GPU acceptance with real delayed frames, two banks and intact BPTT."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from crrl.env.schema import ROOT
from crrl.models import DualLaneCritic, registry
from crrl.profiles import load_profile
from crrl.training import Collector, Learner, TerminalReplay
from crrl.training.learner import microbatches, _macro, random_state
from crrl.training.returns import prepare_targets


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



@pytest.fixture(scope='module')
def sample():
    cfg = replace(load_profile(ROOT/'configs/smoke'),rollout_steps_per_env=48,ppo_minibatches=24,critic_minibatches=48,ppg_every=1,emagnet_weight=.01)
    actor = registry.build(cfg.profile,seed=642,enabled_aux=cfg.enabled_aux).cuda()
    critic = DualLaneCritic(seed=6).cuda()
    with Collector(actor,critic,cfg.rollout()) as col:
        batch = col.collect()
    q = np.arange(88,96,2)
    x,y,_ = prepare_targets(batch,TerminalReplay(),seed=123,**cfg.targets())
    assert _macro(x,q,'ppo')[0] > 0
    return cfg,actor,critic,batch,x,y,q


def test_real_gradients(sample,monkeypatch):
    cfg,model,critic,_,x,y,q = sample
    # Exercise both the labeled and unlabeled paths on the same real inputs
    # in eager and captured backward. The short collector run has no terminals.
    y = {k: v.clone() if k in ('is_replay','win_loss_valid','win_loss') else v for k,v in y.items()}
    y['is_replay'][:,q[0],:2] = True
    y['win_loss_valid'][:,q[0],0] = True
    y['win_loss'][:,q[0],0] = 1.
    ref = {}
    for name,graph,emb in [('eager',False,False),('graph',True,False),('fast',True,True)]:
        l = Learner(deepcopy(model),deepcopy(critic),**replace(cfg,cuda_graphs=graph,fast_embedding=emb).learner())
        got = {}
        # Reuse the same graph at distinct addresses, including blank and WAIT-only rows.
        for j,q in enumerate([np.arange(0,8,2),q]):
            with torch.no_grad():
                for i,b in enumerate(microbatches(x,q,cfg.actor_microbatch_size)):
                    lp = l._logp(l.actor,b)
                    for k,v in enumerate(lp):
                        got[f'policy{j}/{i}/{k}'] = v.masked_fill(v < -1.e8,0.).clone()
        with torch.no_grad():
            t=l.critic(y['u'][:,66].flatten(0,1))
            got['value']=torch.cat([t.value_main_51,t.win_loss],-1)
        for phase in ('ppo','ppg','critic'):
            opt = l.optimizers[phase]
            def capture(lr):
                got[phase]=grads(opt.model).clone()
                return got[phase].norm(),got[phase].isfinite().all()
            monkeypatch.setattr(opt,'step',capture)
            group = q if phase!='critic' else q[:2]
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



def test_target_kl_graph_replay_uses_current_beta(sample, monkeypatch):
    cfg, actor, critic, _, x, _, q = sample
    cfg = replace(cfg, ppg_every=0, ppo_kl_target=.0015, slow_emagnet_weight=.001)
    x = dict(x, old_logp=x['old_logp'] - .05)
    results = []
    for graph in (False, True):
        learner = Learner(deepcopy(actor), deepcopy(critic), **replace(cfg, cuda_graphs=graph).learner())
        def capture(lr):
            gradient = grads(learner.actor)
            results.append(gradient)
            return gradient.norm(), gradient.isfinite().all()
        monkeypatch.setattr(learner.actor_ppo_opt, 'step', capture)
        for beta in (.25, 1.5):
            learner.kl.beta = beta
            assert learner._grad('ppo', x, q, learner.schedule())['good']
    assert not torch.equal(results[0], results[1])
    for reference, replay in zip(results[:2], results[2:]):
        torch.testing.assert_close(replay, reference)


def test_target_kl_ignores_rejected_tail(sample, monkeypatch):
    from crrl.training import sequences
    cfg, actor, critic, _, x, _, q = sample
    cfg = replace(cfg, ppg_every=0, ppo_kl_target=.0015, ppo_kl_interval=2)
    learner = Learner(deepcopy(actor), deepcopy(critic), **cfg.learner())
    learner.update_index = cfg.warmup_updates
    learner.kl.observe(.005, warmup=False)
    before = learner.kl.state_dict()
    monkeypatch.setattr(learner, '_critic', lambda *_: None)
    monkeypatch.setattr(sequences, 'groups', lambda *_: [q, q])
    scores = iter([np.zeros(3), np.full(3, .005), np.full(3, .1)])
    monkeypatch.setattr(learner, '_score', lambda *_: next(scores))
    result = learner.update(dict(x), {})
    assert result['actor_steps'] == 1 and result['rollback']['ppo'] == 1
    assert not result['target_kl']['warmup'] and result['target_kl']['final_kl'] is None
    assert learner.kl.state_dict() == before


@pytest.mark.parametrize('slow_weight', [0., .001])
def test_ppg_off_and_ema_epoch(sample,monkeypatch,slow_weight):
    cfg,actor,critic,_,x,_,q = sample
    cfg = replace(cfg,ppg_every=0,aux_grad_every=1,cuda_graphs=True,slow_emagnet_weight=slow_weight)
    learner = Learner(deepcopy(actor),deepcopy(critic),**cfg.learner())
    assert learner.actor_ppg_opt is None and 'ppg_opt' not in learner.state_dict()
    monkeypatch.setattr(learner,'_anchors',lambda *_: pytest.fail('PPG off'))
    monkeypatch.setattr(learner,'_critic',lambda *_: None)
    # Reuse real on-policy batches and inspect a single, complete epoch.
    from crrl.training import sequences
    forced = np.arange(0,8,2)
    # The collector also stores the effective action bits after click feedback.
    # Keep the synthetic WAIT-only macro consistent in both representations.
    x = dict(x,packed=x['packed'].clone(),action_flags=x['action_flags'].clone())
    x['packed'][:,forced,:,176] = 0
    x['action_flags'][:,forced] = 0
    monkeypatch.setattr(sequences,'groups',lambda *_: [forced,q,q])
    result = learner.update(x,{})
    assert result['ppo_rollback_fraction']==0 and result['ppo_planned_steps']==3
    assert result['actor_steps']==2 and not result['ppg_attempted']
    assert result['ppg_s']==0 and learner.graphs.phase=='ppo'
    assert result['aux_grad']['policy_norm']>0
    for key in cfg.enabled_aux:
        grad = result['aux_grad'][key]
        assert grad['norm']>0 and abs(grad['cosine'])<=1.
    with torch.no_grad():
        for p,prev,current in zip(learner.ema.parameters(),actor.parameters(),learner.actor.parameters()):
            assert torch.equal(p,torch.lerp(prev,current,1-learner.decay))
        assert ('slow_emagnet_kl' in result['ppo']) == bool(slow_weight)
        if slow_weight:
            for p,prev,current in zip(learner.slow_ema.parameters(),actor.parameters(),learner.actor.parameters()):
                assert torch.equal(p,torch.lerp(prev,current,1-learner.slow_decay))


@pytest.mark.parametrize('phase,kind',[('ppo','kl'),('ppg','kl'),('ppo','nan'),('ppg','inf'),('critic','nan')])
def test_fast_transaction(sample,monkeypatch,phase,kind):
    cfg,actor,critic,_,x,y,q = sample
    cfg = replace(cfg,cuda_graphs=True,fast_embedding=True)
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
        getattr(l,'_'+phase)(x,[q],l.schedule(),{})
        assert l.graphs.training is not None
    assert l.rollbacks[phase]==1 and l.rollbacks['nonfinite']==int(kind!='kl')
    assert torch.equal(opt.vector(),before[0]) and torch.equal(opt.m,before[1]) and torch.equal(opt.v,before[2])
    assert (opt.t,l.rng,l.critic_rng)==before[3:6]
    assert torch.equal(torch.nn.utils.parameters_to_vector(l.ema.parameters()),before[6])
    now=random_state()
    assert random[0]==now[0] and np.array_equal(random[1][1],now[1][1])
    assert torch.equal(random[2],now[2]) and torch.equal(random[3],now[3])



@torch.no_grad()
def test_exact_size_frozen_cache_switch_and_eviction(sample):
    """Changing the group order, weights and cache residency must not change logits or GRU state."""
    from crrl.training.graphs import FrozenGraph
    from crrl.models.recurrent_state import gather_rows, scatter_rows

    _,_,_,batch,*_ = sample
    packets = batch.packed[:,-1].flatten(0,1)[:16].contiguous()
    models = [registry.build('rs_3m_gru',seed=seed).eval().cuda().requires_grad_(False)
              for seed in (21,67)]
    for model in models:
        model._rollout_weights = registry.expand_frozen_weights(model)
    cache = FrozenGraph(rows=6, budget_rows=7)
    state = registry.initial_state(models[0],len(packets))
    sizes = ((4,3,2,2,2,2,7), (2,3,2,3,2,7), (3,2,3,2))
    for i,group_sizes in enumerate(sizes):
        torch.cuda.synchronize()
        cache.begin_rollout()
        for j,n in enumerate(group_sizes):
            rows = (torch.arange(n,device='cuda')*3+j)%len(packets)
            model = models[(i+j)%2]
            expected,next_state = registry.step(model,packets[rows],gather_rows(state,rows))
            actual,result = cache.step(model,packets,state,rows)
            assert torch.equal(expected.act,actual.act) and torch.equal(expected.tile,actual.tile)
            for k,v in next_state.items():
                assert torch.equal(v,result[k]),k
            state = scatter_rows(state,rows,result)
            assert sum(cache.graphs) <= 7 and 7 not in cache.graphs
        if i==0:
            assert set(cache.graphs)=={4,3} and cache.misses==5
        else:
            assert set(cache.graphs)=={2,3}
            assert cache.hits == sum(n<=6 for n in group_sizes)


def test_model_independent_sequence_and_graph(sample):
    """Opaque state and ordinary named parameters work without a GRU-specific adapter."""
    from crrl.models.apex import ActorOutput

    class TinyActor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.readout = torch.nn.Linear(5, 7)

        def initial_state(self, batch_size, device):
            return dict(memory=torch.zeros(batch_size, 5, device=device))

        def forward(self, obs, state, prev_actions, reset_mask, enabled_aux):
            assert not enabled_aux
            # A deliberately different layout and history update.
            z = state['memory']
            steps = []
            for x, reset in zip(prev_actions.transpose(0, 1), reset_mask.T):
                z = (z + x[:, :5].float().tanh()).masked_fill(reset[:, None], 0.)
                steps.append(self.readout(z))
            logits = torch.stack(steps, 1)
            tile = logits.new_zeros(*logits.shape[:2], 4, 576)
            return ActorOutput(logits, tile), dict(memory=z)

    _,_,critic,_,x,_,q = sample
    learner = Learner(TinyActor().cuda(),deepcopy(critic),actor_micro=48,cuda_graphs=True)
    x = dict(x)
    from copy import copy
    x['sequences'] = copy(x['sequences'])
    rows = 4*x['valid'].shape[2]
    x['sequences'].starts = {int(q[0]):learner.actor.initial_state(rows,'cuda')}
    status = learner._grad('ppo',x,q,learner.schedule())
    assert status['good'] and status['signal'] and learner.graphs.phase=='ppo'
    assert learner.actor_ppo_opt.m.abs().sum()>0
    state = learner.state_dict()
    learner.load_state_dict(state)
    assert set(state['actor']['p']) == {'readout.weight','readout.bias'}
