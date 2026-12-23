"""Wave 5. CPU tests use real engine packets and never run a reserved opening."""
from dataclasses import asdict, replace
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2 import arena_report as arena, autoelo, eval_suite, evaluation as ev, probes
from crrlv2.env.decks import fixed
from crrlv2.env.engine import CrSimVecEnvV2, Engine
from crrlv2.env.reaction import Reaction
from crrlv2.env.schema import ROOT
from crrlv2.models import DualLaneCritic, registry
from crrlv2.models.apex_deploy import extract_legal_masks, temperatures
from crrlv2.models.primitives import BF16, COMPENSATED
from crrlv2.models.recurrent_state import zero_state
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config
from crrlv2.publication import publish
from crrlv2.training import Collector, TerminalReplay, checkpoint as cp
from crrlv2.training.returns import compute_returns, prepare_targets
from test_world_model_and_probes import batch, trace

SMOKE = ROOT/'configs/human_s0_smoke'
FULL = 'rs_10m_full'
ANCI = 'anci_10m_full'
ECHO = 'apex_10m_echo'
DEFAULTS = dict(gae_lambda_policy=.99,gae_lambda_value=.99,replay_mix_frac=.05,critic_ghost_horizon=60)


@pytest.fixture(scope='module',autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_legacy_defaults_and_config(tmp_path):
    cfg = load_profile(SMOKE)
    wire = asdict(cfg)
    for field,value in DEFAULTS.items():
        assert wire.pop(field)==value
    assert effective_config(cfg) == asdict(cfg) != wire
    path = tmp_path/'settings.cfg'
    path.write_text(f'@include "{SMOKE}/run.cfg"\n[learner]\nreplay_mix_frac=.13\n'
                    'gae_lambda_policy=1\ngae_lambda_value=0\n[rollout]\ncritic_ghost_horizon=37\n')
    current = load_profile(path)
    assert current.rollout().critic_ghost_horizon==37
    assert current.gae_lambda_policy==1 and current.gae_lambda_value==0 and current.replay_mix_frac==.13
    assert effective_config(current) != effective_config(cfg)
    report = json.loads(subprocess.check_output(['bash','scripts/run.sh','check-config','--config',path],cwd=ROOT))
    assert report['config']==asdict(current)


@pytest.mark.parametrize('key,bad',[
    ('replay_mix_frac',-.1),('replay_mix_frac',.51),('replay_mix_frac',float('nan')),
    ('gae_lambda_value',1.001),('gae_lambda_value',True),('gae_lambda_policy',float('inf')),
    ('gae_lambda_policy',-.01),('critic_ghost_horizon',-1),('critic_ghost_horizon',121),
    ('critic_ghost_horizon',False),('critic_ghost_horizon',20.5)])
def test_invalid_knob(key,bad):
    with pytest.raises(ValueError,match=key):
        replace(load_profile(SMOKE),**{key:bad})


def test_separate_credit_and_bank_cuts():
    x = np.zeros((1,8,2))
    valid = np.ones_like(x,dtype=bool)
    done = ~valid
    done[:,(2,6),:] = True
    r = dict(first_side=x,done=done,fault=x,accepted=np.stack((valid,valid),-1),winner=done.astype(int),
             episode_id=x,decision_index=x+np.arange(8)[None,:,None]//2,short_rewards=done*.2,
             v=x,vs=x,tail_v=x[:,:2],tail_vs=x[:,:2])
    base = compute_returns(r)
    old = compute_returns(r,lam_policy=.99,lam_value=.99)
    actor = compute_returns(r,lam_policy=0)
    critic = compute_returns(r,lam_value=0)
    for k in vars(base):
        np.testing.assert_array_equal(getattr(base,k),getattr(old,k))
    assert base.adv[0,0,0]==.9998*.99 and not base.adv[:,1::2].any()
    assert not actor.adv[:,0].any() and np.array_equal(actor.g,base.g)
    assert not critic.g[:,0].any() and np.array_equal(critic.adv,base.adv)
    assert np.array_equal(critic.winner,actor.winner) and not np.array_equal(critic.gs,base.gs)


def _replay():
    # Broadcast a single immutable pair to avoid allocating a 116 MiB fixture.
    replay = TerminalReplay(capacity=4096)
    replay._count = 4096
    replay._data = dict(winner=np.ones(4096,np.int8),steps_to_terminal=np.zeros(4096,np.int16),
                        u=np.broadcast_to(np.uint32(71),(4096,2,3712)))
    return replay


@pytest.mark.parametrize('fast',[False,True])
def test_mix_and_targets(batch,fast):
    cfg = dict(seed=81,fast_data=fast,need_aux=False)
    def prepare(**kw):
        # Isolate NumPy view writes when the CPU is standing in for a device.
        return prepare_targets(replace(batch,critic_packed=batch.critic_packed.clone()),_replay(),**cfg,**kw)
    x,y,stats = prepare()
    a,b,info = prepare(gae_lambda_policy=.99,gae_lambda_value=.99,replay_mix_frac=.05)
    assert stats==info and stats['replay_samples']==6
    for original,other in ((x,a),(y,b)):
        for k,v in original.items():
            if isinstance(v,torch.Tensor):
                assert torch.equal(v,other[k]),k
    for rate,expected in ((0,0),(.13,17),(.4,51),(.5,64)):
        alt,c,m = prepare(replay_mix_frac=rate)
        assert m['replay_samples']==expected and c['is_replay'].sum()==expected
        assert (c['u'][c['is_replay']]==71).all()
        assert torch.equal(alt['adv'],a['adv']) and torch.equal(alt['g'],a['g'])
    other,c,_ = prepare(gae_lambda_policy=0,gae_lambda_value=1)
    assert not torch.equal(other['adv'],a['adv']) and not torch.equal(c['y'],b['y'])


def _trajectory(h):
    public,private = [],[]
    with Engine() as tables,CrSimVecEnvV2(1,tables_handle=tables,num_threads=1,decision_ticks=5,
            command_delay_ticks=20,seed=83,include_privileged=True,auto_reset=False,
            ghost_horizon=h,ghost_idle_mode=1,enable_god_ghost=False,enable_ability_ghost=h>=30) as env:
        env.set_env_decks(0,fixed('xbow'),fixed('hog-cycle'))
        env.set_env_next_seed(0,83)
        env.reset()
        delay = Reaction()
        for i in range(100):
            a = env.pack_v4(**probes.STRICT)
            b = env.pack_v4(oracle_mode=0,include_privileged=True)
            assert not (a.fault.any() or b.fault.any())
            public.append(delay.push(a.packed,None).packed)
            private.append(b.packed.copy())
            cmd = np.zeros((2,2),np.int32)
            if i%7==0:
                for j,u in enumerate(public[-1]):
                    legal,cells = extract_legal_masks(u)
                    ids = np.flatnonzero(legal[:4])
                    if len(ids):
                        k = ids[0]
                        cmd[j] = k+1,np.flatnonzero(cells[k])[0]
            moved = env.step_v4(*(x.reshape(1) for x in cmd.flatten()),oracle_mode=0,include_privileged=True)
            assert moved.accepted.all() and not moved.fault.any()
    return tuple(torch.from_numpy(np.stack(x).view(np.int32)) for x in (public,private))


@pytest.fixture(scope='module')
def opening():
    return _trajectory(60)


@pytest.mark.parametrize('h',[0,1,19,20,37,60,80,119,120])
@torch.inference_mode()
def test_native_critic_horizons(h,opening):
    strict,priv = _trajectory(h)
    baseline,full = opening
    assert torch.equal(strict,baseline)
    assert ((priv[...,178]>>8 & 255)==h).all()
    assert not (strict[...,178] & (255<<8)).any()
    if h==0:
        assert not (priv[...,176] & (1<<18)).any()
        assert not (priv[...,178] & 12).any()
        assert torch.equal(priv[...,192:240],priv[...,240:288])
        assert torch.equal(priv[...,192:240],priv[...,288:336])
        dyn = priv[...,384:416].contiguous().view(torch.bfloat16)
        assert not dyn[...,28:40].any() and not dyn[...,46:54].any()
        assert not torch.equal(priv[...,240:288],full[...,240:288])
        assert torch.equal(priv[...,3200:],full[...,3200:])
        model = registry.build(FULL,seed=19).eval()
        states = [None,None]
        for t in (0,1,30,70,79,92):
            actions = []
            for i,packets in enumerate((strict,baseline)):
                u = packets[t]
                out,s = registry.step(model,u,None,states[i])
                keys = torch.tensor([[73,0,t],[73,1,t]])
                act = ev.sample_gpu(out.act,out.tile,keys,temperatures('standard'))
                states[i] = registry.record_action(s,u,act)
                actions.append(act)
            assert torch.equal(*actions)
    if h<=20 and h>0:
        assert torch.equal(priv[...,240:288],priv[...,288:336])


def _frozen(profile,seed):
    model = registry.build(profile,observation=registry.A1,seed=seed).eval().requires_grad_(False)
    model._rollout_weights = registry.expand_frozen_weights(model)
    return model


@pytest.mark.parametrize('profile',registry.PROFILES)
@torch.inference_mode()
def test_permanent_flat_storage_and_masked_step(profile,opening):
    x,y = (_frozen(profile,i) for i in (18,19))
    weights = [ev._RecurrentExecutor.flatten(m) for m in (x,y)]
    executor = ev._RecurrentExecutor(x,weights[0],temperatures('standard'))
    assert executor.weights.data_ptr()!=weights[0].data_ptr()
    packets = opening[0].flatten(0,1)
    inputs = packets[(packets[:,176]&63)!=0][:2]
    assert len(inputs)==2
    executor.u = inputs
    executor.prev = registry.initial_state(x,2)
    executor.can_act = torch.tensor([False,True])
    executor.keys = torch.tensor([[81,1,0],[81,0,0]])
    ref,ref_state = registry.step(y,inputs,None,executor.prev)
    first = executor.forward()
    for owner in (1,0,1):
        executor.select(owner,weights[owner])
        wire,state = executor.forward()
        assert not wire[0].any() and state.echo[0,-1]==1 and not state.echo[0,:6].any()
        if owner:
            for k,w in y.p.items():
                assert torch.equal(w,x.p[k])
                assert torch.equal(x._rollout_weights[k],y._rollout_weights[k])
                assert x._rollout_weights[k].stride()==y._rollout_weights[k].stride()
            actual,_ = registry.step(x,inputs,None,executor.prev)
            assert torch.equal(ref.act,actual.act) and torch.equal(ref.tile,actual.tile)
            assert torch.equal(state.h_inv,ref_state.h_inv)
        else:
            assert torch.equal(wire,first[0])
            assert all(torch.equal(v,getattr(first[1],k)) for k,v in vars(state).items())


def test_padding_and_inactive_state():
    state = zero_state(ANCI,8,'cpu')
    slots = zero_state(ANCI,48,'cpu')
    ix = torch.tensor([7,1,5])
    for t in vars(state).values():
        t[7].fill_(1)
        t[4].fill_(1)
    state.gather_into(ix,slots,0)
    assert slots.g_init[0] and not slots.g_init[1:].any()
    state.gather_into(ix[1:],slots,3)
    for t in vars(slots).values():
        assert not t.any()
        t[0].fill_(1)
        t[2:].fill_(1)
    state.scatter_from(ix[1:],slots)
    assert state.g_init.tolist()==[False,True,False,False,True,False,False,True]


@pytest.fixture(scope='module')
def policies(tmp_path_factory):
    root = tmp_path_factory.mktemp('arena_policies')
    paths = []
    for i,name in enumerate(('apex_6m',FULL,ANCI,ECHO)):
        model = registry.build(name,observation=registry.A1,seed=23+i)
        folder = root/('arm'+str(i))
        prov = folder/'provenance'
        prov.mkdir(parents=True)
        cfg = dict(profile=name,pool='classic6',use_action_prior=i!=0,critic_ghost_horizon=0 if i==1 else 60,
                   aux_mode=('legacy','spr_self','spr_both','belief_v2')[i],actor_value_distill=i!=1)
        (prov/'effective_config.json').write_bytes(cp.canonical(cfg))
        (prov/'environment.json').write_bytes(cp.canonical(dict(gpu=['Device 0'])))
        (prov/'source_manifest.json').write_bytes(cp.canonical(dict(source_sha256='a'*64)))
        with (folder/'metrics.jsonl').open('w') as f:
            for j in range(1,4):
                row = dict(update=j,profile=name,frames=j*64,wall_s=j,peak_reserved_gib=[12,9,30][j-1],
                           targets=dict(valid_seats=64,engine_faults=int(j==2)),
                           learn=dict(rollback=dict(ppo=1,critic=0,ppg=0,nonfinite=1),
                                      ppo={'actor_val_ev':.3},critic={'online_ev':.7}),
                           league=dict(normal_score=.6,arch_gap=.1))
                f.write(json.dumps(row)+'\n')
        paths.append(publish(folder/arena.DIRECTORIES[i],model,2))
    return paths


@pytest.mark.parametrize('seed',[97301,98301])
def test_holdout_guards(tmp_path,seed,capsys):
    for start in (seed-1,seed):
        with pytest.raises(ValueError,match='holdout'):
            eval_suite.run_suite([],tmp_path,seed=start,pairs=2)
        with pytest.raises(ValueError,match='holdout'):
            arena.run_arena(['no run'],tmp_path,seed=start,pairs=2)
        with pytest.raises(ValueError,match='holdout'):
            arena.run_arena(['no run'],tmp_path,probe_seed=start,probe_games=2,with_probes=True)
    with pytest.raises(ValueError,match='holdout'):
        arena.run_arena(['no run'],tmp_path,seed=seed-29,pairs=1,deck_matrix_pairs=1)
    with pytest.raises(ValueError,match='holdout'):
        eval_suite.run_suite([],tmp_path,pool='classic6',seed=seed-29,pairs=1)
    with pytest.raises(SystemExit):
        arena.main(['--runs','unused','--out-dir',str(tmp_path),'--allow-final-holdout-freeze'])
    with pytest.raises(SystemExit):
        eval_suite.main(['unused','--work-dir',str(tmp_path),'--allow-final-holdout-freeze'])


def _simulate(calls):
    def play(entries,jobs,settings,complete,stopping):
        calls.append((settings['eval_pool'],len(jobs)))
        for job in jobs:
            x = job['index']
            complete(job,dict(winner=1 if x%2==0 else -1,tick=100,plays=[4,3],accepted_cards=[4,3],
                              stale_by_seat=[1,0],stale_rejected=1,same_slot=[1,0],stale_same_slot=[1,0],
                              state_hash=job['seed']))
        return dict(gpu_forwards=0)
    return play


def test_opt_in_and_graph_cache(tmp_path,policies,monkeypatch,capsys):
    # Substitute a development seed in the guard. No real holdout is ever sampled.
    monkeypatch.setattr(eval_suite,'HOLDOUT_SEEDS',(301,302))
    calls = []
    monkeypatch.setattr(autoelo,'play_pooled',_simulate(calls))
    args = dict(pool='core80',pairs=1,bootstrap=10,seed=301,allow_holdout=True)
    first = eval_suite.run_suite(policies[:2],tmp_path,**args)
    assert first['holdout_evaluation'] and json.loads((tmp_path/'results.json').read_bytes())['holdout_evaluation']
    again = eval_suite.run_suite(policies[:2],tmp_path,**args)
    assert again['performance']['cache_hits']==1 and len(calls)==1
    eager = eval_suite.run_suite(policies[:2],tmp_path,recurrent_cuda_graphs=False,**args)
    assert eager['performance']['cache_hits']==0 and len(calls)==2
    with pytest.raises(ValueError,match='holdout'):
        eval_suite.run_suite(policies[:2],tmp_path,**dict(args,allow_holdout=False))
    eval_suite.main([*(str(p) for p in policies[:2]),'--work-dir',str(tmp_path),
                     '--allow-final-holdout-freeze','--seed','301','--pairs','1','--bootstrap','10'],
                    final_freeze=True)
    assert json.loads(capsys.readouterr().out)['holdout_evaluation']


def test_registry_and_native_checkpoint(tmp_path,policies):
    for i,path in enumerate(policies):
        alias,root,actual = arena._resolve('test='+str(path.parents[1]),None,tmp_path)
        assert alias=='test' and actual==path and root==path.parents[1]
    with pytest.raises(ValueError,match='update'):
        arena._resolve(policies[0],3,tmp_path)
    cfg = replace(load_profile(SMOKE),profile=FULL)
    model = registry.build(FULL,observation=registry.A1)
    from crrlv2.training import Learner
    learner = Learner(model,DualLaneCritic(),**cfg.learner())
    ck = tmp_path/'native'
    cp.save(ck/'checkpoints',dict(learner=learner.state_dict()),update=0,
            config=asdict(cfg),hashes=dict(policy_layout=registry.layout_digest(model)),summary={})
    _,_,exported = arena._resolve(ck,0,tmp_path)
    assert exported.is_relative_to(tmp_path/'exported')
    assert cp.digest(exported)==cp.digest(publish(tmp_path/'ref',model,0))
    assert set(np.load(exported).files) == registry.public_parameter_keys(model)


def test_arena_cli_reports_and_cache(tmp_path,monkeypatch,policies):
    calls = []
    monkeypatch.setattr(autoelo,'play_pooled',_simulate(calls))
    original = probes.run_probes
    probe_calls = []
    def simulate(path,folder,**opts):
        probe_calls.append(path)
        # Exercise all real CPU probe readers on a short trace, leaving the
        # complete paired duel to the CUDA integration test.
        opts.update(device='cpu',duel_every=0,workers=1)
        result = original(path,folder,**opts)
        for pool in result['pools'].values():
            pool['duel'] = dict(normal_win_rate=.5)
        return result
    monkeypatch.setattr(probes,'run_probes',simulate)
    args = ['--runs','a='+str(policies[0].parents[1]),'b='+str(policies[1]),
            '--benchmark','ref='+str(policies[3].parents[1]),'--update','2','--out-dir',str(tmp_path),
            '--pairs','2','--with-probes','--probe-games','2','--probe-steps','32','--bootstrap','20']
    arena.main(args)
    file = tmp_path/'report.json'
    body = file.read_bytes()
    r = json.loads(body)
    b = r['runs']['b']
    assert b['frames']==128 and b['sec_per_upd']==1.5 and b['learner_sps']==128/3
    assert b['wall_hours']==3/3600 and b['peak_vram_gib']==12 and b['rollbacks_total']==2
    assert b['gpu']=='Device 0' and b['ev_a']==.3 and b['ev_c']==.7 and b['faults']==1
    assert b['purity']==dict(Prior='Yes',PrivStateAux='No',OppAct='No',PrivCritic='NoGhost',
                             ValDistill='No',aux_mode='spr_self')
    assert r['runs']['a']['purity']['PrivStateAux']=='Yes' and r['runs']['a']['purity']['Prior']=='No'
    assert r['runs']['ref']['purity']['PrivStateAux']=='Yes'
    assert arena._purity({'aux_mode':'spr_both'})['OppAct']=='Yes'
    assert arena._purity({'aux_mode':'hybrid'})['OppAct']=='No'
    assert arena._purity({})['Prior'] is None
    assert calls==[('classic6',102),('core80',12)] and len(probe_calls)==3
    assert len(r['pools']['classic6']['deck_matrix']['b']['cells'])==6
    board = r['pools']['core80']['leaderboard']
    assert board['b']['vs_benchmark']['win_rate']==1 and board['a']['wr_delta']==0
    assert board['ref']['losses']==8 and board['b']['r_stale']==1/8
    assert len(board['a']['elo_ci95'])==2 and board['a']['elo_delta']==0
    md = (tmp_path/'REPORT.md').read_text()
    for text in ('NoGhost','Classic6','Core80','Mechanism probe','Recall@8','aaaaaaaaaaaa'):
        assert text in md
    arena.main(args)
    assert (tmp_path/'REPORT.md').read_text()==md
    assert file.read_bytes()==body and len(calls)==2 and len(probe_calls)==3
    arena.main(args+['--force'])
    assert len(calls)==4 and len(probe_calls)==6
    alt = arena.run_arena(policies[:2],tmp_path,benchmark=policies[2],mode='benchmark',
                          seed=6331,pairs=1,bootstrap=8,pools=['core80'])
    assert len(alt['pools']['core80']['matches'])==2 and calls[-1]==('core80',4)
    assert not alt['probes']


def test_probes_selection_and_residual(tmp_path,policies):
    report = probes.run_probes(policies[1],tmp_path,device='cpu',workers=1,openings=2,
                               pool='core80',steps=80,probes=['r_stale'])
    assert set(report['pools']['core80'])=={'decisions','completed','seconds','stale','decks'}
    from crrlv2.publication import policy
    actor = policy(policies[2],'cpu')
    decks = fixed('xbow'),fixed('hog-cycle')
    with torch.no_grad():
        actor.model.p['anci/tile'].fill_(.01)
        actor.model.p['anci/card'].fill_(.001)
    p = probes._games(actor,[(501,decks),(502,decks)],1,95,5,False,selected=['anci_residual'])
    assert p['anci_residual']['residual_norm']>0 and 'memory' not in p
    assert 0<=p['anci_residual']['flip_rate']<=1


def _check_state(actual, expected):
    for name,x in vars(expected).items():
        assert torch.equal(x,getattr(actual,name)),name


def test_paired_oracle_histories(tmp_path,policies):
    # An identical recurrent reader must score each hand identically. A second,
    # stateless peer must see those very same legal hands and Oracle maps.
    result = probes.run_probes(policies[1],tmp_path,device='cpu',workers=1,openings=2,
                               pool='classic6',steps=96,stride=4,probes=['effect_oracle'],
                               oracle_peers=[f'twin={policies[1]}',f'apex={policies[0]}'])
    body = result['pools']['classic6']
    paired = body['paired_oracle']
    assert paired['peers']['twin']==body['oracle']
    assert sum(v['hands'] for v in paired['common'].values())>0
    for kind,stats in paired['common'].items():
        assert paired['peers']['apex'][kind]['informative']==body['oracle'][kind]['informative']
        assert sum(stats['counts_by_opening'])==stats['hands']
        if stats['hands']:
            assert stats['peers']['twin']['driver_minus_peer']==0
        else:
            assert stats['driver_spearman'] is None
    assert result['oracle_peers']['twin']['policy_sha256']==result['policy_sha256']


@pytest.mark.parametrize('profile',[ECHO,FULL,ANCI])
@pytest.mark.parametrize('precision',[BF16,COMPENSATED])
@torch.inference_mode()
def test_cuda_graph_switch_reset_padding(tmp_path,opening,profile,precision):
    # Switch between two visibly different weight sets in one permanent graph.
    paths = []
    for i,bias in enumerate((-12.,12.)):
        actor = registry.build(profile,seed=i+97)
        actor.p['4_heads/wait_bias'].fill_(bias)
        if profile==ANCI:
            actor.p['anci/tile'].fill_(.01)
            actor.p['anci/card'].fill_(.001)
        paths.append(publish(tmp_path,actor,i))
    entries = list(eval_suite._entries(paths).values())
    options = dict(autoelo.DEFAULTS,precision=precision,pool_envs=32)
    graph = ev.InferencePool(entries,dict(options,recurrent_cuda_graphs=True))
    ref = ev.InferencePool(entries,dict(options,recurrent_cuda_graphs=False))
    isolated = [ev.InferencePool([e],dict(options,recurrent_cuda_graphs=True)) for e in entries]
    bank,other = ev.SeatMemory(32),ev.SeatMemory(32)
    rows = np.arange(64)
    keys = np.stack((rows%32+718,rows//32,rows*0),1).astype(np.uint64)
    public = opening[0].flatten(0,1)
    legal = public[(public[:,176]&63)!=0]
    fixed = legal[torch.arange(64)%len(legal)].clone()
    slot = None
    for t in range(8):
        frame = fixed.clone()
        owners = (rows%2).astype(np.int32)
        if t==0:
            frame[:] = public[0]
        elif t==1:
            frame[:] = public[2]
        elif t==2:
            frame[::3] = public[2]
        elif t in (3,4,5):
            # Full -> short -> full. Inactive rows must stay untouched.
            owners[:] = (t-3)%2
            if t==4:
                owners[3:] = -1
        elif t==6:
            for i in (0,7,19):
                bank.begin(i)
                other.begin(i)
            frame[[0,7,19,32,39,51]] = public[0]
        pkt = SimpleNamespace(packed=frame.numpy().view(np.uint32),oracle=None)
        before = bank.states.get(profile)
        if before is not None:
            before = before.map(torch.clone)
        a = graph.act(pkt,owners,keys,bank)
        b = ref.act(pkt,owners,keys,other)
        assert np.array_equal(a,b)
        _check_state(bank.states[profile],other.states[profile])
        assert len(graph.executors)==1
        executor = next(iter(graph.executors.values()))
        if slot is None:
            slot = executor.graph
        assert slot is not None and executor.graph is slot
        if t<=1:
            assert not a.any() and bank.states[profile].echo[:,-1].all()
            if t and profile!=ECHO:
                assert bank.states[profile].g_init.all()
        if t==2:
            assert not a[::3].any()
        if t==4:
            for name,x in vars(before).items():
                assert torch.equal(x[3:],getattr(bank.states[profile],name)[3:])
        keys[:,2] += 1
    # Reopen every physical row. Compare A -> B -> A with fresh memory and
    # separate policy buffers, including exact hidden states.
    pkt = SimpleNamespace(packed=fixed.numpy().view(np.uint32),oracle=None)
    decisions = []
    for owner in (0,1,0):
        a_mem,b_mem = ev.SeatMemory(32),ev.SeatMemory(32)
        a = graph.act(pkt,np.full(64,owner),keys,a_mem)
        b = isolated[owner].act(pkt,np.zeros(64,np.int32),keys,b_mem)
        assert np.array_equal(a,b)
        _check_state(a_mem.states[profile],b_mem.states[profile])
        decisions.append(a)
    assert np.array_equal(decisions[0],decisions[2]) and not np.array_equal(*decisions[:2])


def test_cuda_play_pooled_mixed_equivalence(policies,monkeypatch):
    entries = list(eval_suite._entries(policies).values())
    choices = [(0,1),(1,2),(2,3),(3,0)]
    jobs = [dict(index=2*i+j,actors=pair[::1-2*j],seed=8111+i,decks=(fixed('xbow'),fixed('hog-cycle')))
            for i,pair in enumerate(choices) for j in range(2)]
    records = []
    original = ev.InferencePool.act
    def observe(self,frame,owners,keys,memory):
        actions = original(self,frame,owners,keys,memory)
        records.append((owners.tobytes(),keys.tobytes(),actions.tobytes()))
        return actions
    monkeypatch.setattr(ev.InferencePool,'act',observe)
    def run(enabled):
        records.clear()
        results = {}
        settings = dict(autoelo.DEFAULTS,workers=2,pool_envs=8,recurrent_cuda_graphs=enabled)
        stats = ev.play_pooled(entries,[dict(j) for j in jobs],settings,
                               lambda j,r:results.update({j['index']:r}))
        assert len(results)==len(jobs) and stats['gpu_forwards'] and records
        return results,records.copy()
    eager,first = run(False)
    graphed,second = run(True)
    assert first==second and eager==graphed


def test_cuda_critic_ghost_ablation_train_and_eval(tmp_path):
    cfg = replace(load_profile(SMOKE),profile=FULL,ticks=96,actor_micro=96,critic_micro=32,workers=1,
                  prepack=True,fast_data=True,cuda_graphs=True)
    actor,critic = registry.build(FULL,seed=193).cuda(), DualLaneCritic(seed=12).cuda()
    def collect(h):
        rollout = replace(cfg,critic_ghost_horizon=h).rollout()
        with Collector(actor,critic,rollout) as c:
            return c.collect()
    a,b = collect(0),collect(60)
    for k in ('packed','both_actions','old_logp','dones','rewards','stale_rejected'):
        assert torch.equal(getattr(a,k),getattr(b,k)),k
    assert not torch.equal(a.critic_packed,b.critic_packed)
    assert not (a.critic_packed[...,178]&12).any() and (b.critic_packed[...,178]&4).any()
    config = tmp_path/'noghost.cfg'
    config.write_text(f'@include "{SMOKE}/run.cfg"\n[run]\nprofile={FULL}\n'
                      '[rollout]\ncritic_ghost_horizon=0\nticks=96\nprepack=true\n'
                      '[train]\ncuda_graphs=true\nfast_data=true\n'
                      '[learner]\nactor_micro=96\nreplay_mix_frac=0\n'
                      'gae_lambda_policy=.95\ngae_lambda_value=1\nppg_every=1\n')
    run = tmp_path/'arm'
    subprocess.check_output(['bash','scripts/run.sh','run','--config',config,'--run-dir',run,
                             '--updates','1','--publish-history'],cwd=ROOT)
    m = json.loads((run/'metrics.jsonl').read_text())
    assert m['targets']['PrivCritic']=='NoGhost' and not any(m['learn']['rollback'].values())
    assert m['learn']['critic_steps'] and not m['targets']['faults']
    report = arena.run_arena([f"initial={run}/policies/actor_u000000.npz",f"new={run}"],
        tmp_path/'arena',pools=['core80'],pairs=1,bootstrap=10,pool_envs=2,workers=1)
    assert report['runs']['new']['purity']['PrivCritic']=='NoGhost'
    assert report['pools']['core80']['performance']['simulated_games']==2


def test_cuda_arena_real_cached_report(tmp_path,policies):
    args = dict(runs=[policies[2]],benchmark=policies[3],out_dir=tmp_path,pairs=1,deck_matrix_pairs=1,
                bootstrap=20,pool_envs=64,workers=2,with_probes=True,probe_games=2,probe_steps=96)
    first = arena.run_arena(**args)
    assert first['pools']['classic6']['performance']['simulated_games']==62
    assert first['pools']['core80']['performance']['simulated_games']==2
    for p in first['probes']['arm2']['pools'].values():
        assert p['duel']['games']==4 and p['anci_residual']['duel']['games']==4
        assert p['anci_residual']['residual_norm']==0.
    assert 'linear_belief' in first['probes']['arm2']['pools']['core80']
    before = (tmp_path/'report.json').read_bytes()
    arena.run_arena(**args)
    assert before==(tmp_path/'report.json').read_bytes()

