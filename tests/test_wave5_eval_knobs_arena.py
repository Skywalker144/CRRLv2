"""Wave 5. CPU tests use real engine packets and never run a reserved opening."""
from dataclasses import asdict, replace
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2 import arena_report as arena, autoelo, eval_suite, evaluation as ev
from crrlv2.env.decks import fixed
from crrlv2.env.engine import vector
from crrlv2.env.reaction import Reaction
from crrlv2.env.schema import ROOT
from crrlv2.models import registry
from crrlv2.models.apex_deploy import extract_legal_masks, temperatures
from crrlv2.models.primitives import BF16, COMPENSATED
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config
from crrlv2.publication import publish
from crrlv2.training import TerminalReplay, checkpoint as cp
from crrlv2.training.returns import compute_returns, prepare_targets

SMOKE = ROOT/'configs/smoke'
DEFAULTS = dict(gae_lambda_policy=.99,gae_lambda_value=1.,replay_mix_frac=.05)


@pytest.fixture(scope='module',autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_joint_defaults_and_config(tmp_path):
    cfg = load_profile(SMOKE)
    wire = asdict(cfg)
    for field,value in DEFAULTS.items():
        assert wire.pop(field)==value
    assert effective_config(cfg) == asdict(cfg) != wire
    path = tmp_path/'settings.cfg'
    path.write_text(f'@include "{SMOKE}/run.cfg"\n[learner]\nreplay_mix_frac=.13\n'
                    'gae_lambda_policy=1\ngae_lambda_value=0\n')
    current = load_profile(path)
    assert current.gae_lambda_policy==1 and current.gae_lambda_value==0 and current.replay_mix_frac==.13
    assert effective_config(current) != effective_config(cfg)
    report = json.loads(subprocess.check_output(['bash','scripts/run.sh','check-config','--config',path],cwd=ROOT))
    assert report['config']==asdict(current)


@pytest.mark.parametrize('key,bad',[
    ('replay_mix_frac',-.1),('replay_mix_frac',.51),('replay_mix_frac',float('nan')),
    ('gae_lambda_value',1.001),('gae_lambda_value',True),('gae_lambda_policy',float('inf')),
    ('gae_lambda_policy',-.01)])
def test_invalid_knob(key,bad):
    with pytest.raises(ValueError,match='replay' if key=='replay_mix_frac' else key):
        replace(load_profile(SMOKE),**{key:bad})


def test_separate_credit_and_bank_cuts():
    x = np.zeros((1,8,2))
    valid = np.ones_like(x,dtype=bool)
    done = ~valid
    done[:,(2,6),:] = True
    r = dict(first_side=x,done=done,fault=x,accepted=np.stack((valid,valid),-1),winner=done.astype(int),
             episode_id=x,decision_index=x+np.arange(8)[None,:,None]//2,v=x,tail_v=x[:,:2])
    base = compute_returns(r)
    explicit = compute_returns(r,lam_policy=.99,lam_value=1.)
    actor = compute_returns(r,lam_policy=0)
    critic = compute_returns(r,lam_value=0)
    for k in vars(base):
        np.testing.assert_array_equal(getattr(base,k),getattr(explicit,k))
    assert base.adv[0,0,0]==.9998*.99 and not base.adv[:,1::2].any()
    assert not actor.adv[:,0].any() and np.array_equal(actor.g,base.g)
    assert not critic.g[:,0].any() and np.array_equal(critic.adv,base.adv)
    assert np.array_equal(critic.winner,actor.winner) and base.g[0,0,0]==.9998


def _replay():
    # Broadcast a single immutable pair to avoid allocating a 116 MiB fixture.
    replay = TerminalReplay(capacity=4096)
    replay._count = 4096
    replay._data = dict(winner=np.ones(4096,np.int8),steps_to_terminal=np.zeros(4096,np.int32),
                        is_self_play=np.ones(4096,bool),
                        u=np.broadcast_to(np.uint32(71),(4096,2,3712)))
    return replay


@pytest.mark.parametrize('fast',[False,True])
def test_mix_and_targets(fast):
    # Sixteen steps, alternating banks. Their non-zero tails exercise both lambdas.
    x = torch.zeros((1,16,8),dtype=torch.int32)
    pair = torch.zeros((1,16,16,3712),dtype=torch.int32)
    batch = dict(packed=pair,first_side=x,rewards=x,stale_rejected=x[...,None].bool(),
        dones=x.bool(),faults=x,accepted=torch.ones((1,16,8,2),dtype=torch.bool),episode_id=x,opponent_slots=x,
        decision_index=x+torch.arange(16)[None,:,None]//2,v=x.float(),tail_v=torch.ones(1,2,8),
        actions=torch.zeros(1,16,12,2,dtype=torch.int32),old_logp=torch.zeros(1,16,12),
        learner_valid=torch.ones(1,16,12,dtype=torch.bool),action_flags=pair[:, :, :12, 176],sequences=None)
    cfg = dict(seed=81,fast_data=fast,enabled_aux=frozenset())
    def prepare(**kw):
        # Isolate NumPy view writes when the CPU is standing in for a device.
        return prepare_targets(SimpleNamespace(**batch,critic_packed=pair.clone()),_replay(),**cfg,**kw)
    x,y,stats = prepare()
    a,b,info = prepare(gae_lambda_policy=.99,gae_lambda_value=1.,replay_mix_frac=.05)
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
        assert torch.equal(c['win_loss_valid'], c['is_replay'])
        assert (c['win_loss'][c['is_replay']]==1).all()
    other,c,_ = prepare(gae_lambda_policy=0,gae_lambda_value=0)
    assert not torch.equal(other['adv'],a['adv']) and not torch.equal(c['y'],b['y'])


@pytest.fixture
def opening(profile):
    public = []
    with vector(1,workers=1,seed=83) as env:
        env.set_env_decks(0,fixed('xbow'),fixed('hog-cycle'))
        env.set_env_next_seed(0,83)
        env.reset()
        delay = Reaction()
        for i in range(100):
            a = env.pack_v4(board=registry.is_board(profile))
            assert not a.fault.any()
            public.append(delay.push(a.packed,None).packed.copy())
            cmd = np.zeros((2,2),np.int32)
            if i%7==0:
                for j,u in enumerate(public[-1]):
                    legal,cells = extract_legal_masks(u)
                    ids = np.flatnonzero(legal[:4])
                    if len(ids):
                        k = ids[0]
                        cmd[j] = k+1,np.flatnonzero(cells[k])[0]
            moved = env.step_v4(*(x.reshape(1) for x in cmd.flatten()))
            assert moved.accepted.all() and not moved.fault.any()
    return torch.from_numpy(np.stack(public).view(np.int32))


def _frozen(profile,seed):
    model = registry.build(profile,observation=registry.A1,seed=seed).eval().requires_grad_(False)
    if not registry.is_board(model):
        model._rollout_weights = registry.expand_frozen_weights(model)
    return model


@pytest.mark.parametrize('profile',registry.PROFILES)
@torch.inference_mode()
def test_permanent_flat_storage_and_masked_step(profile,opening):
    x,y = (_frozen(profile,i) for i in (18,19))
    weights = [ev._RecurrentExecutor.flatten(m) for m in (x,y)]
    executor = ev._RecurrentExecutor(x,weights[0],temperatures('standard'))
    assert executor.weights.data_ptr()!=weights[0].data_ptr()
    packets = opening.flatten(0,1)
    inputs = packets[(packets[:,176]&63)!=0][:2]
    assert len(inputs)==2
    executor.u = inputs
    executor.prev = registry.initial_state(x,2)
    executor.can_act = torch.tensor([False,True])
    executor.keys = torch.tensor([[81,1,0],[81,0,0]])
    ref,ref_state = registry.step(y,inputs,executor.prev)
    first = executor.forward()
    for owner in (1,0,1):
        executor.select(owner,weights[owner])
        wire,state = executor.forward()
        assert not wire[0].any() and state['echo'][0,-1]==1 and not state['echo'][0,:6].any()
        if owner:
            params = registry.parameter_map(x)
            for k,w in registry.parameter_map(y).items():
                assert torch.equal(w,params[k])
                if not registry.is_board(profile):
                    assert torch.equal(x._rollout_weights[k],y._rollout_weights[k])
                    assert x._rollout_weights[k].stride()==y._rollout_weights[k].stride()
            actual,_ = registry.step(x,inputs,executor.prev)
            assert torch.equal(ref.act,actual.act) and torch.equal(ref.tile,actual.tile)
            for name in ref_state.keys()-{'echo','orientation'}:
                assert torch.equal(state[name],ref_state[name])
        else:
            assert torch.equal(wire,first[0])
            assert all(torch.equal(v,first[1][k]) for k,v in state.items())


@pytest.fixture(scope='module')
def policies(tmp_path_factory):
    root = tmp_path_factory.mktemp('arena_policies')
    paths = []
    for i,name in enumerate(('rs_3m_gru','rs_10m_gru','rs_3m_gru','rs_3m_gru')):
        cfg = replace(load_profile(SMOKE),profile=name,wait_bias_init=1. if i else 0.)
        if i==1:
            cfg = replace(cfg, self_cycle_weight=0.,opp_deck_weight=0.,opp_cycle_weight=0.,opp_elixir_weight=0.,actor_value_weight=0.)
        model = registry.build(name,seed=23+i,wait_bias_init=cfg.wait_bias_init,enabled_aux=cfg.enabled_aux)
        cfg = effective_config(cfg)
        folder = root/('arm'+str(i))
        prov = folder/'provenance'
        prov.mkdir(parents=True)
        (prov/'effective_config.json').write_bytes(cp.canonical(cfg))
        (prov/'environment.json').write_bytes(cp.canonical(dict(gpu=['Device 0'])))
        (prov/'source_manifest.json').write_bytes(cp.canonical(dict(source_sha256='a'*64)))
        with (folder/'metrics.jsonl').open('w') as f:
            for j in range(1,4):
                row = dict(update=j,profile=name,frames=j*64,wall_s=j,peak_reserved_gib=[12,9,30][j-1],
                           targets=dict(valid_seats=64,engine_faults=int(j==2)),
                           learn=dict(rollback=dict(ppo=1,critic=0,ppg=0,nonfinite=1),
                                      ppo={'actor_value_explained_variance':.3},critic={'critic_value_explained_variance':.7}),
                           league=dict(normal_score=.6,arch_gap=.1))
                f.write(json.dumps(row)+'\n')
        paths.append(publish(folder/'policies',model,2))
    return paths


@pytest.mark.parametrize('seed',[97301,98301])
def test_holdout_guards(tmp_path,seed,capsys):
    for start in (seed-1,seed):
        with pytest.raises(ValueError,match='holdout'):
            eval_suite.run_suite([],tmp_path,seed=start,pairs=2)
        with pytest.raises(ValueError,match='holdout'):
            arena.run_arena(['no run'],tmp_path,seed=start,pairs=2)
    with pytest.raises(ValueError,match='holdout'):
        arena.run_arena(['no run'],tmp_path,seed=seed-35,pairs=1,deck_matrix_pairs=1)
    with pytest.raises(ValueError,match='holdout'):
        eval_suite.run_suite([],tmp_path,pool='classic6',seed=seed-35,pairs=1)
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
    cfg = load_profile(SMOKE)
    model = registry.build(cfg.profile,enabled_aux=cfg.enabled_aux)
    params = {k:v.detach().numpy() for k,v in model.p.items()}
    learner = dict(actor=dict(p=params),update=0,schedule=dict(ppg_every=0))
    ck = tmp_path/'native'
    cp.save(ck/'checkpoints',dict(learner=learner),update=0,
            config=asdict(cfg),hashes=dict(policy_layout=registry.layout_digest(model)),summary={})
    _,_,exported = arena._resolve(ck,0,tmp_path)
    assert exported.is_relative_to(tmp_path/'exported')
    assert cp.digest(exported)==cp.digest(publish(tmp_path/'ref',model,0))
    assert set(np.load(exported).files) == registry.public_parameter_keys(model)


def test_arena_cli_reports_and_cache(tmp_path,monkeypatch,policies):
    calls = []
    monkeypatch.setattr(autoelo,'play_pooled',_simulate(calls))
    args = ['--runs','a='+str(policies[0].parents[1]),'b='+str(policies[1]),
            '--benchmark','ref='+str(policies[3].parents[1]),'--update','2','--out-dir',str(tmp_path),
            '--pairs','2','--bootstrap','20']
    arena.main(args)
    file = tmp_path/'report.json'
    body = file.read_bytes()
    r = json.loads(body)
    b = r['runs']['b']
    assert b['frames']==128 and b['sec_per_upd']==1.5 and b['learner_sps']==128/3
    assert b['wall_hours']==3/3600 and b['peak_vram_gib']==12 and b['rollbacks_total']==2
    assert b['gpu']=='Device 0' and b['ev_a']==.3 and b['ev_c']==.7 and b['faults']==1
    assert b['purity']==dict(Prior='Yes',PrivStateAux='No',PrivCritic='Yes',ValueAux='No',PPG='No')
    assert r['runs']['a']['purity']['PrivStateAux']=='Yes' and r['runs']['a']['purity']['Prior']=='No'
    assert r['runs']['ref']['purity']['PrivStateAux']=='Yes'
    assert arena._purity({})['Prior'] is None
    assert calls==[('classic6',120),('core80',12)]
    assert len(r['pools']['classic6']['deck_matrix']['b']['cells'])==6
    board = r['pools']['core80']['leaderboard']
    assert board['b']['vs_benchmark']['win_rate']==1
    assert board['ref']['losses']==8 and board['b']['r_stale']==1/8
    assert len(board['a']['elo_ci95'])==2
    md = (tmp_path/'REPORT.md').read_text()
    for text in ('PrivStateAux','Classic6','Core80','ValueAux','aaaaaaaaaaaa'):
        assert text in md
    arena.main(args)
    assert (tmp_path/'REPORT.md').read_text()==md
    assert file.read_bytes()==body and len(calls)==2
    arena.main(args+['--force'])
    assert len(calls)==4
    alt = arena.run_arena(policies[:2],tmp_path,benchmark=policies[2],mode='benchmark',
                          seed=6331,pairs=1,bootstrap=8,pools=['core80'])
    assert len(alt['pools']['core80']['matches'])==2 and calls[-1]==('core80',4)


def _check_state(actual, expected):
    assert actual.keys()==expected.keys()
    for name,x in expected.items():
        assert torch.equal(x,actual[name]),name


@pytest.mark.parametrize('profile',registry.PROFILES)
@pytest.mark.parametrize('precision',[BF16,COMPENSATED])
@torch.inference_mode()
def test_cuda_graph_switch_reset_padding(tmp_path,opening,profile,precision):
    # Switch between two visibly different weight sets in one permanent graph.
    paths = []
    for i,bias in enumerate((-12.,12.)):
        actor = registry.build(profile,seed=i+97)
        if profile not in registry.VARIANTS:
            key = ('readout.wait_bias' if profile == 'board_tf_v2' else
                   'readout.wait.bias' if registry.is_board(actor) else '4_heads/wait_bias')
            registry.parameter_map(actor)[key].fill_(bias)
        paths.append(publish(tmp_path,actor,i))
    entries = list(eval_suite._entries(paths).values())
    options = dict(autoelo.DEFAULTS,precision=precision,pool_envs=32)
    graph = ev.InferencePool(entries,dict(options,recurrent_cuda_graphs=True))
    ref = ev.InferencePool(entries,dict(options,recurrent_cuda_graphs=False))
    isolated = [ev.InferencePool([e],dict(options,recurrent_cuda_graphs=True)) for e in entries]
    bank,other = ev.SeatMemory(32),ev.SeatMemory(32)
    rows = np.arange(64)
    keys = np.stack((rows%32+718,rows//32,rows*0),1).astype(np.uint64)
    public = opening.flatten(0,1)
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
        pkt = SimpleNamespace(packed=frame.numpy().view(np.uint32))
        before = bank.states.get(profile)
        if before is not None:
            before = {k:x.clone() for k,x in before.items()}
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
            assert not a.any() and bank.states[profile]['echo'][:,-1].all()
            if t and profile in registry.VARIANTS:
                state = bank.states[profile]
                fields = state.keys() - {'echo', 'orientation'}
                if fields:
                    assert torch.stack([state[k].reshape(64, -1).ne(0).any(1) for k in fields]).any(0).all()
            elif t:
                ready = 'ready' if registry.is_board(profile) or profile in registry.ACTION_FORECAST else 'g_init'
                assert bank.states[profile][ready].all()
        if t==2:
            assert not a[::3].any()
        if t==4:
            for name,x in before.items():
                assert torch.equal(x[3:],bank.states[profile][name][3:])
        keys[:,2] += 1
    # Reopen every physical row. Compare A -> B -> A with fresh memory and
    # separate policy buffers, including exact hidden states.
    pkt = SimpleNamespace(packed=fixed.numpy().view(np.uint32))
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


def test_cuda_arena_real_cached_report(tmp_path,policies):
    args = dict(runs=[policies[2]],benchmark=policies[3],out_dir=tmp_path,pairs=1,deck_matrix_pairs=1,
                bootstrap=20,pool_envs=64,workers=2)
    first = arena.run_arena(**args)
    assert first['pools']['classic6']['performance']['simulated_games']==74
    assert first['pools']['core80']['performance']['simulated_games']==2
    before = (tmp_path/'report.json').read_bytes()
    arena.run_arena(**args)
    assert before==(tmp_path/'report.json').read_bytes()

