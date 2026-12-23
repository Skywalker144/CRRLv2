"""Base recipes, paired long BPTT, Strict-S0 browser and absolute anchor checks."""
from dataclasses import replace
import json
import select
import shutil
import signal
import subprocess
from time import monotonic, sleep
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch

from crrlv2 import heuristic_bot, probes
from crrlv2.env.decks import fixed
from crrlv2.env.engine import Battle, Engine, vector
from crrlv2.env.reaction import Reaction, legal_intents
from crrlv2.env.schema import ACTOR, ROOT
from crrlv2.models import registry
from crrlv2.models.recurrent_actor import _enemy_context
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config
from crrlv2.training import checkpoint, ppg, ppo, sequences
from crrlv2.training.learner import _macro
from web.cr.play_server import View

BASE1 = ROOT/'configs/exp_base1_kata_250ms_10m'
BASE2 = ROOT/'configs/exp_base2_human_gru_10m'
GRU = 'rs_10m_gru'
STRICT = dict(oracle_mode=0, strict_human_obs=True)


@pytest.fixture(scope='module', autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_base_recipes_and_identity():
    a,b = map(load_profile,(BASE1,BASE2))
    assert a.reaction_delay_ticks == b.reaction_delay_ticks == 5
    assert a.use_oracle and a.use_phys_ghost and a.use_observer_ledger and not a.strict_human_obs
    assert b.profile == GRU and b.observation == registry.A1 and b.opp_hand_weight and b.opp_elixir_weight
    assert a.eval_heuristic and b.eval_heuristic and not a.eval_opponent and not b.eval_opponent
    for cfg in (a,b):
        assert cfg.eval_pairs == 24 and cfg.eval_every == 100
        assert cfg.mode == 'none' and cfg.aux_mode == 'legacy' and cfg.opt_entropy_beta == 0
        assert cfg.schedule_frames == 120000000 and cfg.mana_prior_kl_weight
    with pytest.raises(ValueError):
        replace(a,eval_heuristic=False)
    for kw in (dict(seq_len=48),dict(seq_len=64,actor_micro=96),dict(seq_len=32,envs_per_chip=12)):
        with pytest.raises(ValueError):
            replace(b,**kw)
    assert effective_config(replace(b,opp_hand_weight=0.))['opp_hand_weight'] == 0.


def test_enemy_deploy_pool_and_neutral_gru():
    actor = registry.build(GRU)
    assert actor.deploy_count == 11140781
    s = registry.initial_state(actor,2)
    assert s.h_inv.shape == (2,384) and not s.h_l.numel() and not s.h_r.numel()
    assert not actor.p['gru/planner'].count_nonzero()
    dyn = torch.zeros(2,88,64)
    dyn[0,46,16] = 1
    dyn[0,48,0] = 1
    valid = torch.zeros(2,48,dtype=torch.bool)
    valid[0,:9] = True
    ent = torch.arange(96.).reshape(2,48,1).requires_grad_()
    pooled = _enemy_context(torch.ones(2,24,1), ent, dyn, valid)
    torch.testing.assert_close(pooled[:,1:],torch.tensor([[13/np.sqrt(2),6],[0,0]],dtype=torch.float))
    pooled.sum().backward()
    assert ent.grad.nonzero().tolist() == [[0,6,0],[0,7,0]]


@pytest.mark.parametrize('length',[16,32,64])
def test_shards_cover_full_update_and_macro_denominators(length):
    cfg = replace(load_profile(BASE2),seq_len=length).rollout()
    tape = sequences.SequenceRollout(cfg,'cpu')
    shape = (4,128,192)
    ids = torch.arange(98304).view(shape)
    tape.reset_before.copy_(ids%29 == 0)
    tape.prev_actions.zero_()
    tape.prev_actions[...,0] = ids
    # The small echo-only state checks index alignment without allocating 8 full maps.
    for t in range(128):
        if (t//2)%length == 0:
            s = registry.initial_state('apex_10m_echo',768)
            s.echo[:,0] = ids[:,t].flatten()
            tape.starts[t] = s
    rng = np.random.default_rng(648)
    groups = sequences.groups(128,16,length,rng,tape)
    assert len(groups)==8
    if length==16:
        assert np.array_equal(groups,sequences.groups(128,16,16,np.random.default_rng(648)))
    valid = (ids%19)!=0
    packed = torch.zeros(*shape,177,dtype=torch.int32)
    packed[...,1] = 65537
    packed[...,104] = 3
    packed[...,176] = ids%2
    data = dict(valid=valid,packed=packed,actions=torch.ones(*shape,2,dtype=torch.int32),
                wdl_valid=ids%5==0,delta_valid=ids%13==0,spatial_valid=torch.stack((valid,ids%7==0),-1),
                sequences=tape,ids=ids)
    seen = []
    for q in groups:
        if length>16:
            seats = q.seats.view(4,-1)%192
            assert len(q.seats)*length == 12288
            for chip in seats.tolist():
                rows = set(chip)
                assert {j^1 for j in rows} == rows
                assert {j+128 for j in rows if j<64} == {j for j in rows if j>=128}
        count = torch.zeros(10)
        for b in sequences.microbatches(data,q,128):
            chunk = b['ids'].reshape(-1,length)
            assert b['ids'].numel()==128 and torch.all(chunk.diff(dim=1)==384)
            assert torch.equal(b['state'].echo[:,0],chunk[:,0])
            assert torch.equal(b['prev_actions'][...,0],chunk)
            assert torch.equal(b['reset_before'],chunk%29==0)
            count += ppo.actor_counts(b,True)
            seen.append(b['ids'])
        assert torch.equal(count,_macro(data,q,'ppg'))
        assert torch.equal(count[:7],_macro(data,q,'ppo'))
    assert torch.equal(torch.cat(seen).sort().values,ids.flatten())


def test_belief_terms_switch():
    with vector(1, workers=1) as env:
        env.set_env_decks(0,fixed('xbow'),fixed('hog-cycle'))
        env.reset()
        u = torch.from_numpy(env.pack_v4(**STRICT).packed.copy()).view(torch.int32)
    y,_ = registry.step(registry.build(GRU),u,None,auxiliary=True)
    valid = torch.ones(2,dtype=torch.bool)
    labels = torch.zeros(2,dtype=torch.long)
    data = dict(valid=valid,packed=u,actions=torch.zeros(2,2),wdl_valid=valid,wdl=labels,
                delta_valid=valid,delta_hp=labels,opp_hand=torch.zeros(2,256),opp_elx=labels,
                g=labels.float(),spatial_valid=valid[:,None].expand(2,2),spatial=torch.zeros(2,144,8))
    args = (y,data,ppo.actor_counts(data,True),ppo.logps(y,*ppo.legal_masks(u)))
    old,terms = ppg.ppg_loss(*args)
    for key, term, weight in [('opp_hand_weight','hand',.08), ('opp_elixir_weight','elixir',.04),
                              ('ppg_value_weight','long',1.)]:
        partial, values = ppg.ppg_loss(*args,**{key:0.})
        assert values[term] == 0.
        torch.testing.assert_close(old-partial,weight*terms[term])
    new,off = ppg.ppg_loss(*args,opp_hand_weight=0.,opp_elixir_weight=0.)
    assert off['hand']==off['elixir']==0
    torch.testing.assert_close(old-new,.08*terms['hand']+.04*terms['elixir'])
    grad, = torch.autograd.grad(new,y.aux_belief)
    assert not grad[:,:272].any() and grad[:,272:].any()


def test_belief_split_and_cluster_bootstrap():
    n = 96
    game = np.repeat(np.arange(n),2)
    x = np.random.default_rng(2).normal(size=(2*n,4))
    deck = (np.arange(124)-game[:,None])%124<8
    hand = (np.arange(124)-game[:,None])%124<4
    records = dict(game=game,deck=deck,hand=hand,bucket=game%16,elixir=game%11,
                   seen=hand,time=game*5,hidden=x,planner=x,due=np.zeros((len(game),3,124),bool))
    r = probes._belief_report({k:[v] for k,v in records.items()},list(range(n)))
    assert len(r['train_seeds'])==64 and len(r['validation_seeds'])==32
    assert set(r['hidden']['ci95'])=={'hand_ap','recall_at_8','elixir_mae'}
    assert r['hidden']['ci95']==r['planner']['ci95']
    # Opposite paired seats must never be resampled independently.
    assert probes._opening_ci(game,paired=np.arange(2*n)%2)['paired']==[.5,.5]


@pytest.mark.parametrize('delay',[20,25])
def test_web_strict_packet_parity_and_bot(delay):
    decks = fixed('xbow'),fixed('hog-cycle')
    with Engine(web=True) as engine, vector(1,workers=1,command_delay_ticks=delay) as env:
        view,battle = View(engine),Battle(engine)
        try:
            battle.init_paired_deck(pair_seed=5,blue_deck=decks[0],red_deck=decks[1])
            if delay==25:
                assert view.fn(battle.ptr,0,25,view.buf,len(view.buf))==0
            env.set_env_decks(0,*decks)
            env.set_env_next_seed(0,5,swap_player_words=False)
            env.reset()
            batch = env.pack_v4(**STRICT)
            reaction = Reaction()
            played = 0
            for _ in range(100):
                for seat in (0,1):
                    np.testing.assert_array_equal(view.strict(battle,seat),batch.packed[seat])
                w = reaction.push(batch.packed,None).packed
                a = heuristic_bot.act(w)
                changed = w.copy()
                changed[:,88:104] = changed[:,384+32*88:] = 0xffffffff
                assert np.array_equal(a,heuristic_bot.act(changed))
                assert (legal_intents(w,*a.T) | (a[:,0]==0)).all()
                played += (a[:,0]!=0).sum()
                for s,(slot,tile) in enumerate(a):
                    battle.submit_action(s,int(slot),int(tile))
                battle.step(5)
                env.step_v4(*(a[s:s+1,c] for s in range(2) for c in range(2)),out=batch,**STRICT)
            assert played>0
        finally:
            battle.close()


@pytest.mark.cuda
@pytest.mark.parametrize('base',[BASE2,BASE1])
def test_cuda_base_resume_twins(tmp_path,base):
    cfg = tmp_path/'run.cfg'
    frozen = 16 if base == BASE2 else 0
    cfg.write_text(f'@include "{base}/run.cfg"\n[run]\ncheckpoint_every=1\n[logging]\nauto_plot=false\n'
                   f'[rollout]\nenvs_per_chip=8\nticks=64\nworkers=3\nvalue_micro=16\nfrozen_graph_rows={frozen}\n'
                   '[learner]\nppg_every=2\n[evaluation]\neval_every=0\n')
    left,right = tmp_path/'left',tmp_path/'right'
    def run(folder,*extra):
        return subprocess.check_output(['bash','scripts/run.sh','run','--config',cfg,'--run-dir',folder,
                                        '--updates','1','--publish-history',*extra],cwd=ROOT,text=True)
    run(left)
    shutil.copytree(left,right)
    for folder in (left,right):
        assert 'new-games' in run(folder,'--resume')
        row = json.loads((folder/'metrics.jsonl').read_text().splitlines()[-1])
        assert not row['collector']['faults'] and not row['collector']['nonfinite']
        learn = row['learn']
        assert learn['actor_steps'] and learn['ppg_steps'] and not any(learn['rollback'].values())
        assert max(learn['mb0_k3'])<1e-6
    heads = [checkpoint.load(d/'checkpoints',verify_only=True)[1] for d in (left,right)]
    assert heads[0]==heads[1] and heads[0]['update']==2
    hashes = [checkpoint.digest(d/'policies/actor_u000002.npz') for d in (left,right)]
    assert hashes[0]==hashes[1]
    print(base.name,'twins',heads[0]['key'],hashes[0])


@pytest.mark.cuda
def test_cuda_gru_bptt64_training():
    from crrlv2.training import Collector, Learner, TerminalReplay
    from crrlv2.models import DualLaneCritic
    from crrlv2.training.returns import prepare_targets
    cfg = replace(load_profile(BASE2),envs_per_chip=16,seq_len=64,ppg_every=1,
                  value_micro=32,frozen_graph_rows=32,opp_hand_weight=0.,opp_elixir_weight=0.)
    actor,critic = registry.build(GRU).cuda(),DualLaneCritic().cuda()
    learner = Learner(actor,critic,**cfg.learner())
    with Collector(actor,critic,cfg.rollout()) as col:
        batch = col.collect()
    assert set(batch.sequences.starts)=={0,1}
    data,targets,metrics = prepare_targets(batch,TerminalReplay(),seed=42,need_aux=True,**cfg.targets())
    assert not {'opp_hand','opp_elx','belief_valid'}.intersection(data)
    assert not metrics['engine_faults']
    stats = learner.update(data,targets)
    assert stats['ppg_steps'] and max(stats['mb0_k3'])<1e-6 and not any(stats['rollback'].values())
    assert learner.graphs.phase=='ppg'


@pytest.mark.cuda
def test_cuda_port_zero_web_play_and_export(tmp_path):
    from crrlv2.publication import publish
    rs = publish(tmp_path,registry.build(GRU),0)
    child = subprocess.Popen(['bash','scripts/run.sh','web','--port','0','--policy',f'Official={ACTOR}',
                              '--policy',f'Human={rs}'],cwd=ROOT,stdout=subprocess.PIPE,text=True)
    try:
        assert select.select([child.stdout],[],[],45)[0]
        url = child.stdout.readline().split()[0]
        assert url.startswith('http://127.0.0.1:')
        def api(name,data=None):
            req = Request(url+'/api/'+name,data=None if data is None else json.dumps(data).encode(),
                          headers={'Content-Type':'application/json'})
            with urlopen(req,timeout=20) as response:
                return json.load(response)
        assert api('opponents')['opponents']==['Official','Human']
        for seat,name in enumerate(('Official','Human')):
            opts = dict(opponent=name,seed=6,human_deck='xbow',opponent_deck='hog-cycle',
                        paused=False,human_seat=seat,speed=1.5)
            state = api('new_game',opts)
            assert state['strict_human_obs']==bool(seat) and state['reaction_delay_ticks']==5*seat
            limit = monotonic()+20
            while state['tick']<100:
                assert not state['error'] and monotonic()<limit
                sleep(.1)
                state = api('state?perspective=1')
            api('control',dict(paused=True))
            assert state['ai']['inference_ms']>0
            replay = api('export_replay',{})
            with urlopen(url+replay['url'],timeout=10) as response:
                assert b'<html' in response.read()
            new = api('new_game',dict(opts,paused=True))
            assert new['game_id']!=state['game_id'] and new['tick']==0
            print(name,state['tick'],state['ai']['stale_rejected'],new['tick'])
    finally:
        if child.poll() is None:
            child.send_signal(signal.SIGINT)
            child.wait(timeout=10)
        assert child.returncode==0


@pytest.mark.cuda
def test_cuda_delayed_apex_graph_parity_and_rollback(monkeypatch):
    from copy import deepcopy
    from crrlv2.training import Collector, Learner, TerminalReplay
    from crrlv2.models import DualLaneCritic
    from crrlv2.training.returns import prepare_targets
    cfg = replace(load_profile(BASE1),envs_per_chip=4,ticks=48,ppg_every=1,
                  actor_micro=96,critic_micro=64,value_micro=8,compile=False,cuda_graphs=False)
    actor = registry.build(cfg.profile,observation=cfg.observation).cuda()
    critic = DualLaneCritic().cuda()
    with Collector(actor,critic,cfg.rollout()) as col:
        batch = col.collect()
    data,targets,_ = prepare_targets(batch,TerminalReplay(),seed=23,fast_data=True,need_aux=True)
    assert 'sequences' not in data and not data['oracle'][:,:2].any() and data['oracle'][:,2:].any()
    learners = []
    for use_graph in (False,True):
        learner = Learner(deepcopy(actor),deepcopy(critic),**replace(cfg,cuda_graphs=use_graph).learner())
        stats = learner.update(data.copy(),targets.copy())
        assert stats['ppg_steps'] and not any(stats['rollback'].values())
        learners.append(learner)
    slow,fast = learners
    for name in fast.optimizers:
        ref,opt = slow.optimizers[name],fast.optimizers[name]
        assert opt.t == ref.t and torch.equal(opt.m,ref.m) and torch.equal(opt.v,ref.v)
        assert torch.equal(opt.vector(),ref.vector())
    opt = fast.actor_ppo_opt
    before = opt.vector().clone(),opt.m.clone(),opt.v.clone(),opt.t
    step = opt.step
    @torch.no_grad()
    def reject(lr):
        result = step(lr)
        actor = opt.model
        actor.p['4_heads/wait_bias'].add_(40.)
        return result
    monkeypatch.setattr(opt,'step',reject)
    fast._ppo(data,[np.arange(24,40)],fast.schedule(),{})
    assert fast.rollbacks['ppo']==1 and opt.t==before[-1]
    for a,b in zip((opt.vector(),opt.m,opt.v),before):
        assert torch.equal(a,b)


@pytest.mark.cuda
@pytest.mark.parametrize('base',[BASE1,BASE2])
def test_cuda_training_anchors(tmp_path,base):
    from crrlv2.training import trainer
    from crrlv2.publication import publish
    from crrlv2.plotting import _evaluation_data
    cfg = replace(load_profile(base),eval_pairs=1)
    actor = registry.build(cfg.profile,observation=cfg.observation).cuda()
    sha = None
    if base == BASE2:  # Exercise dual anchors without an old experiment on disk.
        other = publish(tmp_path,registry.build('apex_10m',observation=registry.A1),0)
        sha = checkpoint.digest(other)
        cfg = replace(cfg,eval_opponent=str(other))
    trainer._evaluate(tmp_path,cfg,actor,100,sha)
    trainer._evaluate(tmp_path,cfg,actor,100,sha)
    row = json.loads((tmp_path/'eval_metrics.jsonl').read_text())
    data,_ = _evaluation_data(tmp_path,100)
    bot = row.get('heuristic',row)
    assert bot['anchor']=='heuristic' and bot['policies'][1]['strict_human_obs']
    assert bot['results'][0]['state_hash']==bot['results'][1]['state_hash']
    assert bot['wins']+bot['draws']+bot['losses']==2
    assert 'rate' in data and ('bot_rate' in data)==bool(sha)
    if sha:
        assert row['opponent_sha256']==sha and row['results'][0]['state_hash']==bot['results'][0]['state_hash']


def test_browser_stale_keeps_original_echo_and_resets(tmp_path,monkeypatch):
    from crrlv2.publication import policy, publish
    from web.cr import play_server
    from crrlv2.models.apex_deploy import extract_legal_masks
    actor = policy(publish(tmp_path,registry.build(GRU),0),'cpu')
    with Engine(web=True) as engine:
        match = play_server.Match(engine,actor)
        try:
            match.battle.step(100)
            match.step()
            assert match.memory.echo[0,0]==0 and match.memory.echo[0,-1]==1
            intents = []
            def first_legal(packet,act,tiles,temps,rng):
                hand,mask = extract_legal_masks(packet)
                slot = int(np.flatnonzero(hand[:4])[0])
                return slot+1,int(np.flatnonzero(mask[slot])[0]),rng
            def stale(seat,slot,tile):
                if seat==match.ai:
                    intents.append((slot,tile))
                    return False,1
                return True,0
            monkeypatch.setattr(play_server,'sample_logits',first_legal)
            monkeypatch.setattr(match.battle,'submit_action',stale)
            match.step()
            assert match.stale==1 and len(intents)==1
            assert match.accepted[match.ai]==0 and tuple(match.memory.echo[0,:2].tolist())==intents[0]
            match.new_game(dict(seed=42,paused=True))
            assert match.stale==0 and match.delay.previous is None
            assert not any(x.any() for x in vars(match.memory).values())
        finally:
            match.battle.close()


def test_delayed_bot_independent_rows():
    with vector(4,workers=1) as env:
        for i in range(4):
            env.set_env_decks(i,fixed('xbow'),fixed('hog-cycle'))
        env.reset()
        wait = np.zeros(4,np.int32)
        for _ in range(60):
            batch = env.step_v4(wait,wait,wait,wait,**STRICT)
        packets = batch.packed
        moves = heuristic_bot.act(packets)
        assert (moves[:,0]>0).any()
        selected = np.array([6,1,7,2,3])
        lane = heuristic_bot.DelayedLane(8)
        first = lane.step(packets[selected],selected)
        assert np.array_equal(first,moves[selected])
        assert not lane.step(packets[selected],selected).any()
        assert np.array_equal(lane.step(packets,np.arange(8)),moves)


@pytest.mark.cuda
def test_cuda_compact_vs_split_arena(tmp_path,monkeypatch):
    from crrlv2 import autoelo, evaluation, eval_suite
    from crrlv2.publication import publish
    paths = [publish(tmp_path,registry.build(name,observation=registry.A1),i)
             for i,name in enumerate((GRU,'apex_10m'))]
    entries = list(eval_suite._entries(paths).values())
    settings = dict(autoelo.DEFAULTS,pool_envs=8,workers=2)
    jobs = [dict(index=i,actors=(i%2,1-i%2),seed=7341+i//2,
                 decks=(fixed('hog-cycle'),fixed('xbow'))) for i in range(8)]
    original = evaluation._bank
    trace = {}
    def observe(env,group,*args):
        bank = original(env,group,*args)
        state = next(bank)
        for t in range(40):
            wire = yield state
            for j,job in enumerate(group):
                trace[t,job['index']] = wire[j::len(group)].copy()
            state = bank.send(wire)
    monkeypatch.setattr(evaluation,'_bank',observe)
    compact = evaluation.play_pooled(entries,jobs,settings,None)
    old = trace.copy()
    trace.clear()
    monkeypatch.setattr(evaluation,'_clusters',lambda group:(group[:4],group[4:]))
    split = evaluation.play_pooled(entries,jobs,settings,None)
    assert compact['gpu_forwards']<split['gpu_forwards']
    assert old.keys()==trace.keys() and all(np.array_equal(old[k],trace[k]) for k in old)
