"""Base recipes, paired long BPTT, Player View browser and absolute anchor checks."""
from dataclasses import replace
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from crrlv2 import heuristic_bot
from crrlv2.env.decks import fixed
from crrlv2.env.engine import Battle, Engine, vector
from crrlv2.env.reaction import Reaction, legal_intents
from crrlv2.env.schema import ROOT
from crrlv2.models import registry
from crrlv2.models.recurrent_actor import _enemy_context
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config
from crrlv2.training import checkpoint, ppo, sequences
from crrlv2.training.learner import _macro
from web.cr.play_server import View

BASE = ROOT/'configs/baseline'
CLASSIC = ROOT/'configs/baseline_classic6'
SMOKE = ROOT/'configs/smoke'


@pytest.fixture
def folder():
    parent = ROOT/'data/tmp'
    parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=parent) as tmp:
        yield Path(tmp)


@pytest.fixture(scope='module', autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_base_recipes_and_identity():
    a,b = map(load_profile,(BASE,CLASSIC))
    for cfg in (a,b):
        assert cfg.observation == registry.A1 and cfg.profile == 'rs_3m_gru'
        assert cfg.eval_heuristic and not cfg.eval_opponent
        assert cfg.eval_pairs == 24 and cfg.eval_every == 50
        assert cfg.lr_schedule_frames == 120000000 and cfg.elixir_prior_kl_weight == 0.
    with pytest.raises(ValueError):
        replace(a,eval_heuristic=False)
    for kw in (dict(bptt_steps=48),dict(bptt_steps=64,actor_microbatch_size=96),dict(bptt_steps=32,envs_per_chip=12)):
        with pytest.raises(ValueError):
            replace(b,**kw)
    assert effective_config(replace(b,opp_deck_weight=0.))['opp_deck_weight'] == 0.


@pytest.mark.parametrize('name,width',[('rs_10m_gru',384),('rs_3m_gru',160)])
def test_enemy_deploy_pool_and_neutral_gru(name, width):
    actor = registry.build(name)
    s = registry.initial_state(actor,2)
    assert s['h_inv'].shape == (2,width)
    assert all(isinstance(v,torch.Tensor) and v.size(0)==2 for v in s.values())
    assert not actor.p['gru/planner'].count_nonzero()
    dyn = torch.zeros(2,64,64)
    dyn[0,22,16] = 1
    dyn[0,24,0] = 1
    valid = torch.zeros(2,48,dtype=torch.bool)
    valid[0,:9] = True
    ent = torch.arange(96.).reshape(2,48,1).requires_grad_()
    pooled = _enemy_context(torch.ones(2,16,1), ent, dyn, valid)
    torch.testing.assert_close(pooled[:,1:],torch.tensor([[13/np.sqrt(2),6],[0,0]],dtype=torch.float))
    pooled.sum().backward()
    assert ent.grad.nonzero().tolist() == [[0,6,0],[0,7,0]]


@pytest.mark.parametrize('length',[16,32,64])
def test_shards_cover_full_update_and_macro_denominators(length):
    cfg = replace(load_profile(CLASSIC),bptt_steps=length).rollout()
    tape = sequences.SequenceRollout(cfg,'cpu')
    shape = (4,128,192)
    ids = torch.arange(98304).view(shape)
    tape.reset_before.copy_(ids%29 == 0)
    tape.prev_actions.zero_()
    tape.prev_actions[...,0] = ids
    # The small echo-only state checks index alignment without allocating 8 full maps.
    for t in range(128):
        if (t//2)%length == 0:
            tape.starts[t] = {'echo': ids[:,t].reshape(-1,1)}
    rng = np.random.default_rng(648)
    groups = sequences.groups(128,16,length,rng,tape)
    assert len(groups)==8
    if length==16:
        assert np.array_equal(groups,sequences.groups(128,16,16,np.random.default_rng(648)))
    valid = (ids%19)!=0
    packed = torch.zeros(*shape,177,dtype=torch.int32)
    packed[...,1:3] = 65537
    packed[...,104] = packed[...,122] = 3
    packed[...,176] = (ids%2)*3
    data = dict(valid=valid,packed=packed,actions=torch.ones(*shape,2,dtype=torch.int32),
                belief_valid=ids%5!=0,opp_cycle=torch.stack((ids%5,ids%6-1),-1),self_cycle=ids%7-1,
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
        count = torch.zeros(ppo.SELF_CYCLE+1)
        for b in sequences.microbatches(data,q,128):
            chunk = b['ids'].reshape(-1,length)
            assert b['ids'].numel()==128 and torch.all(chunk.diff(dim=1)==384)
            assert torch.equal(b['state']['echo'][:,0],chunk[:,0])
            assert torch.equal(b['prev_actions'][...,0],chunk)
            assert torch.equal(b['reset_before'],chunk%29==0)
            count += ppo.actor_counts(b)
            seen.append(b['ids'])
        assert count[ppo.MULTI_CARD] == count[ppo.FREE] > 0
        assert 0 < count[ppo.SELF_CYCLE] < count[ppo.VALID]
        assert torch.equal(count,_macro(data,q,'ppg'))
        assert torch.equal(count,_macro(data,q,'ppo'))
    assert torch.equal(torch.cat(seen).sort().values,ids.flatten())


def test_web_strict_packet_parity_and_bot():
    from crrlv2.env.schema import OPENING_TICKS
    decks = fixed('xbow'),fixed('hog-cycle')
    with Engine(web=True) as engine, vector(1,workers=1) as env:
        view,battle = View(engine),Battle(engine)
        try:
            battle.init_paired_deck(pair_seed=5,blue_deck=decks[0],red_deck=decks[1])
            battle.step(OPENING_TICKS)
            env.set_env_decks(0,*decks)
            env.set_env_next_seed(0,5,swap_player_words=False)
            env.reset()
            batch = env.pack_v4()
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
                env.step_v4(*(a[s:s+1,c] for s in range(2) for c in range(2)),out=batch)
            assert played>0
        finally:
            battle.close()


@pytest.mark.cuda
@pytest.mark.parametrize('extra_heads',[False,True])
def test_cuda_base_resume_twins(folder,extra_heads):
    cfg = folder/'run.cfg'
    override = '[learner]\nppg_every=2\n[magnet]\nemagnet_weight=.01\n' if extra_heads else ''
    cfg.write_text(f'@include "{SMOKE}/run.cfg"\n{override}')
    left,right = folder/'left',folder/'right'
    def run(folder,*extra):
        return subprocess.check_output(['bash','scripts/run.sh','run','--config',cfg,'--run-dir',folder,
                                        '--updates','1','--publish-history',*extra],cwd=ROOT,text=True)
    run(left)
    shutil.copytree(left,right)
    for folder in (left,right):
        assert 'live-games' in run(folder,'--resume')
        row = json.loads((folder/'metrics.jsonl').read_text().splitlines()[-1])
        assert not row['collector']['faults'] and not row['collector']['nonfinite']
        learn = row['learn']
        assert learn['actor_steps'] and not any(learn['rollback'].values())
        assert row['collector']['rollout_steps_per_env']==24
        assert learn['advantage']['samples']==row['actions']['free']
        assert learn['ppo']['sample_counts']['free_decisions']==row['actions']['free']
        assert learn['critic']['sample_counts']['valid_positions']==row['targets']['valid_transitions']
        assert 0 <= learn['ppo']['clip_fraction'] <= 1
        assert 'wait_entropy' in learn['ppo'] and 'card_entropy' in learn['ppo']
        assert bool(learn['ppg_steps']) == learn['ppg_attempted'] == extra_heads
        assert ('ppg' in row['optimizer_steps']) == extra_heads
        assert max(learn['initial_policy_kl'])<1e-6
    heads = [checkpoint.load(d/'checkpoints',verify_only=True)[1] for d in (left,right)]
    assert heads[0]==heads[1] and heads[0]['update']==2
    for subdir in ('policies','analysis_heads'):
        hashes = [checkpoint.digest(d/subdir/'actor_u000002.npz') for d in (left,right)]
        assert hashes[0]==hashes[1]
        print(subdir,'twins',heads[0]['key'],hashes[0])


@pytest.mark.cuda
def test_cuda_gru_bptt64_training():
    from crrlv2.training import Collector, Learner, TerminalReplay
    from crrlv2.models import DualLaneCritic
    from crrlv2.training.returns import prepare_targets
    cfg = replace(load_profile(CLASSIC),envs_per_chip=16,bptt_steps=64,ppg_every=1,critic_minibatches=4,
                  critic_inference_batch_size=32,frozen_graph_rows=32,opp_deck_weight=0.,opp_elixir_weight=0.,
                  self_cycle_weight=0.,ppg_self_cycle_weight=0.,
                  opp_cycle_weight=0.,ppg_opp_deck_weight=0.,ppg_opp_cycle_weight=0.,ppg_opp_elixir_weight=0.)
    actor,critic = registry.build(cfg.profile,enabled_aux=cfg.enabled_aux).cuda(),DualLaneCritic().cuda()
    learner = Learner(actor,critic,**cfg.learner())
    with Collector(actor,critic,cfg.rollout()) as col:
        batch = col.collect()
    assert set(batch.sequences.starts)=={0,1}
    data,targets,metrics = prepare_targets(batch,TerminalReplay(),seed=42,**cfg.targets())
    assert not {'opp_cycle','opp_deck','opp_elixir','belief_valid'}.intersection(data)
    assert batch.obs_belief is None and cfg.enabled_aux == {'value'}
    assert not metrics['engine_faults']
    stats = learner.update(data,targets)
    assert stats['critic_steps'] == cfg.critic_minibatches * cfg.critic_epochs
    assert stats['ppg_steps'] and max(stats['initial_policy_kl'])<1e-6 and not any(stats['rollback'].values())
    assert learner.graphs.phase=='ppg'


@pytest.mark.cuda
def test_cuda_training_anchors(folder):
    from crrlv2.training import trainer
    from crrlv2.publication import publish
    from crrlv2.plotting import _evaluation_data
    other = publish(folder,registry.build('rs_3m_gru',seed=7),0)
    sha = checkpoint.digest(other)
    cfg = replace(load_profile(CLASSIC),eval_pairs=1,eval_opponent=str(other),elo_ladder='',probe_games=0)
    actor = registry.build(cfg.profile,observation=cfg.observation).cuda()
    trainer._evaluate(folder,cfg,actor,100,sha)
    trainer._evaluate(folder,cfg,actor,100,sha)
    row = json.loads((folder/'eval_metrics.jsonl').read_text())
    data,_ = _evaluation_data(folder,100)
    bot = row.get('heuristic',row)
    assert bot['anchor']=='heuristic' and bot['policies'][1]['strict_human_obs']
    assert bot['results'][0]['state_hash']==bot['results'][1]['state_hash']
    assert bot['wins']+bot['draws']+bot['losses']==2
    assert 'rate' in data and 'bot_rate' in data
    assert row['opponent_sha256']==sha and row['results'][0]['state_hash']==bot['results'][0]['state_hash']


def test_delayed_bot_independent_rows():
    with vector(4,workers=1) as env:
        for i in range(4):
            env.set_env_decks(i,fixed('xbow'),fixed('hog-cycle'))
        env.reset()
        wait = np.zeros(4,np.int32)
        for _ in range(60):
            batch = env.step_v4(wait,wait,wait,wait)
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
def test_cuda_compact_vs_split_arena(folder,monkeypatch):
    from crrlv2 import autoelo, evaluation, eval_suite
    from crrlv2.publication import publish
    paths = [publish(folder,registry.build(name,observation=registry.A1),i)
             for i,name in enumerate(('rs_3m_gru','rs_10m_gru'))]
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
