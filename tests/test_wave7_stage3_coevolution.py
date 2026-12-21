"""Stage 3. Device-independent tests run with -k 'not cuda'."""
from dataclasses import asdict, replace
import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from crrlv2 import evaluation, probes
from crrlv2.env.schema import ROOT
from crrlv2.models import anci, registry as reg
from crrlv2.models.apex_deploy import temperatures
from crrlv2.models.primitives import FP32, BF16
from crrlv2.models.recurrent_state import reset_rows, mirror_state, mirror_echo
from crrlv2.models.symmetry import mirror_public, mirror_tiles, even_hands
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config
from crrlv2.publication import policy, publish
from crrlv2.training import checkpoint as cp
from crrlv2.training.league import League, matchup_probabilities
from crrlv2.training.learner import AdamW
from crrlv2.training.rng import first_sides, drop_bits
from crrlv2.training.returns import _learners
import test_recurrent_spatial_gates as gates
import test_wave4_anci_rnad as w4
import test_wave5_eval_knobs_arena as w5
from test_wave5_eval_knobs_arena import opening
from test_world_model_and_probes import batch, trace
import test_wave6_associative_memory as w6
from test_wave4_anci_rnad import frame, deterministic
from test_recurrent_spatial_gates import packet

NAME = anci.V2


@pytest.fixture
def actor():
    result = w6.active(NAME)
    with torch.no_grad():
        result.p['history/out'].normal_(generator=torch.Generator().manual_seed(757))
    return result


def test_continuous_rank_swap_and_cutoff_gradient(actor):
    # Same actual review network on both sides of the switch. Opposite local
    # features make the hard selection discontinuity visible in both outputs.
    gen = torch.Generator().manual_seed(434)
    local = torch.randn(1,4,576,actor.cfg.c_tile,generator=gen)
    dec = torch.zeros(1,24,actor.cfg.d_plan)
    bank = torch.randn(1,2,2*anci.WIDTH,generator=gen)
    now = torch.zeros(1,2,2)
    valid = torch.ones(1,2,dtype=torch.bool)
    flag = torch.zeros(1,4,dtype=torch.bool)
    legal = torch.arange(576)[None,None,:] < torch.tensor([0,4,12,13])[None,:,None]
    def compute(eps,smooth):
        p = torch.zeros(1,4,576)
        p[:,:,:11] = .4
        p[:,3,11] = eps
        p.requires_grad_()
        tile,card = anci.review(p,local,legal,dec,flag,flag,bank,now,valid,
                               lambda x,k:x@actor.p[k],FP32,True,smooth=smooth)
        assert torch.isfinite(card).all() and not card[0,0].any()
        return p,tile,card
    for smooth in (False,True):
        _,left,a = compute(-1.e-4,smooth)
        _,right,b = compute(+1.e-4,smooth)
        tile_gap,card_gap = (left-right).abs().max(),(a-b).abs().max()
        if smooth:
            assert tile_gap < 3.e-4 and card_gap < 1.e-5
        else:
            assert tile_gap > .01 and card_gap > .001
    p,tile,card = compute(0.,True)
    ix,live,_,g = anci.candidates(p,legal,flag,smooth=True)
    assert torch.equal(live.sum(2),torch.tensor([[0,4,12,12]]))
    assert g[0,3,-1]==0 and g[0,2].min()==1 and g[0,1].sum()==4 and not g[~live].any()
    assert (tile-p).abs().max() <= 1.5
    assert not torch.autograd.grad(g.sum(),p)[0].any()
    p,_,_ = compute(.125,True)
    g = anci.candidates(p,legal,flag,smooth=True)[-1]
    grad = torch.autograd.grad(g.sum(),p)[0]
    assert grad[0,3,11:13].tolist()==[6.,-6.]


def test_neutral_history_then_learning(frame):
    v1,v2 = (reg.build(name,seed=572) for name in (anci.PROFILE,NAME))
    assert all(torch.equal(w,v2.p[k]) for k,w in v1.p.items())
    assert not v2.p['history/out'].any()
    s = reg.record_action(reg.initial_state(v2,4),frame,frame.new_tensor([[4,199]]*4))
    a,_ = v1.step(frame,None,s,mode=FP32)
    b,_ = v2.step(frame,None,s,mode=FP32)
    w6.equal_logits(a,b)
    b.act[:,0].sum().backward()
    p = v2.p['history/out']
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    with torch.no_grad():
        p.add_(p.grad,alpha=-.1)
    v2.zero_grad(set_to_none=True)
    changed,_ = v2.step(frame,None,s,mode=FP32)
    empty,_ = v2.step(frame,None,mode=FP32)
    assert torch.equal(b.act,empty.act) and not torch.equal(changed.act,b.act)
    changed.act[:,0].sum().backward()
    for key in ('current','intent','context'):
        g = v2.p['history/'+key].grad
        assert torch.isfinite(g).all() and g.abs().sum()>0


# Run the existing protocol checks with nonzero v2 card, tile and intent heads.
@pytest.mark.parametrize('gate',[
    gates.test_01_delay_isolation,gates.test_02_current_action_cannot_affect_current_outputs,
    gates.test_06_row_reset_gather_scatter,gates.test_10_hidden_isolation,
    gates.test_11_multistep_exact_z2,gates.test_12_symmetric_frame_preserves_history,
    gates.test_16_auxiliary_isolation], ids=lambda f:f.__name__)
def test_public_gates(actor,packet,gate):
    gate(actor,packet)


def test_echo_lifecycle_and_rewards(actor,monkeypatch,packet):
    gates.test_05_empty_wait_and_tick_zero(actor)
    monkeypatch.setattr(gates,'FULL',NAME)
    gates.test_04_real_stale_keeps_submitted_intent()
    gates.test_07_auto_reset_clears_entire_bank_state(packet)
    gates.test_17_main_reward_isolation()


def test_continuous_anci_ties_privacy_and_bptt(actor,frame,monkeypatch):
    # Unlike v1, a completely tied proposal must have *no* review residual.
    with torch.no_grad():
        for k in ('4_heads/tile_local','4_heads/home_half'):
            actor.p[k].zero_()
        s = t = None
        for u in (frame,gates.asymmetric(frame),frame,frame):
            v = mirror_public(u,u[:,:0])[0]
            stats = {}
            y,h = actor.step(u,None,s,residual_stats=stats,exact_z2=True)
            z,j = actor.step(v,None,t,exact_z2=True)
            base,_ = actor.step(u,None,s,anci_residual=False)
            assert torch.equal(y.act,z.act) and torch.equal(y.tile,mirror_tiles(z.tile,even_hands(u)))
            assert not stats['norms'].any()
            w6.equal_logits(y,base)
            actions = u.new_zeros(len(u),2)
            actions[:,0] = even_hands(u).int().argmax(1)+1
            actions[:,1] = 43
            s = reg.record_action(h,u,actions)
            t = reg.record_action(j,v,mirror_echo(s.echo)[:,:2])
            w6.equal_state(s,mirror_state(t))
    monkeypatch.setattr(w4,'active',lambda:w6.active(NAME))
    w4.test_sequence_nonzero_residual_causality_and_gradient(frame,monkeypatch)
    w4.test_delayed_frame_and_proposal_only(frame)


@pytest.mark.parametrize('mode',[FP32,BF16])
def test_sequence_step_and_carry(actor,packet,mode):
    w6.test_14_exact_sequence_and_chunk_replay(actor,packet,2,mode)


@torch.no_grad()
def test_public_policy_masked_wait_and_residual_scale(actor,frame,tmp_path):
    actor.eval().requires_grad_(False)
    path = publish(tmp_path,actor,42)
    loaded = policy(path,'cpu',BF16)
    x = frame
    out,s = actor.step(x,None)
    y,t = loaded.model.step(x,None)
    w6.equal_logits(out,y)
    w6.equal_state(s,t)
    m = reg.record_action(s,x,x.new_tensor([[4,199]]*4))
    actor._rollout_weights = reg.expand_frozen_weights(actor)
    executor = evaluation._RecurrentExecutor(actor,evaluation._RecurrentExecutor.flatten(actor),
                                             temperatures('standard'))
    executor.prev,executor.u = m,x
    executor.keys = torch.zeros(4,3,dtype=torch.long)
    executor.can_act = torch.tensor([False,True,False,True])
    intent,h = executor.forward()
    _,ref = actor.step(x,None,m)
    w6.equal_state(h,reg.record_action(ref,x,intent))
    assert not intent[::2].any() and h.echo[::2,-1].all()
    assert not torch.equal(h.h_inv[::2],m.h_inv[::2])
    blank = reset_rows(h,~executor.can_act)
    for k,v in vars(blank).items():
        assert not v[::2].any() and torch.equal(v[1::2],getattr(h,k)[1::2])
    scales = torch.tensor([0.,.25,.5,1.])
    z,_ = actor.step(x,None,m,anci_residual=scales)
    for i,scale in enumerate(scales.tolist()):
        ref,_ = actor.step(x,None,m,anci_residual=scale)
        assert torch.equal(z.act[i],ref.act[i]) and torch.equal(z.tile[i],ref.tile[i])


def test_adamw_late_scaling():
    def run(mult):
        m = torch.nn.Module()
        m.p = torch.nn.ParameterDict({k:torch.nn.Parameter(torch.zeros(2)) for k in
                                      ('anci/card','anci/tile','anci/geometry','history/out')})
        opt = AdamW(m,mult)
        for p in m.parameters():
            p.grad = torch.ones_like(p)
        opt.step(.001)
        return m.p,opt.m,opt.v
    a,m,v = run(1.)
    b,n,w = run(.25)
    assert torch.equal(m,n) and torch.equal(v,w)
    for k in a:
        assert torch.equal(b[k],a[k]*(.25 if k in anci.ZERO else 1.))


def test_u900_curriculum():
    league = League(642,40,deck_pool='classic6',adaptive_decks=True,matchup_curriculum='direct')
    # Rounded, ordered learner-seat score matrix. Effective n approaches 1/.005.
    wr = np.array([[0,.46,.65,.26,.41,.42],[1,0,.89,.43,.79,.93],
                   [.95,.74,0,.36,.31,.35],[1,.95,.98,0,.83,.86],
                   [.99,.78,1,.73,0,.93],[1,.56,.97,.74,.48,0]])
    league._arch_stat[:6,:6,0] = 200*(1-np.eye(6))
    league._arch_stat[:6,:6,1] = 200*wr
    league._counts['pfsp_pairs'] = 200
    p = matchup_probabilities(league._arch_stat,league.matchups,.4,.15)
    assert np.isclose(p.sum(),1) and min(p)>=.4/15 and p.max()<=.15
    actual = np.zeros_like(p)
    for _ in range(12000):
        a,b = league._sample_decks()
        actual[league.matchups.index(tuple(sorted((a.archetype_id,b.archetype_id))))] += 1/12000
    for pair in [(0,3),(2,4),(2,5)]:
        index = league.matchups.index(pair)
        assert .10 < p[index] < .13 and .09 < actual[index] < .15
        print(pair,round(p[index],5),round(actual[index],5))
    cap = matchup_probabilities(league._arch_stat,league.matchups,0.,.07)
    assert np.isclose(cap.sum(),1) and cap.max()<=.07
    assert np.isclose(league.summary()['deck_wr']['hog-cycle'],.44)
    assert league.summary()['deck_pairs']['xbow']==1000
    league.register({'x':np.ones(1,np.float32)})
    for j in range(0,40,2):
        a,b = [league.matchmaker(0,i) for i in (j,j+1)]
        assert a.seed==b.seed and a.pair_id==b.pair_id and a.oid==b.oid
        assert a.arch_a==b.arch_a and a.arch_b==b.arch_b
        assert (a.swap_player_words!=b.swap_player_words) if a.sp else (a.p,b.p)==(0,1)


def test_br_layout_rng_and_frequencies():
    league = League(642,40,deck_pool='classic6',br_mode=True)
    for i in range(3):
        league.register({'x':np.array([i],np.float32)},i,kind='exploiter')
    assert league.self_play==4
    sides = first_sides(40,4).reshape(4,40)
    assert not sides[:,:4].any() and sides[:,4:].sum()==4*18
    drop = drop_bits(11,0,40,2,1.,4).reshape(4,40,2)
    assert drop[:,:4].all() and (drop[:,4:].sum(-1)==1).all()
    assert _learners(np.zeros((4,10,40)),rows=44).shape==(4,10,44)
    choices = [league._pick_opponent(0,0) for _ in range(20000)]
    assert not any(s for _,s in choices)
    hist = .9*np.bincount([i for i,_ in choices])/len(choices)
    np.testing.assert_allclose(hist,[.1,.1,.7],atol=.01)
    assert sum(league.matchmaker(0,i).sp for i in range(40))==4
    league.commit({'x':np.array([4],np.float32)},50,48000)
    assert len(league.pool)==3


def entry(path,identifier):
    doc = json.loads(path.with_suffix('.json').read_text())
    return dict(id=identifier,path=path.name,sha256=cp.digest(path),profile=doc['profile'],
                layout_sha256=doc['layout_sha256'],parent_sha256='c'*64,admitted_note='paired test')


def test_transactional_manifest(actor,tmp_path):
    path = tmp_path/'admitted.json'
    def fresh():
        return League(642,40,deck_pool='classic6',br_mode=True,opponent_manifest=str(path))
    league = fresh()
    a = entry(publish(tmp_path,actor,1),'first')
    with torch.no_grad():
        actor.p['anci/card'].add_(.1)
    b = entry(publish(tmp_path,actor,2),'second')
    for key,bad in [('profile','rs_10m_full'),('layout_sha256','0'*64),('sha256','1'*64),('id','first')]:
        path.write_text(json.dumps([a,dict(b,**{key:bad})]))
        with pytest.raises(ValueError):
            league.ingest_manifest(actor)
        assert league.pool==[] and league.next_oid==0 and not league.admissions
    meta = (tmp_path/b['path']).with_suffix('.json')
    raw = meta.read_text()
    doc = json.loads(raw)
    doc['reaction_delay_ticks'] = 0
    meta.write_text(json.dumps(doc))
    path.write_text(json.dumps([b]))
    with pytest.raises(ValueError):
        league.ingest_manifest(actor)
    meta.write_text(raw)
    path.write_text(json.dumps([a]))
    assert league.ingest_manifest(actor)==['first']
    state = league.state_dict()
    (tmp_path/a['path']).unlink()
    path.write_text(json.dumps([a,b]))
    draws = []
    for _ in range(2):
        l = fresh()
        l.load_state_dict(state)
        assert l.ingest_manifest(actor)==['second'] and not l.ingest_manifest(actor)
        assert [l.snapshots[i]['version'] for i in l.pool]==[1,2]
        draws.append([l._pick_opponent(1,2) for j in range(1000)])
    assert draws[0]==draws[1]
    path.write_text(json.dumps([b]))
    with pytest.raises(ValueError,match='append-only'):
        l.ingest_manifest(actor)


def test_retire_pinned_and_champion_share():
    l = League(5,40,opponent_manifest='enabled')
    for i in range(9):
        l.register({'x':np.array([i],np.float32)},i,kind='exploiter' if i else 'history')
    l._in_use[0][0].update(l.pool[1:])
    l._stat[2][:] = (100,100)
    l.register({'x':np.array([9],np.float32)},9,kind='exploiter')
    assert l.weights(2)['x'][0]==2 and 2 not in l.pool and 2 not in l.state_dict()['snapshots']
    assert l.metrics()['exploiter_count']==8
    outcomes = [l._pick_opponent(0,0)[0] for _ in range(10000)]
    assert 2 not in outcomes and abs(.5*np.mean(np.asarray(outcomes)>0)-.15)<.012


def test_stage3_configs_and_extension_identity(tmp_path):
    quoted = tmp_path/'quoted.cfg'
    quoted.write_text(f'@include "{ROOT}/configs/stage3/recipe_s3_v1.cfg"\n'
                      '[league]\nmatchup_curriculum="direct"\nopponent_manifest=""\n')
    assert load_profile(quoted)==load_profile(ROOT/'configs/stage3/recipe_s3_v1.cfg')
    champ,rs,br,h0,h60 = [load_profile(ROOT/f'configs/exp_s3_{name}/run.cfg') for name in
                           ('anci_v2_champ_10m','rs_champ_10m','br_exploiter_10m',
                            'ghost_ablation_h0','ghost_ablation_h60')]
    assert h60==replace(h0,critic_ghost_horizon=60)
    assert br.br_mode and br.rollout().learners==140 and br.updates==200
    assert champ.profile==NAME and champ.lr_scale==.75 and rs.profile=='rs_10m_full'
    for extra in (dict(anci_lr_mult=.04),dict(matchup_max_share=.06),dict(br_self_frac=.05),
                  dict(matchup_curriculum='bad'),dict(exploiter_frac=.6),dict(matchup_uniform_frac=-.1)):
        with pytest.raises(ValueError):
            replace(champ,**extra)
    base = load_profile(ROOT/'configs/exp_s2_anci_spr_vd_rnad_10m/run.cfg')
    old = {k:v for k,v in asdict(base).items() if not k.startswith(('anci_','br_','matchup_'))
           and k not in ('opponent_manifest','exploiter_frac')}
    assert effective_config(base,old)==old


def test_optimizer_diagnostics_and_rejection(actor,batch,monkeypatch):
    from crrlv2.training import learner, sequences, ppo
    from crrlv2.models import DualLaneCritic
    monkeypatch.setattr(learner,'random_state',torch.get_rng_state)
    monkeypatch.setattr(learner,'restore_random',torch.set_rng_state)
    cfg = replace(load_profile(ROOT/'configs/human_s0_smoke'), profile=NAME, actor_micro=96,
                  aux_mode='spr_self', anci_diagnostics=True, anci_lr_mult=.5)
    engine = learner.Learner(actor.train(),DualLaneCritic(seed=37),**cfg.learner())
    data = w6.targets(w6.training_table(batch,NAME),engine)
    ticks = np.arange(0,32,2)
    b, = sequences.microbatches(data,ticks,96)
    lp = engine._logp(actor,b)
    data['old_logp'][0,ticks] = ppo.selected(lp,b['actions']).view(3,16,2).transpose(0,1)
    before = engine.actor_ppo_opt.vector()
    score = engine._score
    monkeypatch.setattr(engine,'_score',lambda x,q:score(x,q)+1.)
    row = {}
    engine._ppo(data,[ticks],engine.schedule(),row)
    assert row['actor_steps']==0 and engine.rollbacks['ppo']==1
    assert row['k3_pre'][0][0] < 1.e-5 and row['k3_post'][0][0]>.99
    assert row['k3_post'][0]==row['ppo_rejected_k3']
    assert torch.equal(before,engine.actor_ppo_opt.vector())
    diag, = row['anci_candidates']
    assert 0<=diag['turnover']<=1 and 0<diag['tile_rms']<=1.5
    monkeypatch.setattr(engine,'_score',score)
    engine._ppo(data,[ticks],engine.schedule(),row)
    assert row['actor_steps']==1
    np.testing.assert_array_equal(row['k3_max'],np.maximum(row['k3_pre'][0],row['k3_post'][0]))


def test_live_append_and_resume_boundary(actor,tmp_path):
    path = tmp_path/'admissions.json'
    l = League(33,4,deck_pool='classic6',opponent_manifest=str(path),exploiter_frac=.5)
    old = l.register({'x':np.ones(1,np.float32)})
    first = l.matchmaker(0,2)
    assert first.oid==old
    a = entry(publish(tmp_path,actor,1),'first')
    path.write_text(json.dumps([a]))
    l.commit(None,1,256)
    assert l.ingest_manifest(actor)==['first']
    second = l.matchmaker(0,3)
    assert second.oid==old and first.seed==second.seed
    assert l.matchmaker(0,2).oid!=old
    cp.save(tmp_path/'cp',dict(league=l.state_dict()),update=1,config={},hashes={},summary={})
    state,_ = cp.load(tmp_path/'cp',mapped=True)
    other = League(33,4,deck_pool='classic6',opponent_manifest=str(path),exploiter_frac=.5)
    other.load_state_dict(state['league'])
    assert other.admissions==[a] and other.pool==l.pool and not other.ingest_manifest(actor)


def test_cuda_cross_collect(monkeypatch):
    monkeypatch.setattr(gates,'FULL',NAME)
    gates.test_08_cuda_cross_collect_and_sequence_replay()


def test_cuda_forced_wait(tmp_path,monkeypatch):
    monkeypatch.setattr(w4,'NAME',NAME)
    w4.test_cuda_anci_forced_wait_three_drivers(tmp_path,monkeypatch)


def test_cuda_graphed_switches(tmp_path,opening,monkeypatch):
    monkeypatch.setattr(w5,'ANCI',NAME)
    w5.test_cuda_graph_switch_reset_padding(tmp_path,opening,NAME,BF16)


@pytest.mark.parametrize('phase,kind',[('ppo','kl'),('ppg','nan')])
def test_cuda_rollback(phase,kind,monkeypatch):
    monkeypatch.setattr(w4,'NAME',NAME)
    w4.test_cuda_graph_rollback(phase,kind,monkeypatch)


def test_cuda_paired_multiplier_sweep(tmp_path,actor):
    path = publish(tmp_path,actor,5)
    result = probes.run_probes(path,tmp_path,pool='classic6',openings=2,steps=100,stride=4,workers=2,
                               probes=['anci_residual'],anci_sweep=True)
    r = result['pools']['classic6']['anci_residual']
    assert list(r['sweep'])==['0.0','0.25','0.5','1.0']
    assert r['sweep']['0.0']['full_verdicts']==r['duel']['full_verdicts']
    assert r['sweep']['1.0']['full_score']==.5
    assert all(len(x['full_verdicts'])==4 for x in r['sweep'].values())


def test_cuda_br_graph_resume_twins(tmp_path,actor):
    path = tmp_path/'targets.json'
    cfg = tmp_path/'run.cfg'
    cfg.write_text(f'@include "{w4.SMOKE}/run.cfg"\n[run]\nprofile={NAME}\n'
                   f'[league]\nbr_mode=true\nopponent_manifest={path}\n'
                   '[rollout]\nenvs_per_chip=12\nprepack=true\nfrozen_graph_rows=64\n'
                   '[train]\nfast_data=true\ncuda_graphs=true\nfast_embedding=true\n'
                   '[learner]\nactor_micro=96\nanci_lr_mult=.5\nanci_diagnostics=true\n'
                   'aux_mode=spr_self\nppg_every=2\n[magnet]\nmode=rnad\nrefresh_updates=2\n')
    def run(d,*args):
        return subprocess.check_output(['bash','scripts/run.sh','run','--config',cfg,'--run-dir',d,
                                        '--publish-history','--updates','1',*args],cwd=ROOT,text=True)
    a = entry(publish(tmp_path,actor,1),'one')
    path.write_text(json.dumps([a]))
    left,right = tmp_path/'left',tmp_path/'right'
    run(left)
    shutil.copytree(left,right)
    with torch.no_grad():
        actor.p['anci/card'].add_(.002)
    b = entry(publish(tmp_path,actor,2),'two')
    path.write_text(json.dumps([a,b]))
    keys = []
    for d in (left,right):
        assert 'new-games' in run(d,'--resume')
        state,index = cp.load(d/'checkpoints',mapped=True)
        row = json.loads((d/'metrics.jsonl').read_text().splitlines()[-1])
        assert row['targets']['valid_seats']==4*48*14 and not row['targets']['engine_faults']
        assert row['learn']['rnad_refreshed'] and row['learn']['ppg_steps']
        assert not any(row['learn']['rollback'].values())
        assert state['league']['admissions']==[a,b] and state['league']['pool']==[0,1]
        assert row['league']['exploiter_count']==2
        keys.append(index['key'])
    assert keys[0]==keys[1]
    assert cp.digest(left/'policies/actor_u000002.npz')==cp.digest(right/'policies/actor_u000002.npz')
