"""Observed-time legacy labels, hand-only entropy and paired PFSP quotas."""
from dataclasses import replace
import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2 import probes
from crrlv2.env.decks import fixed
from crrlv2.env.engine import CrSimVecEnvV2, library
from crrlv2.env.reaction import Reaction
from crrlv2.env.schema import ROOT
from crrlv2.models import registry
from crrlv2.models.apex import PolicyOutput
from crrlv2.models.primitives import centered_soft_cap
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config
from crrlv2.training import checkpoint, ppg, ppo, returns
from crrlv2.training.league import League

BASES = [ROOT/'configs'/f'exp_base{x}_10m' for x in ('1_kata_250ms','2_human_gru')]
MODES = dict(belief_label_clock='obs',opt_entropy_mode='chain_card',opponent_sampling='balanced')


@pytest.fixture(scope='module',autouse=True)
def single_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.mark.parametrize('path',BASES)
def test_config(path):
    cfg = load_profile(path)
    assert MODES.keys() <= effective_config(cfg).keys()
    other = replace(cfg,**MODES)
    for key,v in MODES.items():
        assert effective_config(other)[key] == v
        with pytest.raises(ValueError):
            replace(cfg,**{key:'other'})
    assert other.rollout().belief_label_clock=='obs'
    assert other.learner()['opt_entropy_mode']=='chain_card'


@pytest.mark.parametrize('deck,seed,card,slot,tile,bucket',[
    ('hog-cycle',5628,37,3,268,9),('pekka-bridge',5631,113,1,381,12)])
def test_public_counterfactual(deck,seed,card,slot,tile,bucket):
    # Two identical worlds: submit on the first only, observe from the other seat.
    n = 2
    delay = Reaction()
    labels = probes._Beliefs(n)
    clock = returns.BeliefDelay(1)
    compact = np.empty_like(clock.previous)
    schema = probes.load_schema_v2()
    out = SimpleNamespace(features=dict(decision=torch.zeros(4,1,2)))
    zero = np.zeros(2,np.int32)
    kwargs = dict(oracle_mode=0,include_privileged=True)
    with CrSimVecEnvV2(n,num_threads=1,decision_ticks=5,auto_reset=False,command_delay_ticks=20,
                        include_privileged=True,ghost_horizon=0,lib_path=library()) as env:
        for i in range(n):
            env.set_env_decks(i,fixed(deck),fixed('hog-cycle'))
            env.set_env_next_seed(i,seed)
        env.reset()
        current = env.pack_v4(**kwargs)
        for t in range(0,506,5):
            public = env.pack_v4(**probes.STRICT).packed
            frame = delay.push(public,None).packed
            if card==113 or t<=415:
                np.testing.assert_array_equal(public[2],public[3])
            if t==420:
                assert current.packed[2,88+slot-1]&65535 != card
            # Ledger tokens are deliberately corrupted in the private stream.
            packet = current.packed.copy()
            packet[:,15:23] = 65536+1
            clock.push(packet,compact)
            if t==0:
                assert not compact.any()
            if t==5:
                assert not frame[:,177].any() and compact[:,0,5].all()
            labels.observe(packet,frame,np.ones(4,bool),out,None,schema)
            if t in (420,425):
                r = labels.records
                assert r['time'][-1][2] == t-5
                assert compact[2,0,4]==r['bucket'][-1][2]
                assert (card in compact[2,0,:4]) == (t==420)
                assert r['bucket'][-1][2] == (15 if t==420 else bucket)
                assert r['hand'][-1][2,card-1] == (t==420)
                assert r['seen'][-1][2,card-1] == (card==37 and t==425)
                assert not r['seen'][-1][2,0]
            slots,tiles = zero.copy(),zero.copy()
            if t==395:
                slots[0],tiles[0] = slot,tile
            env.step_v4(slots,tiles,zero,zero,out=current,**kwargs)
    assert len(labels.records['time'])==101
    report = probes._belief_report(labels.records,[seed,seed+1])
    assert report['obs_truth']['validation_rows']==202
    assert 0 < report['visible_only']['balance_coverage'] < 1
    assert not probes._public_balance_mask(np.array([415,420,425,500])).any()
    if card==113:
        assert not np.any(labels.seen)
    json.dumps(report,allow_nan=False)


def test_label_reset_and_ppg_denominator():
    clock = returns.BeliefDelay(6)
    clock.previous.fill(1)
    done,fault = np.zeros((2,4,4),bool)
    done[0,1] = fault[0,2] = True
    clock.reset(done|fault)
    assert not clock.previous[0,[1,2,5]].any()
    assert clock.previous[0,[0,3,4]].all() and clock.previous[1:].all()
    n = 3
    u = torch.zeros(n,3712,dtype=torch.int32)
    yes = torch.ones(n,dtype=torch.bool)
    labels = torch.zeros(n,dtype=torch.long)
    bel = torch.zeros(n,288,requires_grad=True)
    out = PolicyOutput(torch.zeros(n,7),torch.zeros(n,4,576),torch.zeros(n,54),bel,
                       torch.zeros(n,144,8),torch.zeros(n),torch.zeros(n,4))
    b = dict(valid=yes,packed=u,actions=torch.zeros(n,2),wdl_valid=yes,wdl=labels,
             delta_valid=yes,delta_hp=labels,opp_hand=torch.zeros(n,256),opp_elx=labels,
             g=labels.float(),spatial_valid=yes[:,None].expand(n,2),spatial=torch.zeros(n,144,8),
             belief_valid=torch.tensor([False,True,False]))
    counts = ppo.actor_counts(b,True)
    assert counts[ppo.BELIEF]==1 and counts[ppo.VALID]==3
    anchor = ppo.logps(out,*ppo.legal_masks(u))
    loss,parts = ppg.ppg_loss(out,b,counts,anchor)
    assert parts['hand'].item()==pytest.approx(np.log(2))
    assert parts['elixir'].item()==pytest.approx(np.log(16))
    for absent, weight, active in [('opp_hand', 'opp_hand_weight', slice(256,272)),
                                   ('opp_elx', 'opp_elixir_weight', slice(0,256))]:
        partial = {k:v for k,v in b.items() if k != absent}
        value, _ = ppg.ppg_loss(out, partial, counts, anchor, **{weight:0.})
        grad, = torch.autograd.grad(value, bel)
        assert grad[1,active].any()
        assert bool(grad[1,:256].any()) == (absent != 'opp_hand')
        assert bool(grad[1,256:272].any()) == (absent != 'opp_elx')
    grad, = torch.autograd.grad(loss,bel)
    assert not grad[[0,2],:272].any() and grad[1,:272].any()
    b['belief_valid'].zero_()
    _,parts = ppg.ppg_loss(out,b,ppo.actor_counts(b,True),anchor)
    assert parts['hand']==parts['elixir']==0.


@pytest.mark.cuda
def test_cuda_two_bank_clock_survives_non_ppg():
    from crrlv2.models import DualLaneCritic
    from crrlv2.training import Collector, TerminalReplay
    from crrlv2.training.learner import host_params
    cfg = replace(load_profile(BASES[1]).rollout(),envs_per_chip=8,ticks=8,seq_len=4,
                  workers=2,frozen_graph_rows=16,belief_label_clock='obs')
    actor = registry.build('rs_10m_gru').cuda()
    league = League(17,8,sharp_frac=.5,opponent_sampling='balanced')
    league.register(host_params(actor))
    with Collector(actor,DualLaneCritic().cuda(),cfg,league=league) as col:
        for bank in col.banks:
            assert len(bank.groups)==1 and bank.sharp_rows is not None
            assert bank.sharp_rows.any() and not bank.sharp_rows.all()
        a = col.collect()
        assert not a.obs_belief[:,:2].any() and a.obs_belief[:,2:,:,-1].all()
        assert not a.packed[:,2:4,:,177].any()
        returns.prepare_targets(a,TerminalReplay(),seed=0,need_aux=False,fast_data=True)
        b = col.collect()
        assert b.obs_belief[...,5].all()
    words = torch.cat((a.critic_packed[:,-2:],b.critic_packed[:,:-2]),1)[:,:,:cfg.learners]
    hand,elx = returns.belief_labels(words.cpu().numpy().view(np.uint32),b.learner_valid.cpu().numpy())
    plain,critic,_ = returns.prepare_targets(replace(b,obs_belief=None),TerminalReplay(),seed=0)
    for fast in (True,False):
        obs,c,_ = returns.prepare_targets(b,TerminalReplay(),seed=0,fast_data=fast)
        np.testing.assert_array_equal(obs['opp_hand'].cpu().numpy(),hand)
        np.testing.assert_array_equal(obs['opp_elx'].cpu().numpy(),elx)
        for k in ('packed','adv','g','old_logp','actions','wdl','delta_hp','spatial'):
            assert torch.equal(obs[k],plain[k])
        assert all(torch.equal(critic[k],c[k]) for k in c)


def test_quota_age_rng_and_restart():
    def pool():
        league = League(642,8,deck_pool='classic6',sharp_frac=.35,opponent_sampling='balanced')
        for i in range(18):
            league.register({'p':np.array([i],np.float32)},50*i)
        return league
    league,control = pool(),pool()
    count = 4096
    pairs = []
    for i in range(count):
        bank,row = i%2,4+8*((i//2)%4)
        a,b = [league.matchmaker(bank,row+j) for j in range(2)]
        assert (a.oid,a.sharp,a.seed)==(b.oid,b.sharp,b.seed)
        d,e = control._sample_decks()
        assert (a.blue,a.red)==(d,e)
        # Keep many opponent IDs live throughout, including old versions.
        pairs.append((bank,row,a,b))
    ids = np.array([a.oid for _,_,a,_ in pairs]).reshape(-1,4)
    assert (ids[:,0]==league.pool[-1]).all() and (ids[:,1]==league.pool[-2]).all()
    assert not np.isin(ids[:,2:],league.pool[-2:]).any()
    assert (ids[:32,2:]==ids[0,2:]).all()
    assert all(len(set(x))>10 for x in ids[:,2:].T)
    assert .32 < np.mean([a.sharp for _,_,a,_ in pairs]) < .38
    for bank,row,a,b in pairs:
        league._close(bank,row,a,1)
        league._close(bank,row+1,b,-1)
    m = league.metrics()
    assert m['recent2_new_share']==m['old_new_share']==m['recent2_completed_share']==.5
    assert m['new_versions']['850']==m['completed_versions']['800']==count//4
    for i in range(19):
        league._pick_opponent(0,0)
    snap = league.state_dict()
    other = pool()
    other.load_state_dict(snap)
    for i in range(300):
        assert league._pick_opponent(i%2,i%4)==other._pick_opponent(i%2,i%4)
        assert league._sample_decks()==other._sample_decks()


def test_quota_startup_expiry_and_hard_weights():
    league = League(42,8,opponent_sampling='balanced')
    def add(i):
        return league.register({'p':np.array([i],np.float32)},50*i)
    a = add(0)
    assert league._pick_opponent(0,0)==(a,False)
    b = add(1)
    assert {league._pick_opponent(0,0)[0] for _ in range(31)}=={a,b}
    c,d = add(2),add(3)
    league._stat[a][:] = [1000.,1000.]
    league._stat[b][:] = [1000.,0.]
    league._in_use[0][0].update({a:2,b:2,c:2,d:2})
    assert league._quota==0
    for i in range(33):
        assert league._pick_opponent(0,0)[0]==d
        assert league._pick_opponent(1,1)[0]==c
        assert league._pick_opponent(0,2)[0]==b
        league._pick_opponent(1,3)
        assert all(n==31-i%32 for _,n in league._history_cache.values())
    assert league._history_cache.keys()=={2,3}
    with pytest.raises(ValueError,match='sampling'):
        League(42,8).load_state_dict(league.state_dict())


def _entropy_case(device):
    # Empty, ability only, one playable card + ability, two and four cards.
    x = torch.zeros(5,3712,dtype=torch.int32,device=device)
    x[:,1:5] = 65537
    x[:,104:176:18] = 3
    x[:,176] = torch.tensor([0,16,17,51,63],device=device)
    raw = torch.arange(35,device=device,dtype=torch.float).reshape(5,7).sin().requires_grad_()
    return x,raw


def _entropy(packed,raw,beta):
    opt,tile = ppo.legal_masks(packed)
    mask = torch.cat((torch.ones_like(opt[:,:1]),opt),1)
    act,z = centered_soft_cap(raw,mask,8.,zloss_quad=False,zloss_thresh=6.)
    out = PolicyOutput(act,raw.new_zeros(len(raw),4,576),zloss_act=z,
                       zloss_tile=raw.new_zeros(len(raw),4),act_raw=raw)
    b = dict(packed=packed,valid=mask[:,0],adv=z.detach()*0,
             actions=packed[:,:2]*0,old_logp=act[:,:2].detach()*0)
    loss,terms = ppo.ppo_loss(out,b,ppo.actor_counts(b),0.,0.,full_elixir_leak_weight=0.,
                              ppo_value_weight=0.,opt_entropy_mode='chain_card',
                              opt_entropy_beta=beta)
    return terms['chain_card_entropy'],loss


def test_chain_exact_entropy_raw_gradient_and_singletons():
    packed,raw = _entropy_case('cpu')
    h,loss = _entropy(packed,raw,.006)
    g, = torch.autograd.grad(h,raw)
    assert g.isfinite().all() and not g[:3].any()
    assert not g[:,[0,5,6]].any() and g[3:,1:5].abs().sum()>0
    opt,_ = ppo.legal_masks(packed)
    act,_ = centered_soft_cap(raw,torch.cat((torch.ones_like(opt[:,:1]),opt),-1),8.)
    expected = 0.
    for i,k in ((3,2),(4,4)):
        p = act[i,1:1+k].softmax(-1)
        expected -= act[i].softmax(-1)[1:5].sum()*(p*p.log()).sum()/np.log(k)
    torch.testing.assert_close(h,expected/4)
    assert loss.isfinite()


@pytest.mark.parametrize('name',['apex_10m','rs_10m_gru','anci_10m_full','rs_loop_10m'])
def test_model_wait_bias(name):
    model = registry.build(name,observation=registry.A1)
    with CrSimVecEnvV2(1,num_threads=1,decision_ticks=5,command_delay_ticks=20,lib_path=library()) as env:
        env.set_env_decks(0,fixed('hog-cycle'),fixed('xbow'))
        env.reset()
        z = np.zeros(1,np.int32)
        for _ in range(60):
            packet = env.step_v4(z,z,z,z,**probes.STRICT)
        u = torch.from_numpy(packet.packed.copy().view(np.int32))
    out,_ = registry.step(model,u,u[:,:0],auxiliary=True)
    b = dict(packed=u,valid=torch.ones(2,dtype=torch.bool),
             adv=torch.zeros(2),g=torch.zeros(2),actions=u[:,:2]*0,old_logp=torch.zeros(2,2))
    _,terms = ppo.ppo_loss(out,b,ppo.actor_counts(b),0.,0.,opt_entropy_mode='chain_card',
                           opt_entropy_beta=.006)
    h = terms['chain_card_entropy']
    bias,raw = torch.autograd.grad(h,(model.p['4_heads/wait_bias'],out.act_raw))
    assert h>0 and bias.item()==0. and torch.equal(raw[:,0],torch.zeros(2))
    assert raw[:,1:5].abs().sum()>0 and not raw[:,5:].any()
    with torch.no_grad():
        policy,_ = registry.step(model,u,u[:,:0],auxiliary=False)
        assert policy.act_raw is None and torch.equal(out.act,policy.act)


@pytest.mark.cuda
def test_cuda_chain_graph_exact():
    from crrlv2.training.graphs import _Graph
    packed,raw = _entropy_case('cuda')
    def step(b):
        x = b['raw'].detach().requires_grad_()
        h,loss = _entropy(b['packed'],x,b['beta'])
        return h,loss,torch.autograd.grad(loss,x)[0]
    b = dict(packed=packed,raw=raw.detach(),beta=raw.new_tensor(.006))
    graph = _Graph(step,b)
    for value in (.006, .001, 0.):
        b['beta'].fill_(value)
        assert all(torch.equal(x,y) for x,y in zip(graph.replay(b),step(b)))


@pytest.mark.cuda
@pytest.mark.parametrize('base',BASES)
def test_cuda_resume_branches(tmp_path,base):
    cfg = tmp_path/'run.cfg'
    cfg.write_text(f'@include "{base}/run.cfg"\n[run]\ncheckpoint_every=1\n[logging]\nauto_plot=false\n'
                   '[rollout]\nenvs_per_chip=8\nticks=64\nworkers=3\nvalue_micro=16\nfrozen_graph_rows=0\n'
                   '[learner]\nppg_every=2\nbelief_label_clock=obs\nopt_entropy_mode=chain_card\n'
                   'opt_entropy_beta=0.006\nopt_entropy_decay_end=10\n'
                   '[league]\nsnapshot_every=1\nopponent_sampling=balanced\nsharp_frac=0.35\nsharp_start_frames=0\n'
                   '[evaluation]\neval_every=0\n')
    def run(folder,n,*extra):
        return subprocess.check_output(['bash','scripts/run.sh','run','--config',cfg,'--run-dir',folder,
                                        '--updates',str(n),'--publish-history',*extra],cwd=ROOT,text=True)
    twins = (tmp_path/'a',tmp_path/'b')
    run(twins[0],3)
    shutil.copytree(*twins)
    for d in twins:
        assert 'new-games' in run(d,1,'--resume')
        r = json.loads((d/'metrics.jsonl').read_text().splitlines()[-1])
        assert not r['targets']['engine_faults'] and not any(r['learn']['rollback'].values())
        assert r['learn']['ppg_steps'] and r['learn']['ppo']['chain_card_entropy']>0
        assert r['league']['recent2_new_share']<1
    heads = [checkpoint.load(d/'checkpoints',verify_only=True)[1] for d in twins]
    hashes = [checkpoint.digest(d/'policies/actor_u000004.npz') for d in twins]
    assert heads[0]==heads[1] and hashes[0]==hashes[1]
    print(base.name,heads[0]['key'],hashes[0])
