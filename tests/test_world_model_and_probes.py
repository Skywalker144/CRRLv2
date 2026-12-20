"""Wave 3 information boundaries, real-engine labels, public probes and CUDA transactions."""
from dataclasses import asdict, replace
from types import SimpleNamespace
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import torch

from crrlv2.env.decks import fixed, CLASSIC6
from crrlv2.env.engine import Engine, CrSimVecEnvV2
from crrlv2.env.reaction import Reaction
from crrlv2.env.schema import ROOT
from crrlv2.models import DualLaneCritic,registry,world_model as wm
from crrlv2.models.apex_deploy import extract_legal_masks
from crrlv2.models.primitives import BF16
from crrlv2.models.recurrent_state import action_echo
from crrlv2.probes import run_probes,STRICT
from crrlv2.profiles import load_profile
from crrlv2.publication import publish,policy,public_digest
from crrlv2.training import Collector,Learner,TerminalReplay,auxiliary as aux,checkpoint
from crrlv2.training.learner import host_params
from crrlv2.training.returns import prepare_targets
from crrlv2.training.rollout import RolloutBatch

FULL='rs_10m_full'
MODES=wm.MODES[1:]


@pytest.fixture(scope='module',autouse=True)
def deterministic():
    old = torch.are_deterministic_algorithms_enabled()
    n = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    yield
    torch.use_deterministic_algorithms(old)
    torch.set_num_threads(n)


@pytest.fixture(scope='module')
def trace():
    # Compare the V4 labels to the independent V2 observations from step/reset.
    decks = [fixed('xbow'),fixed(next(k for k in CLASSIC6 if k!='xbow'))]
    words,private,actions,truth = [],[],[],[]
    with Engine() as tables, CrSimVecEnvV2(1,tables_handle=tables,decision_ticks=5,
            command_delay_ticks=20,include_privileged=True,auto_reset=False,
            ghost_horizon=60,ghost_idle_mode=1,num_threads=1) as env:
        env.set_env_decks(0,*decks)
        env.set_env_next_seed(0,642)
        blue,red,_ = env.reset()
        delay = Reaction()
        for t in range(96):
            raw = env.pack_v4(oracle_mode=0,include_privileged=True)
            private.append(raw.packed.copy())
            truth.append([(set(d.card_ids),s['opp_hand_ids'][0].copy(),s['opp_queue_ids'][0].copy(),
                           float(s['priv_global'][0,0])) for s,d in zip((blue,red),decks[::-1])])
            current = env.pack_v4(**STRICT)
            obs = delay.push(current.packed,None).packed
            words.append(obs)
            move = np.zeros((2,2),np.int32)
            if t==72:
                for seat in range(2):
                    legal,tiles = extract_legal_masks(obs[seat])
                    slot = np.flatnonzero(legal[:4])[0]
                    move[seat] = (slot+1,np.flatnonzero(tiles[slot])[0])
            actions.append(move)
            blue,red,_ = env.step(*(move.flatten()[:,None]))
            assert env.last_accepted().all()
    return (*(torch.from_numpy(np.stack(x).view(np.int32)) for x in (words,private,actions)),truth)


def test_belief_engine_truth(trace):
    _,u,_,truth = trace
    bv = aux.belief_labels(u,u.flip(1))
    assert bv['bv_valid'].all()
    assert (bv['bv_cycle'][0]!=bv['bv_cycle'][-1]).any()
    for t in (0,71,72,76,80,95):
        for i,(deck,hand,queue,mana) in enumerate(truth[t]):
            assert set((bv['bv_deck'][t,i].nonzero().flatten()+1).tolist())==deck
            expected = torch.full((124,),-1,dtype=torch.int8)
            for card in hand:
                if card:
                    expected[card-1] = 0
            for j,card in enumerate(queue):
                if card:
                    expected[card-1] = j+1
            assert torch.equal(expected,bv['bv_cycle'][t,i])
            assert bv['bv_elixir'][t,i]==min(15,int(16*mana+1.e-6))
    for bad in (0,65536+250):
        corrupt = u[0].clone()
        corrupt[:,92] = bad
        masked = aux.belief_labels(corrupt,u[0].flip(0))
        assert not (masked['bv_cycle']==1).any()
    dup = u[0].clone()
    dup[:,93] = dup[:,92]
    cycle = aux.belief_labels(dup,u[0].flip(0))['bv_cycle']
    assert not ((cycle==1)|(cycle==2)).any()


def test_both_physical_geometry(trace):
    u,_,actions,_ = trace
    picked = aux.rotate_intents(u,actions)
    assert not picked[actions[...,0]==0].any()
    assert torch.equal(aux.rotate_intents(u,picked[...,:2])[...,:2],actions)
    # Real legal deployable cells of both footprint types on symmetric decks.
    d = fixed('xbow')
    found = set()
    with Engine() as tables, CrSimVecEnvV2(4,tables_handle=tables,decision_ticks=5,
            command_delay_ticks=20,auto_reset=False,num_threads=1) as env:
        for i in range(4):
            env.set_env_decks(i,d,d)
            env.set_env_next_seed(i,123+i)
        env.reset()
        z = np.zeros(4,np.int32)
        for _ in range(74):
            pkt = env.step_v4(z,z,z,z,**STRICT)
        rows = torch.from_numpy(pkt.packed.view(np.int32))
        for row,packet in zip(rows,pkt.packed):
            legal,cells = extract_legal_masks(packet)
            for k in np.flatnonzero(legal[:4]):
                even = int(packet[176]>>(8+int(k)))&1
                found.add(even)
                tiles = torch.as_tensor(np.flatnonzero(cells[k]),dtype=torch.int32)
                moves = torch.stack((torch.full_like(tiles,int(k)+1),tiles),-1)
                output = aux.rotate_intents(row.expand(len(tiles),-1),moves)
                assert torch.equal(output[:,1],(31+even-tiles//18)*18+17+even-tiles%18)
                assert ((output[:,1]>=0)&(output[:,1]<576)).all()
        assert found=={0,1}
        assert not aux.rotate_intents(rows,torch.tensor([[5,0],[6,0]]*4))[:,1:].any()
    a = torch.arange(16).view(1,1,8,2)
    assert aux.opposite(a,6).flatten().tolist()==list(range(8,16))+list(range(4))


@pytest.fixture(scope='module')
def batch(trace):
    u,priv,actions,_ = trace
    # Two copies of each real seat, two interleaved banks, at the first card plays.
    def ring(x):
        return x[60:92].repeat_interleave(2,0).repeat_interleave(2,1).unsqueeze(0)
    words,priv,actions = map(ring,(u,priv,actions))
    shape = (1,64,2)
    z = torch.zeros(shape)
    mask = z.bool()
    idx = torch.arange(64).view(1,-1,1).expand(shape)//2
    resets = torch.zeros((1,64,3),dtype=torch.bool)
    echoes = action_echo(words[:,:,:3],actions[:,:,:3])
    echoes = torch.cat((torch.zeros_like(echoes[:,:2]),echoes[:,:-2]),1)
    states = {t:registry.initial_state(FULL,3) for t in (0,1,32,33)}
    seq = SimpleNamespace(length=16,starts=states,prev_actions=echoes,reset_before=resets)
    return RolloutBatch(packed=words,critic_packed=priv,both_actions=actions,
            oracle=torch.empty((1,64,3,0),dtype=torch.int32),old_logp=torch.zeros((1,64,3,2)),
            accepted=torch.ones((*shape,2),dtype=torch.bool),stale_rejected=torch.zeros((*shape,2),dtype=torch.bool),
            faults=mask.byte(),dones=mask,episode_id=(torch.arange(64).view(1,-1,1)%2).expand(shape),
            decision_index=idx,pair_id=idx,first_side=mask,opponent_slots=idx,
            rewards=z,short_rewards=z,valid=~mask,transition_mask=~mask,
            free=(words[:,:,:3,176]&63)!=0,v=z+.1,vs=z,tail_packed=words[:,-2:],
            tail_v=z[:,:2],tail_vs=z[:,:2],sequences=seq)


def test_cross_chunk_and_boundaries(batch):
    m = aux.valid_horizons(batch,batch.packed[:,:,:3])
    assert m[0,0,0].all() and m[0,22,0,3] and not m[0,24,0,3]
    assert m[0,30,0,2] and not m[0,-2].any()
    for field in ('dones','valid','episode_id','decision_index'):
        x = getattr(batch,field).clone()
        if x.dtype==torch.bool:
            x[0,32,0] = ~x[0,32,0]
        else:
            x[0,32,0] += 20
        altered = replace(batch,**{field:x})
        m = aux.valid_horizons(altered,batch.packed[:,:,:3])
        assert not m[0,30,0].any() and not m[0,31,0,3]  # h20 extends beyond the tail
        assert m[0,31,0,0] and m[0,30,1,0]
    resets = batch.reset_before.clone()
    resets[0,32,0] = True
    altered = replace(batch,sequences=SimpleNamespace(reset_before=resets))
    assert not aux.valid_horizons(altered,batch.packed[:,:,:3])[0,30,0].any()


def test_public_physics_and_events(batch):
    u = batch.packed[:,:,:3]
    occ,hp,cls,lane = aux.visible(u)
    assert torch.equal(hp[0,0,0].sum(0),u[0,0,0,179:185].view(2,3).sum(1))
    label = aux.public_targets(batch,True)
    assert torch.equal(label['wm_occ'][:,0,0,0],occ[:,8,0])
    assert torch.equal(label['visible_hp_delta'][:,0,0,1],(hp[:,16,0]-hp[:,0,0])/1000)
    assert torch.equal(label['wm_opp'][:,24,0,0].int(),aux.rotate_intents(
        batch.packed[:,24,2],batch.both_actions[:,24,2]))
    tokens = torch.tensor([[[[1,2,0]],[[0,0,0]],[[2,1,3]],[[0,0,0]]]])
    sides = torch.tensor([[[[1,0,0]],[[0,0,0]],[[1,1,1]],[[0,0,0]]]])
    hits = aux.arrivals(tokens,sides)
    assert hits.count_nonzero()==1 and hits[0,2,0,2]==3+wm.ENTITY_CLASSES
    tokens[0,2,0] = torch.tensor([3,3,3])
    assert aux.arrivals(tokens,sides).count_nonzero()==1


def new_learner(mode,phase='ppg',device='cpu',graphs=False):
    cfg = replace(load_profile(ROOT/'configs/human_s0_smoke'),profile=FULL,actor_micro=96,
                  aux_mode=mode,aux_phase=phase,actor_value_distill=False,
                  fast_data=True,cuda_graphs=graphs,fast_embedding=True,ppg_every=1)
    model = registry.build(FULL,seed=642).to(device)
    return cfg,Learner(model,DualLaneCritic(seed=7).to(device),**cfg.learner())


def targets(batch,l,fast=True):
    return prepare_targets(batch,TerminalReplay(),seed=37,need_aux=True,fast_data=fast,
                           aux_mode=l.aux_mode,aux_phase=l.aux_phase,spr_ema=l.spr_ema)[0]


def get_gradient(l,x,phase):
    q = np.arange(0,32,2)
    ref = l._anchors(x,[q])[0] if phase=='ppg' else None
    opt = l.optimizers[phase]
    captured = []
    def capture(lr):
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                          for p in l.actor.parameters()])
        captured.append(flat)
        active = any(p.grad is not None and p.grad.abs().sum()>0 for k,p in l.actor.p.items()
                     if k.startswith(wm.PREFIXES))
        assert active == any(l.aux_weights.values())
        return flat.norm(),flat.isfinite().all()
    opt.step = capture
    try:
        record = l._grad(phase,x,q,l.schedule(),ref)
    finally:
        del opt.step
    assert record['good'] and np.isfinite(record['loss'])
    return record,captured[0]


@pytest.mark.parametrize('phase',['ppg','ppo'])
def test_spr_self_bitwise_privacy(batch,phase):
    _,l = new_learner('spr_self',phase)
    priv = batch.critic_packed.clone()
    priv[...,88:104] = 0
    priv[...,3200:] = 0x7fffffff
    actions = batch.both_actions.clone()
    actions[:,:,3] = torch.tensor([3,199])
    corrupt = replace(batch,critic_packed=priv,both_actions=actions)
    a,b = targets(batch,l),targets(corrupt,l,False)
    assert 'wm_opp' not in a and 'opp_elx' not in a and 'wdl' not in a
    for k in a.keys()-{'sequences'}:
        assert torch.equal(a[k],b[k]),k
    b['g'] = torch.full_like(b['g'],float('nan'))
    left,g = get_gradient(l,a,phase)
    right,h = get_gradient(l,b,phase)
    assert left==right and torch.equal(g,h)
    assert left['spr']>0 and left['aux_loss']>0
    assert left.get('long',left.get('value'))==0
    # At fixed input the self prediction has no opponent tensor at all.
    assert 'aux_wm/opponent' not in l.actor.p


@pytest.mark.parametrize('mode',MODES)
def test_loss_separation_and_checkpoint(batch,mode):
    _,l = new_learner(mode)
    a = targets(batch,l)
    base = prepare_targets(batch,TerminalReplay(),seed=37,need_aux=False)[0]
    assert torch.equal(base['adv'],a['adv']) and torch.equal(base['g'],a['g'])
    before = batch.rewards.clone()
    left,g = get_gradient(l,a,'ppg')
    if mode in wm.SPR:
        assert left['spr']>0 and 'visible_hp_delta' in left
        assert ('wm_opp' in a)==(mode=='spr_both')
        assert torch.equal(a['wm_z'][:,0,:,3],wm.frame_encoder(l.spr_ema,a['packed'][0,40])[None])
        state = l.state_dict()
        for v in l.spr_ema.values():
            v.fill_(3)
        l.load_state_dict(state)
        assert all(torch.equal(v,torch.from_numpy(state['spr_ema'][k])) for k,v in l.spr_ema.items())
    if mode in wm.BELIEF:
        assert 0<=left['recall_at_8']<=1 and left['cycle_ce']>0 and left['elixir_ce']>0
    if mode=='spr_both':
        a['wm_opp'] = a['wm_opp'].clone()
        a['wm_opp'][...,0] = 1
        a['wm_opp'][...,1] = 44
    else:
        l.aux_weights = {k:0. for k in l.aux_weights}
    right,h = get_gradient(l,a,'ppg')
    assert left['loss']!=right['loss'] and not torch.equal(g,h)
    assert torch.equal(a['adv'],base['adv']) and torch.equal(a['g'],base['g'])
    assert torch.equal(batch.rewards,before)


@pytest.mark.parametrize('mode',MODES)
@torch.no_grad()
def test_v4_head_isolation(tmp_path,trace,mode):
    u = trace[0][72]
    model = registry.build(FULL,seed=123,aux_mode=mode)
    assert set(model.p)==registry.training_parameter_keys(model)
    assert set(registry.public_parameter_keys(model))==registry.public_parameter_keys(FULL)
    assert registry.layout_digest(model)==registry.layout_digest(FULL)
    assert model.deploy_count==sum(model.p[k].numel() for k in registry.public_parameter_keys(model))
    prev,state = model.step(u,None,auxiliary=True)
    for k,p in model.p.items():
        if k.startswith(wm.PREFIXES):
            p.fill_(.5)
    path = publish(tmp_path,model,5)
    with np.load(path) as params:
        assert set(params.files)==registry.public_parameter_keys(model)
        assert not any(k.startswith(wm.PREFIXES) or 'aux_' in k for k in params.files)
    deployed = policy(path,'cpu',mode=BF16).model
    assert not any(k.startswith(wm.PREFIXES) for k in deployed.p)
    assert public_digest(host_params(model))==public_digest(host_params(deployed))
    out,next_state = deployed.step(u,None)
    assert torch.equal(out.act,prev.act) and torch.equal(out.tile,prev.tile)
    assert all(torch.equal(v,vars(next_state)[k]) for k,v in vars(state).items())


@pytest.mark.parametrize('seed',[97300,97301,98300,98301])
def test_reject_holdout(tmp_path,seed):
    with pytest.raises(ValueError,match='holdout'):
        run_probes(tmp_path/'never.npz',tmp_path,seed=seed,openings=2)


@pytest.mark.parametrize('profile',['apex_10m',FULL])
def test_probe_suite(tmp_path,profile):
    actor = registry.build(profile,seed=642,observation=registry.A1)
    path = publish(tmp_path,actor,0)
    result = run_probes(path,tmp_path,openings=2,steps=100,stride=5,pool='core80',
                        device='cpu',workers=2)
    assert json.loads((tmp_path/'probes.json').read_text())==result
    assert 'hand_ap' in (tmp_path/'probes.md').read_text()
    v = result['pools']['core80']
    assert v['stale']['eligible_non_wait_intents']>0
    assert sum(s['informative'] for s in v['oracle'].values())>0
    assert v['memory']['macro']['decisions']>0
    assert v['memory']['macro']['applicable']==(profile==FULL)
    b = v['linear_belief']
    assert not set(b['train_seeds'])&set(b['validation_seeds'])
    assert 0<=b['planner']['hand_f1']<=1 and b['public_time']['mae']>=0
    assert ('hidden' in b)==(profile==FULL)
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('mode,phase',[(mode,'ppg') for mode in MODES]+[('spr_both','ppo')])
def test_cuda_graph_end_to_end(mode,phase):
    cfg,l = new_learner(mode,phase,'cuda',True)
    with Collector(l.actor,l.critic,cfg.rollout()) as collector:
        b = collector.collect()
        a,c,stats = prepare_targets(b,TerminalReplay(),seed=932,fast_data=True,
                                    aux_mode=mode,aux_phase=phase,spr_ema=l.spr_ema)
        assert not stats['faults'] and stats['OppActionCond']==(mode=='spr_both')
        result = l.update(a,c)
        assert not any(result['rollback'].values()) and result['ppg_steps']>0
        assert result[phase]['aux_loss']>0 and result['actor_steps']>0
        assert l.graphs.training is not None and result['ppo']['value']==0.
        assert result['ppg']['long']==0.
        print(mode,phase,result[phase]['aux_loss'],torch.cuda.max_memory_reserved()/2**30)


def test_cuda_teacher_rollback(monkeypatch):
    cfg,l = new_learner('hybrid',device='cuda',graphs=True)
    with Collector(l.actor,l.critic,cfg.rollout()) as collector:
        b = collector.collect()
    a = targets(b,l)
    weights = l.actor_ppg_opt.vector()
    initial = {k:v.clone() for k,v in l.spr_ema.items()}
    post = l._post_kl
    def fail(*args):
        # This fault occurs after candidate optimizer steps and teacher updates.
        assert any(not torch.equal(v,l.spr_ema[k]) for k,v in initial.items())
        for v in l.spr_ema.values():
            v.fill_(float('nan'))
        return post(*args)+1.
    monkeypatch.setattr(l,'_post_kl',fail)
    l._ppg(a,[np.arange(0,32,2)],l.schedule(),{})
    assert l.rollbacks['ppg']==1 and l.actor_ppg_opt.t==0
    assert torch.equal(l.actor_ppg_opt.vector(),weights)
    assert all(torch.equal(v,l.spr_ema[k]) for k,v in initial.items())


def test_cuda_new_games_teacher(tmp_path):
    cfg = tmp_path/'run.cfg'
    cfg.write_text(f'@include "{ROOT}/configs/human_s0_smoke/run.cfg"\n[run]\nprofile={FULL}\n'
                   '[train]\nfast_data=true\ncuda_graphs=true\nfast_embedding=true\n'
                   '[learner]\nactor_micro=96\naux_mode=hybrid\nppg_every=1\nactor_value_distill=false\n')
    cmd = ['bash','scripts/run.sh']
    subprocess.check_output([*cmd,'check-config','--config',cfg],cwd=ROOT)
    def run(folder,*args):
        return subprocess.check_output([*cmd,'run','--config',cfg,'--run-dir',folder,
                                        '--publish-history','--updates','1',*args],cwd=ROOT,text=True)
    a,b = tmp_path/'a',tmp_path/'b'
    run(a)
    shutil.copytree(a,b)
    keys = []
    for folder in (a,b):
        assert 'new-games' in run(folder,'--resume')
        state,info = checkpoint.load(folder/'checkpoints',mapped=True)
        assert set(state['learner']['spr_ema'])==set(wm.TEACHER)
        assert info['update']==2 and not any(state['learner']['rollbacks'].values())
        keys.append(info['key'])
    print('Wave 3 new-games',*keys)
    assert keys[0]==keys[1]
    assert checkpoint.digest(a/'policies/actor_u000002.npz')==checkpoint.digest(b/'policies/actor_u000002.npz')


def test_probe_intervention_preserves_schema():
    from crrlv2.probes import intervene
    state = registry.initial_state(FULL,4).map(torch.ones_like)
    original = state.map(torch.clone)
    selected = torch.tensor([True,False,False,True])
    altered = intervene(state,'all',selected)
    for k,v in vars(state).items():
        w = getattr(altered,k)
        assert w.dtype==v.dtype and torch.equal(v,getattr(original,k))
        assert torch.equal(w[~selected],v[~selected])
        if k!='orientation':
            assert not w[selected].any()
        else:
            assert torch.equal(w,v)


def test_cross_episode_label_padding(batch):
    links = batch.transition_mask.clone()
    links[0,22,0] = False
    out = aux.public_targets(replace(batch,transition_mask=links),True)
    for k,v in out.items():
        assert not v[0,22,0].any(),k
    actions = batch.both_actions.clone()
    actions[:,:,2:] = torch.tensor([4,40])
    other = replace(batch,both_actions=actions)
    a,b = aux.public_targets(batch),aux.public_targets(other)
    assert all(torch.equal(a[k][:,:,:2],b[k][:,:,:2]) for k in a)
    assert not torch.equal(aux.public_targets(other,True)['wm_opp'][:,:,:2],
                           aux.public_targets(batch,True)['wm_opp'][:,:,:2])


@pytest.mark.parametrize('failure',['kl','nonfinite'])
def test_ppg_rollback_and_ema_disk_roundtrip(tmp_path,batch,monkeypatch,failure):
    # Exercise the real Transaction, optimizer and PPG on CPU. No device RNG here.
    monkeypatch.setattr(torch.cuda,'get_rng_state',lambda:None)
    monkeypatch.setattr(torch.cuda,'set_rng_state',lambda _:None)
    cfg,l = new_learner('hybrid')
    a = targets(batch,l)
    q = [np.arange(0,32,2)]
    before = {k:v.clone() for k,v in l.spr_ema.items()}
    model = l.actor_ppg_opt.vector()
    post = l._post_kl
    def reject(*args):
        assert any(not torch.equal(v,before[k]) for k,v in l.spr_ema.items())
        for v in l.spr_ema.values():
            v.fill_(float('nan'))
        return post(*args)+(1. if failure=='kl' else np.nan)
    monkeypatch.setattr(l,'_post_kl',reject)
    l._ppg(a,q,l.schedule(),{})
    assert l.rollbacks['ppg']==1 and l.rollbacks['nonfinite']==int(failure=='nonfinite')
    assert l.actor_ppg_opt.t==0 and not l.actor_ppg_opt.m.any()
    assert torch.equal(model,l.actor_ppg_opt.vector())
    assert all(torch.equal(v,before[k]) for k,v in l.spr_ema.items())
    if failure=='kl':
        return
    monkeypatch.setattr(l,'_post_kl',post)
    stats = {}
    l._ppg(a,q,l.schedule(),stats)
    assert stats['ppg_steps']==1 and l.actor_ppg_opt.t==1
    folder = tmp_path/'teacher'
    checkpoint.save(folder,{'learner':l.state_dict()},update=0,hashes={},config=asdict(cfg),summary={})
    state,info = checkpoint.load(folder,mapped=True)
    expected = {k:v.clone() for k,v in l.spr_ema.items()}
    for v in l.spr_ema.values():
        v.zero_()
    l.load_state_dict(state['learner'])
    assert all(torch.equal(v,expected[k]) for k,v in l.spr_ema.items())
    assert info['update']==0


def test_repair_and_legacy_contract(tmp_path):
    from crrlv2.experiment import _ensure_policies
    from crrlv2.provenance import effective_config
    legacy = load_profile(ROOT/'configs/wave2_fast/rs_10m_full.cfg')
    keys = ('aux_mode','aux_phase','spr_ema_decay','spr_weight','pub_spatial_weight',
            'pub_hp_weight','belief_v2_weight','actor_value_distill')
    old = {k:v for k,v in asdict(legacy).items() if k not in keys}
    assert effective_config(legacy,old)==old
    cfg = load_profile(ROOT/'configs/wave3/rs_10m_hybrid.cfg')
    assert effective_config(cfg,old)!=old
    model = registry.build(FULL,seed=cfg.seed,aux_mode=cfg.aux_mode)
    _ensure_policies(tmp_path,cfg,None,{},0,host_params(model))
    with np.load(tmp_path/'policies/actor_u000000.npz') as saved:
        assert set(saved.files)==registry.public_parameter_keys(FULL)
    with pytest.raises(ValueError):
        replace(cfg,spr_ema_decay=1.)
    with pytest.raises(ValueError):
        replace(cfg,pub_hp_weight=-.1)

