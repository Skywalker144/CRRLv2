"""Real CUDA inference, native auto-reset and on-disk AutoElo contracts."""
from dataclasses import asdict, replace
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from crrlv2 import autoelo, evaluation
from crrlv2.env.decks import CLASSIC6, fixed
from crrlv2.env.schema import ROOT, Observation
from crrlv2.models import ApexActor
from crrlv2.models.apex_deploy import _splitmix64, apply_eval_temp_7way, GREEDY, init_seat_rng
from crrlv2.profiles import load_profile
from crrlv2.provenance import identity
from crrlv2.publication import publish
from crrlv2.training import checkpoint as cp


@pytest.fixture
def folder():
    parent = ROOT/'data/tmp'
    parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=parent) as tmp:
        yield Path(tmp)


def test_jump_edges_and_paired_bootstrap(monkeypatch):
    monkeypatch.setattr(autoelo, '_history', lambda _: [dict(update=i) for i in range(25)])
    cfg = dict(autoelo.DEFAULTS,skip_strides='1,2,4,8',stride=2,anchor_first=True,bootstrap=50)
    plan = dict(arms=[dict(name='a')])
    nodes,edges,finals = autoelo.selection(plan,cfg)
    assert len(nodes)==13 and finals==['a@24']
    assert set(edges)=={tuple(sorted((f'a@{2*i}',f'a@{2*j}')))
                        for i in range(13) for j in range(i+1,13) if not i or j-i in (1,2,4,8)}
    with pytest.raises(ValueError,match='Disconnected'):
        autoelo.selection(plan,dict(cfg,skip_strides='2,4',anchor_first=False))
    # One win per opening, opposite winners on each leg. Resampling legs would widen this CI.
    match = dict(left='a',right='b',games=4,wins=2,draws=0,pair_scores=[.5,.5])
    args = ({'a':{},'b':{}},[match],['b'],cfg)
    assert autoelo.fit(*args)['elo_ci95']==[[1000,1000]]*2
    match.update(pair_scores=[0.,1.])
    ci = autoelo.fit(*args)['elo_ci95']
    assert ci==autoelo.fit(*args)['elo_ci95'] and ci[0][0]<1000<ci[0][1]


@pytest.mark.parametrize('pairs',[2,15,30,31,45,60])
def test_stratified_decks(pairs):
    cfg = dict(autoelo.DEFAULTS,pairs=pairs)
    rules = dict(pool='classic6',deck='xbow',exclude7=False,exclude8=False)
    openings = autoelo._openings(cfg,rules)
    assert len(openings)==pairs and openings==autoelo._openings(cfg,rules)
    names = [(a.deck_id,b.deck_id) for a,b in openings]
    assert all(a!=b and a in CLASSIC6 and b in CLASSIC6 for a,b in names)
    for k in range(0,pairs,30):
        batch = names[k:k+30]
        assert len(set(batch))==len(batch)
    for k in range(0,pairs-14,15):
        batch = names[k:k+15]
        assert len({frozenset(pair) for pair in batch})==15
        assert sorted(Counter(a for a,b in batch).values())==[2,2,2,3,3,3]


def test_joint_fit_against_reference(monkeypatch,tmp_path):
    monkeypatch.setattr(autoelo,'_history',lambda arm:[dict(update=u) for u in range(0,301,25)])
    path = tmp_path/'eval.cfg'
    path.write_text('[evaluation]\npairs=30\nstride=1\nskip_strides=1,2,4,8\n'
                    'anchor_first=true\ncross_milestones=100,200,300\nfinal_cross=true\nbootstrap=2000\n')
    cfg = autoelo.load_evaluation(path)
    nodes,edges,finals = autoelo.selection(dict(arms=[dict(name=k) for k in 'ABCDE']),cfg)
    assert (len(nodes),len(edges))==(65,415)
    assert all((f'A@{i}',f'B@{j}') in edges for i in (100,200,300) for j in (100,200,300))
    games,wins = np.zeros((2,65,65))
    rng = np.random.default_rng(7)
    matches = []
    for a,b in edges:
        i,j = list(nodes).index(a),list(nodes).index(b)
        scores = rng.integers(0,3,cfg['pairs'])
        games[i,j] = games[j,i] = 2*len(scores)
        wins[i,j],wins[j,i] = scores.sum(),games[i,j]-scores.sum()
        matches.append(dict(left=a,right=b,games=2*len(scores),wins=int(scores.sum()),draws=0,pair_scores=scores/2))
    result = autoelo.fit(nodes,matches,finals,cfg)
    ref = autoelo.bradley_terry_elo(wins,games,sparse=True)
    np.testing.assert_allclose(result['elo'],ref,atol=.001,rtol=0)
    assert np.isfinite(result['elo_ci95']).all() and result['final']['labels']==finals


def test_cuda_sampler():
    x = torch.tensor([-1,0,1,2**63-1,-2**63],device='cuda')
    assert evaluation.splitmix64(x).cpu().numpy().view(np.uint64).tolist()==[_splitmix64(v)[1] for v in x.tolist()]
    act = torch.tensor([[1.,0.,1.,-1e9,-1e9,-1e9,-1e9]],device='cuda')
    expected = apply_eval_temp_7way(act[0],np.array([1,1,0,0,0,0],bool),.5)
    torch.testing.assert_close(evaluation.tempered_logits(act,.5)[0].cpu(),expected)
    keys = torch.tensor([[i,i%2,7] for i in range(64)],device='cuda')
    tiles = torch.zeros((64,4,576),device='cuda')
    tiles[:,1,123] = 1.
    actions = evaluation.sample_gpu(act.expand(64,-1),tiles,keys,GREEDY)
    wait = act.softmax(1)[0,0].item()
    assert actions.tolist()==[[0,0] if _splitmix64(init_seat_rng(i,i%2)+7*0x9E3779B97F4A7C15)[1]/2**64<wait
                              else [2,123] for i in range(64)]


def _entry(folder,view,update):
    path = publish(folder,ApexActor('apex_6m',seed=update,**asdict(view)),update)
    return dict(path=str(path),manifest=cp.digest(path.with_suffix('.json')),sha256=cp.digest(path),
                observation=asdict(view))


def test_d25_pool_resets_and_order(folder):
    entries = [_entry(folder,v,i) for i,v in enumerate([Observation(25),Observation(25,False,False,False),
                                                       Observation(25,False,True,True)])]
    settings = dict(autoelo.DEFAULTS,workers=3,precision='bf16_train',pool_envs=4)
    jobs = [dict(index=i,actors=(a,b) if i%2==0 else (b,a),seed=8100+i//2,
                 decks=(fixed('xbow'),fixed('hog-cycle')) if i%4<2 else (fixed('log-bait'),fixed('xbow')))
            for i,(a,b) in enumerate([(0,1)]*12+[(2,1)]*2+[(1,1)]*2)]
    def run(n):
        results = {}
        evaluation.play_pooled(entries,jobs,dict(settings,pool_envs=n),
                               lambda job,result:results.update({job['index']:result}))
        assert len(results)==len(jobs)
        for i in range(0,len(jobs),2):
            assert results[i]['state_hash']==results[i+1]['state_hash']
            assert sum(results[i]['plays'])>0 and results[i]['tick']>0
        return results
    expected = run(4)
    np.random.default_rng(73).shuffle(jobs)
    assert run(12)==expected
    with pytest.raises(ValueError,match='command_delay_ticks'):
        evaluation.play_pooled(entries+[_entry(folder,Observation(),3)],jobs,settings,None)


def test_cross_pool_weight_residency_and_eviction(folder,monkeypatch):
    # Exercise both resident and evicted policies in one process. Real native
    # steps through the first legal deployments suffice for this lifetime test.
    views = (Observation(25),Observation(25,False),Observation(25,False,False,False))
    entries = [_entry(folder,views[i//12],i) for i in range(36)]
    jobs = [dict(actors=(i,i+1),seed=i,decks=(fixed('xbow'),fixed('log-bait')))
            for i in range(0,36,2)]
    real_bank,model = evaluation._bank,evaluation.InferencePool._model
    seen = set()
    def short_bank(*args):
        bank = real_bank(*args)
        state = next(bank)
        for _ in range(32):
            state = bank.send((yield state))
    def lookup(pool,idx):
        seen.add(idx)
        return model(pool,idx)
    monkeypatch.setattr(evaluation,'_bank',short_bank)
    monkeypatch.setattr(evaluation.InferencePool,'_model',lookup)
    monkeypatch.setattr(evaluation,'MODEL_CACHE_SIZE',32)
    cfg = dict(autoelo.DEFAULTS,pool_envs=6,workers=4,precision='bf16_train')
    evaluation.play_pooled(entries,jobs,cfg,None)
    assert seen==set(range(36))


def _commit(run,cfg,n):
    doc = identity(cfg,{},None,[])
    cp.atomic(run/'config.json',cp.canonical(doc))
    cp.save(run/'checkpoints',{},update=n,hashes=dict(run_id=doc['run_id']),config=doc['config'],summary={})
    rows = [cp.canonical(dict(update=i,run_id=doc['run_id'],wall_s=12.5)) for i in range(1,n+1)]
    cp.atomic(run/'metrics.jsonl',b'\n'.join(rows)+b'\n')


def test_partial_and_joint_histories(folder):
    cfg = load_profile(ROOT/'configs/smoke')
    partial = folder/'partial'
    _commit(partial,replace(cfg,profile='apex_18m'),3)
    publish(partial/'pure_actor',ApexActor('apex_18m'),2)
    plan = autoelo.run_autoelo(run_dir=partial,dry_run=True,workers=2,pool_envs=4)
    assert plan['partial_history'] and plan['selection'][0]['partial@2']['elapsed']==25
    arms = [folder/'left',folder/'right']
    for run in arms:
        _commit(run,cfg,2)
        for i in (0,2):
            _entry(run/'policies',cfg.observation,i)
    def joint():
        return autoelo.run_autoelo(folder/'out',run_dir=arms,dry_run=True,workers=2,pool_envs=4)
    with pytest.raises(ValueError,match='Missing published updates'):
        joint()
    for run in arms:
        _entry(run/'policies',cfg.observation,1)
    nodes,edges,finals = joint()['selection']
    assert len(nodes)==6 and len(edges)==7 and finals==['left@2','right@2']


def test_single_history_matrix_cache(folder):
    run = folder/'run'
    cfg = replace(load_profile(ROOT/'configs/smoke'),command_delay_ticks=25,use_oracle=False,
                  use_phys_ghost=False,use_observer_ledger=False)
    _commit(run,cfg,1)
    for i in (0,1):
        _entry(run/'policies',cfg.observation,i)
    config = folder/'eval.cfg'
    config.write_text('[evaluation]\npairs=2\nprecision=bf16_train\nbootstrap=20\ndeck_matrix_pairs=1\n')
    def rate(**kw):
        return autoelo.run_autoelo(folder/'out',config,run_dir=run,pool_envs=32,workers=3,**kw)
    out = folder/'out/autoelo'
    result = rate()
    assert result==json.loads((out/'results.json').read_bytes())
    assert 'final' not in result and not result['partial_history'] and result['command_delay_ticks']==25
    assert result['performance']['simulated_games']==34
    assert [r['elapsed'] for r in result['timeline']]==[0.,12.5]
    assert result['elo_ci95']==[r['elo_ci95'] for r in result['timeline']]
    cells = result['deck_matrix']['run@1']['cells']
    assert len(cells)==6 and 'N/A' in (out/'REPORT.md').read_text()
    for i,row in enumerate(cells):
        assert len(row)==6 and row[i] is None
        for j,c in enumerate(row):
            if i!=j:
                assert c['wins']+c['draws']+c['losses']==1 and c['score']==c['wins']+.5*c['draws']
    for plot in ('elo.png','deck_matrix.png'):
        assert (out/'plots'/plot).read_bytes().startswith(b'\x89PNG')
    cached = rate()
    assert cached['performance']['cache_hits']==2 and cached['performance']['simulated_games']==0
    assert cached['matches']==result['matches']
    path = out/'cache_v2'/result['matches'][0]['cache']
    record = json.loads(path.read_bytes())
    record['games'][0]['tick'] += 1
    cp.atomic(path,cp.canonical(record))
    with pytest.raises(ValueError,match='digest'):
        rate()
