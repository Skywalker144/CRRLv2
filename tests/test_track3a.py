"""CPU-only Track 3A contracts. Real native public observation, frozen actors, no trainer."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2.diagnostics import events, public, targets, trajectory, vocabulary
from crrlv2.diagnostics import __main__ as cli, models
from crrlv2.diagnostics.__main__ import main
from crrlv2.diagnostics.analysis import bootstrap, distribution, js
from crrlv2.diagnostics.collect import Reservoir, play, schedule
from crrlv2.diagnostics.models import shifted, shuffle, splits
from crrlv2.env.coordinates import to_world
from crrlv2.env.decks import fixed
from crrlv2.env.engine import Battle, Engine, vector
from crrlv2.env.schema import ACTOR, ROOT
from crrlv2.models.apex_deploy import apply_eval_temp_7way, extract_legal_masks


@pytest.mark.parametrize('seat',[0,1])
def test_hidden_fork(seat):
    with Engine() as eng, Battle(eng) as a, Battle(eng) as b:
        a.init_paired_deck(pair_seed=818,blue_deck=fixed(),red_deck=fixed('hog-cycle'))
        a.step(360)
        a.clone_active_to(b)
        def row(battle, side):
            w, _, fault = battle.extract_obs_v4_public(side)
            assert not fault
            return w
        w = row(a,seat)
        slot, tile = np.argwhere(extract_legal_masks(w)[1])[0]
        action = targets(w[None],np.array([slot+1]),np.array([tile]))[0]
        assert a.submit_action(seat,slot+1,tile)==(True,0)
        trace = [[],[]]
        for step in range(6):
            for i,battle in enumerate((a,b)):
                if step:
                    battle.step(5)
                trace[i].append(row(battle,1-seat))
            x,y = [public(np.stack(s)) for s in trace]
            if step < 5:
                for key in x:
                    assert x[key].tobytes()==y[key].tobytes()
                assert events(x).tobytes()==events(y).tobytes()
            else:
                assert x['ledger'].tobytes()!=y['ledger'].tobytes()
                assert len(events(x))==1 and len(events(y))==0
                assert x['cards'][-1,20]==action[0]
            for i,battle in enumerate((a,b)):
                moves = np.zeros((step+1,2),np.uint8)
                if not i:
                    moves[0] = action
                count = np.zeros(step+1,int)
                if not i:
                    count[1:5] = 1
                if step:
                    assert row(battle,seat)[185]==count[-1]
                q = trajectory(dict(action=moves,opponent_pending=count))['queue'][-1]
                assert (q[:,0]>0).sum()==count[-1]
                if count[-1]:
                    np.testing.assert_array_equal(q[4-step],action)


def test_terminal_autoreset():
    class Wait:
        def forward_batch(self,w,h):
            act = np.full((len(w),7),-1e9,np.float32)
            act[:,0] = 0
            return act,np.zeros((len(w),4,576),np.float32)
    g = dict(seed=981,opening=0,blue=0,red=0,decks=('xbow','hog-cycle'))
    with vector(1,workers=1) as env:
        x = play(env,[g],[Wait()],Reservoir(20,1,False),[],1600,{}, {})
        assert env.pack_v4().packed[0,177]==0
    n = g['length']
    assert 5*(n-1)<g['terminal_tick']<=5*n
    assert len(x['base'])==2*n and g['winner']==0
    for j,k in enumerate((4,8)):
        expected = np.tile(np.arange(n)+k<n,2)
        np.testing.assert_array_equal(x['valid'][:,j],expected)
    assert x['risk'][n-1]==x['risk'][-1]==1 and not x['hit'].any()


@pytest.mark.parametrize('folds',[2,3])
def test_nested_openings(folds):
    args = SimpleNamespace(matchups=30,openings_per_matchup=folds,actors=range(5),seed=334,folds=folds)
    games = schedule(args)
    assert len(games)==30*folds*25
    oid = np.repeat([g['opening'] for g in games],2)
    f = np.repeat([g['fold'] for g in games],2)
    bounds = 3*np.arange(len(oid)+1)
    seen = np.zeros(len(oid))
    for train,test,inner in splits(oid,f,args.seed):
        seen[test] += 1
        assert len(test)==30*25*2
        assert not set(oid[train]) & set(oid[test])
        predicted = []
        for source,dest in inner:
            assert not set(oid[source]) & (set(oid[dest])|set(oid[test]))
            assert not set(oid[dest]) & set(oid[test])
            predicted.extend(dest)
        np.testing.assert_array_equal(sorted(predicted),train)
        donor = shuffle(oid,bounds,(train,test),args.seed)
        assert (oid[donor//3]!=np.repeat(oid,3)).all()
        assert ((f[donor//3]==f[test[0]])==(np.repeat(f,3)==f[test[0]])).all()
    assert (seen==1).all()
    weight = bootstrap(dict(games=games,seed=4),50)
    assert (weight.reshape(51,30,folds).sum(2)==folds).all()


def test_p4_boundaries_and_censoring():
    z = torch.zeros(10,51)
    p = shifted(z,[4,6])['score']
    torch.testing.assert_close(p,torch.tensor([0.,.5,.75,.875,0.,.5,.75,.875,.9375,.9375]))
    a = np.zeros((40,2),np.uint8)
    a[32] = [3,7]
    y = trajectory(dict(action=a,opponent_pending=(np.arange(40)>32)&(np.arange(40)<=36)))
    assert not y['hit'][0] and y['hit'][1] and y['risk'][1]==32
    assert y['risk'][32]==1 and y['risk'][33]==7
    assert y['queue'][36,0,0]==3 and not y['queue'][37].any()


def test_standard_and_even_grid():
    w = np.zeros((1,3712),np.uint32)
    w[0,1:3] = np.flatnonzero(vocabulary())[:2] | 65536
    w[0,176] = 3|512
    w[0,104:140] = 0xffffffff
    mask = w[0,122:140].view(np.uint8)
    mask[:] = np.packbits((np.arange(576)>=18)&(np.arange(576)%18!=0),bitorder='little')
    act = np.array([[1.,2.,3.,9.,8.,7.,6.]],np.float32)
    wait,card,region = distribution(w,act,np.zeros((1,4,576)))
    logits = apply_eval_temp_7way(act[0],extract_legal_masks(w[0])[0],.5)
    prob = logits.softmax(0).numpy()
    np.testing.assert_allclose(wait,prob[:1],rtol=1e-6)
    np.testing.assert_allclose(card[0],prob[1:5]/prob[1:5].sum(),rtol=1e-6)
    np.testing.assert_allclose(region[0,:2].sum(1),1)
    assert not js(card,card).any()
    for slot in (1,2):
        tile = np.array([18*8+6])
        x,y = to_world(1,tile[0],slot==2)
        assert targets(w,np.array([slot]),tile)[0,1]==x//6000+3*(y//8000)


def test_cpu_pipeline(tmp_path, monkeypatch):
    path = ROOT/'data/baseline_v1_classic6/pure_actor/actor_u000100.npz'
    args = ['--out',str(tmp_path),'--actors',str(path if path.exists() else ACTOR),str(ACTOR),
            '--device','cpu','--workers','2','--matchups','2','--max-steps','48','--envs','9',
            '--states','24','--epochs','1','--width','32','--bootstrap','30']
    main(['collect',*args])
    # Trace the features actually consumed by the stack. The extra marker never
    # enters a feature vector. Include the supplier's train openings in the audit.
    original = cli.load
    def marked(*a):
        data,h,g,b = original(*a)
        data['row_id'] = torch.arange(b[-1])
        nonlocal opening
        opening = np.repeat([r['opening'] for r in g],np.diff(b))
        return data,h,g,b
    opening, supplied, checked = None, {}, []
    class Trace(models.Probe):
        def forward(self,b,h,ep,mode,p):
            rows = b['row_id'].numpy()
            seen = set(opening[rows])
            if torch.is_grad_enabled():
                self.trained = getattr(self,'trained',set()) | seen
            else:
                assert not self.trained & seen
            z = super().forward(b,h,ep,mode,p)
            if mode=='S3' and not torch.is_grad_enabled():
                feature = torch.cat((models.soft(z[:,83:].view(-1,4,51)).flatten(1),
                                     z[:,82:83].sigmoid()),1).half()
                supplied.update({i:(v,self.trained) for i,v in zip(rows,feature)})
            if mode=='W_pred_pending':
                torch.testing.assert_close(p,torch.stack([supplied[i][0] for i in rows]),rtol=0,atol=0)
                for i in rows:
                    assert opening[i] not in supplied[i][1]
                    assert all(j%2==next(iter(self.trained))%2 for j in supplied[i][1])
                checked.append(torch.is_grad_enabled())
            return z
    monkeypatch.setattr(cli,'load',marked)
    monkeypatch.setattr(models,'Probe',Trace)
    main(['analyze',*args])
    assert set(checked)=={False,True}
    meta = json.loads((tmp_path/'manifest.json').read_text())
    assert len(meta['shards'])==2 and len(meta['games'][0]['audit_sha256'])==64
    def invalid(x):
        raise AssertionError(x)
    result = json.loads((tmp_path/'summary.json').read_text(),parse_constant=invalid)
    assert result['games']==result['truncated']==16 and result['seats']==1536
    assert 0<result['Q3a']['states']<=24
    all_rows = result['oof']['all']
    assert all_rows['plays']>0 and all_rows['openings']==4
    assert all_rows['k4']==32*44 and all_rows['k8']==32*40
    assert set(all_rows['delta'])=={'existing','history','context','total_hist'}
    assert 'T2' not in all_rows['Q4_4'] and 'T2' in all_rows['Q4_8']
    assert 0<=all_rows['Q2']['P4']['pr_auc']['value']<=1
    assert 'ratio' in all_rows['Q4_4']['recovery']['troops']
    report = (tmp_path/'REPORT.md').read_text()
    assert 'W_pred_pending' in report and 'nan' not in report.lower() and 'inf' not in report.lower()
