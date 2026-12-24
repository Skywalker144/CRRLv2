"""Calibration, run isolation and uncertainty for paired cross-experiment ratings."""
from dataclasses import replace
import json

import numpy as np
import pytest

from crrlv2 import global_elo as elo
from crrlv2.env.schema import ROOT
from crrlv2.profiles import load_profile
from crrlv2.training import checkpoint as cp


def test_sparse_ladder_and_common_draws():
    records = [dict(left=a,right=b,pair_scores=[0.,.25,.5,.5]) for a,b in [('a','b'),('b','c')]]
    rates = elo._anchor_ratings(['a','b','c'],records,17301,100,2.)
    assert rates.shape == (101,3) and np.allclose(rates[:,1],1000)
    assert rates[0,0] < 1000 < rates[0,2]
    assert np.allclose(rates[:,0]+rates[:,2],2000)
    with pytest.raises(ValueError,match='disconnected'):
        elo._anchor_ratings(['a','b','c'],records[:1],17301,100,2.)
    scores,games = elo._observations(records,23,100)
    assert games == 8 and (scores[:,0]==scores[:,1]).all()
    assert np.isfinite(elo._estimate(rates[:,:2],scores,games,2.)).all()


def test_fixed_scale_and_saturation():
    refs = np.array([[1000.,1200.]]*3)
    result = elo._estimate(refs,np.array([[0,0],[15,9],[24,24]]),24,2.)
    assert result[1] == pytest.approx(1100.)
    assert result[0] < 1000 and result[-1] > 1200 and np.isfinite(result).all()
    assert np.allclose(result+77,elo._estimate(refs+77,np.array([[0,0],[15,9],[24,24]]),24,2.))
    anchors = [dict(arm=k) for k in 'abcd']
    assert elo._neighbors(anchors,[500,1200,1000,1100],1110,2)==['d','b']
    assert elo._neighbors(anchors,[500,1200,1000,1100],1110,1,prefer_upper=True)==['b']


def test_isolation_and_digest(tmp_path):
    cfg = replace(load_profile(ROOT/'configs/baseline'),elo_ladder=str(tmp_path))
    body = dict(protocol=elo._protocol(cfg),seed=17301,pairs=48,
                anchors=[dict(arm='anchor0'),dict(arm='anchor1')])
    file = tmp_path/'ladder.json'
    file.write_bytes(cp.canonical(dict(id=elo._key(body),calibration=body)))
    assert elo.load_ladder(cfg)['id']==elo._key(body)
    for change in [dict(pool='classic6'),dict(deck='hog-cycle'),dict(eval_temperature='sharp'),
                   dict(exclude8=not cfg.exclude8),dict(elo_seed=17300)]:
        with pytest.raises(ValueError):
            elo.load_ladder(replace(cfg,**change))
    body['pairs'] = 12
    file.write_text(json.dumps(dict(id='wrong',calibration=body)))
    with pytest.raises(ValueError,match='mismatch'):
        elo.load_ladder(cfg)


def test_holdout_guard(monkeypatch):
    from crrlv2 import eval_suite
    cfg = load_profile(ROOT/'configs/baseline')
    monkeypatch.setattr(eval_suite,'HOLDOUT_SEEDS',(3201,4201))
    for field in ('elo_seed','eval_seed'):
        with pytest.raises(ValueError,match='holdout'):
            replace(cfg,**{field:3190})
    with pytest.raises(ValueError,match='holdout'):
        elo.calibrate(cfg,[],None,4200,2,True)


def test_training_axis_and_ladder_isolation(tmp_path,monkeypatch):
    from crrlv2 import plotting
    events = [dict(update=u,pool='fixed',global_elo=dict(ladder_id='same',rating=1000+u,
                   ci95=[970,1040])) for u in (1,3)]
    def write(name, rows):
        (tmp_path/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write('metrics.jsonl',[dict(update=i,wall_s=360*i) for i in (1,2,3)])
    write('eval_metrics.jsonl',events)
    training,_,_ = plotting._training_data(tmp_path)
    def check_plot(fig,folder,name):
        axis = fig.axes[0]
        assert name=='global_elo.png' and 'Training time' in axis.get_xlabel()
        np.testing.assert_allclose(axis.lines[0].get_xdata(orig=False),[.1,.6])
        return name
    monkeypatch.setattr(plotting,'_save',check_plot)
    assert plotting._global_elo(tmp_path,3,training)==['global_elo.png']
    events[-1]['global_elo']['ladder_id']='another'
    write('eval_metrics.jsonl',events)
    with pytest.raises(ValueError):
        plotting._global_elo(tmp_path,3,training)


def test_joint_ladder_excludes_self_and_pins_previous(tmp_path, monkeypatch):
    """Exercise real manifests, deck strata and caches with deterministic paired results."""
    from crrlv2.models import registry
    from crrlv2.publication import publish

    def fixture(entries, jobs, cfg, complete, stopping):
        for i, job in enumerate(jobs):
            if i%2 == 0:
                assert job['actors'] == jobs[i+1]['actors'][::-1]
                assert job['decks'] == jobs[i+1]['decks'] and job['seed'] == jobs[i+1]['seed']
            complete(job,dict(state_hash=job['seed'],tick=1550,winner=1,plays=[3,4],accepted_cards=[3,4],
                              stale_rejected=0,stale_by_seat=[0,0],same_slot=[0,0],stale_same_slot=[0,0]))
        assert sum(j['decks'][0]==j['decks'][1] for j in jobs)==len(jobs)//6

    monkeypatch.setattr(elo.autoelo,'play_pooled',fixture)
    ladder, run = tmp_path/'ladder',tmp_path/'run'
    cfg = replace(load_profile(ROOT/'configs/baseline_classic6'),elo_ladder=str(ladder),
                  elo_pairs=6,elo_bootstrap=20,elo_neighbors=2)
    snapshots = [publish(run/'elo'/'policies',registry.build(cfg.profile,seed=i),i) for i in range(3)]
    scale = elo.calibrate(cfg,snapshots[:2],ladder,17301,6)
    assert elo.load_ladder(cfg,verify_all=True)['id']==scale['id']
    with pytest.raises(FileExistsError):
        elo.calibrate(cfg,snapshots[:2],ladder,17301,6)
    one = elo.measure(cfg,run,snapshots[1],1,[],scale['id'])
    assert [o['name'] for o in one['opponents']]==['anchor0']
    rows = [dict(update=1,global_elo=one)]
    two = elo.measure(cfg,run,snapshots[2],2,rows,scale['id'])
    assert {o['name'] for o in two['opponents']}=={'previous','anchor0'}
    assert two['rating']==pytest.approx(1000)
    cached = elo.measure(cfg,run,snapshots[2],2,rows,scale['id'])
    assert cached['performance']['cache_hits']==2 and cached['performance']['simulated_games']==0
    (run/'elo/u000001/samples.json').write_text('[]')
    with pytest.raises(ValueError,match='preceding rating'):
        elo.measure(cfg,run,snapshots[2],2,rows,scale['id'])


def test_joint_fit_variable_budgets_shared_bootstrap_and_connectivity():
    from crrlv2.joint_elo import _fit

    edges = [dict(left='b',right='a',pair_scores=[0.,1.,.75,.75]),
             dict(left='c',right='b',pair_scores=[0.,1.,.75,.75]),
             dict(left='c',right='a',pair_scores=[.5,.25])]
    def fit(matches):
        return _fit('abc',matches,'a',seed=42,draws=80,prior=2.)

    rates = fit(edges)
    g = np.array([[0,8,4],[8,0,8],[4,8,0]])
    w = np.array([[0,3,2.5],[5,0,3],[1.5,5,0]])
    expected = elo.bradley_terry_elo(w,g,sparse=True)
    np.testing.assert_allclose([rates[k]['rating'] for k in 'abc'],expected-expected[0],atol=.001)
    assert rates['a']==dict(rating=0.,ci95=[0.,0.])
    assert rates==fit(edges)
    # Same opening index means the same resampling weight on both edges.
    chain = fit(edges[:2])
    np.testing.assert_allclose(chain['c']['ci95'],2*np.array(chain['b']['ci95']),atol=1e-6)
    with pytest.raises(ValueError,match='disconnected'):
        fit(edges[:1])
    with pytest.raises(ValueError,match='repeated'):
        fit(edges+edges[:1])


def test_joint_pair_schedule():
    from crrlv2.joint_elo import _schedule
    cfg = load_profile(ROOT/'configs/baseline')
    nodes = [dict(update=u,sha256=str(u)) for u in range(0,401,50)]
    def schedule(i):
        return [(p['update'],n) for _,p,n in _schedule(cfg,nodes[:i],[],nodes[i],[])]
    assert schedule(1)==[(0,48)]
    assert schedule(2)==[(50,36),(0,12)]
    assert schedule(3)==[(100,24),(50,12),(0,12)]
    assert schedule(8)==[(350,24),(300,12),(200,12)]
    nodes[6]['sha256']=nodes[7]['sha256']
    assert schedule(8)==[(350,24),(250,12),(200,12)]


@pytest.fixture
def joint_run(tmp_path,monkeypatch):
    from crrlv2.models import registry
    from crrlv2.publication import publish
    cfg = replace(load_profile(ROOT/'configs/baseline_classic6'),elo_ladder='joint',
                  elo_pairs=6,elo_skip_pairs=3,elo_bootstrap=40,elo_reference_every=2,probe_games=4)
    calls = []
    def play(entries,jobs,settings,complete,stopping):
        calls.append(len(jobs))
        for i,j in enumerate(jobs):
            if i%2==0:
                assert jobs[i+1]['decks']==j['decks'] and jobs[i+1]['actors']==j['actors'][::-1]
            winner = 1 if entries[j['actors'][0]]['update']==1 else -1
            complete(j,dict(state_hash=j['seed'],tick=1350,winner=winner,plays=[3,4],accepted_cards=[3,4],
                            stale_rejected=0,stale_by_seat=[0,0],same_slot=[0,0],stale_same_slot=[0,0]))
    monkeypatch.setattr(elo.autoelo,'play_pooled',play)
    def make(name,seed,n):
        directory = tmp_path/name/'elo'/'policies'
        return [publish(directory,registry.build('rs_3m_gru',seed=seed+i),i) for i in range(n+1)]
    return cfg,make,calls,play


def test_joint_retry_pending_edges_and_immutable_matches(tmp_path,monkeypatch,joint_run):
    cfg,make,calls,play = joint_run
    run = tmp_path/'a'
    paths = make('a',5,3)
    identity = elo.joint_fingerprint(cfg)
    rows = [dict(update=i,actor_sha256=cp.digest(paths[i])) for i in (1,2,3)]
    def rate(i):
        return elo.measure(cfg,run,paths[i],i,rows[:i],identity)
    first = rows[0]['global_elo'] = rate(1)
    assert first['pairs']==12 and calls==[24]
    assert first['timeline'][0]['rating']==0. and first['rating']>0.
    raw = run/'elo/u000001/cache_v2'/first['opponents'][0]['cache']
    before = raw.read_bytes()
    committed = (run/'elo/joint.json').read_bytes()
    def interrupt(entries,jobs,*args):
        play(entries,[j for j in jobs if j['task']==jobs[0]['task']],*args)
        raise RuntimeError('lost after one edge')
    monkeypatch.setattr(elo.autoelo,'play_pooled',interrupt)
    with pytest.raises(RuntimeError,match='lost after'):
        rate(2)
    assert (run/'elo/joint.json').read_bytes()==committed
    monkeypatch.setattr(elo.autoelo,'play_pooled',play)
    latest = rows[2]['global_elo'] = rate(3)
    assert calls==[24,18,6,24]
    assert latest['performance']['cache_hits']==1
    assert latest['performance']['simulated_games']==30
    assert latest['edges']==6 and len(latest['timeline'])==4
    assert latest['timeline'][1]['rating']!=first['rating'] and raw.read_bytes()==before
    assert latest['timeline'][0]['rating']==0. and latest['timeline'][0]['ci95']==[0.,0.]
    retry = rate(3)
    assert retry['joint_sha256']==latest['joint_sha256']
    assert retry['performance']['simulated_games']==0 and retry['performance']['cache_hits']==3
    raw.write_bytes(before+b' ')
    with pytest.raises(ValueError,match='digest'):
        rate(3)


def test_joint_reference_origin_and_isolation(tmp_path,joint_run):
    cfg,make,calls,_ = joint_run
    a,b = make('a',20,2),make('b',30,2)
    first = elo.measure(cfg,tmp_path/'a',a[1],1,[],elo.joint_fingerprint(cfg))
    cross = replace(cfg,elo_reference=str(tmp_path/'a'))
    with pytest.raises(ValueError,match='protocol'):
        elo.joint_fingerprint(replace(cross,pool='fixed'))
    identity = elo.joint_fingerprint(cross)
    current = elo.measure(cross,tmp_path/'b',b[1],1,[],identity)
    assert first['ladder_id']==current['ladder_id'] and current['origin']==cp.digest(a[0])
    assert current['reference_timeline'][0]['rating']==0.
    assert {p['sha256'] for p in current['opponents']}=={cp.digest(a[0]),cp.digest(b[0])}
    again = elo.measure(cross,tmp_path/'b',b[2],2,[],identity)
    assert calls==[24]*3 and again['pairs']==12
    assert [(r['name'],r['pairs']) for r in again['opponents']]==[('local',6),('local',3),('reference',3)]
    # A valid appended source graph still changes the reference pinned at startup.
    elo.measure(cfg,tmp_path/'a',a[2],2,[],elo.joint_fingerprint(cfg))
    with pytest.raises(ValueError,match='reference changed'):
        elo.measure(cross,tmp_path/'b',b[2],2,[],identity)
    with a[0].open('ab') as stream:
        stream.write(b'x')
    with pytest.raises(ValueError,match='digest'):
        elo.joint_fingerprint(cross)



def test_joint_no_self_games_or_seed_overlap(tmp_path,joint_run):
    from crrlv2.models import registry
    from crrlv2.publication import publish

    cfg,make,calls,_ = joint_run
    run = tmp_path/'repeated'
    initial = make('repeated',12,0)[0]
    repeated = publish(initial.parent,registry.build(cfg.profile,seed=12),1)
    result = elo.measure(cfg,run,repeated,1,[],elo.joint_fingerprint(cfg))
    assert result['rating']==0. and result['ci95']==[0.,0.] and not calls
    assert not result['opponents'] and result['edges']==0
    for seed in (cfg.eval_seed,cfg.probe_seed,cfg.elo_seed,cfg.elo_seed+cfg.elo_pairs+1):
        with pytest.raises(ValueError,match='overlap'):
            elo.calibrate(cfg,[],tmp_path,seed-1,2,True)
    with pytest.raises(ValueError,match='[Oo]verlap'):
        replace(cfg,elo_seed=cfg.eval_seed-cfg.elo_pairs)
