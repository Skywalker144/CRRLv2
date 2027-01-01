"""Offline dashboard checks. No trainer, weights, simulator sessions or CUDA calls."""
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib import rc_context
import numpy as np
from PIL import Image
import pytest

from crrl import plotting as plots
from crrl.env.decks import fixed


@pytest.fixture
def folder():
    base = plots.ROOT/'data/tmp'
    base.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=base) as tmp:
        yield Path(tmp)


def _write(path, *rows):
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))


def _pngs(paths):
    result = {}
    for name in paths:
        path = Path(name)
        with Image.open(path) as image:
            assert image.format == 'PNG'
            # PNG stores an integer number of pixels per metre in pHYs.
            expected = round(150 / .0254) * .0254
            assert image.info['dpi'] == pytest.approx((expected, expected))
            assert image.getpixel((0, 0))[:3] == (30, 33, 39)
            image.load()
        result[path.name] = sha256(path.read_bytes()).hexdigest()
    return result


def test_sparse_metrics_and_unfinished_append(folder):
    path = folder/'metrics.jsonl'
    _write(path, dict(update=1, wall_s=5, learn=dict(ppg_attempted=False, ppg_kl_heads=[0, 0])),
           dict(update=2, wall_s=4, learn=dict(ppg_attempted=True, ppg_kl_heads=[.01, .02],
                                              ppo=dict(deck_recall=.25,cycle_accuracy=.5,elixir_mae=2.3)),
                actions=dict(play_by_mana={'lt5':[.4, 10], '5_7':[0., 0]},
                             play_by_cost={'1_2':1, '3_4':3}, full=0, full_wait_rate=0.),
                collector=dict(learners=500)))
    with path.open('ab') as f:
        f.write(b'{"update":3')
    data, latest, elapsed = plots._training_data(folder)
    assert latest['update'] == 2 and elapsed == 9
    assert '5_7' not in data and 'full_wait_rate' not in data
    for key, value in [('lt5', .4), ('1_2', .25), ('3_4', .75), ('ppo.deck_recall',.25),
                       ('ppo.cycle_accuracy',.5), ('ppo.elixir_mae',2.3), ('kl.1', .02)]:
        np.testing.assert_allclose(plots._xy(data, key), [[2], [value]])


def test_markerless_trend_and_extrema():
    with rc_context(plots.STYLE):
        fig, (ax,) = plots._canvas(1, 1, 'Title', 'Status', 5, 4)
        for n in (1, 2, 11, 12):
            x = np.arange(n)
            line = plots._trend(ax, x, x, 'Loss', plots.COLORS[0])
            assert line.get_label() == f'Loss  {n-1}'
        assert all(line.get_marker() == 'None' for line in ax.lines)
        assert len(ax.lines) == 5
        raw, smooth = ax.lines[-2:]
        assert (raw.get_alpha(), raw.get_linewidth(), smooth.get_linewidth()) == (.22, .9, 1.9)
        assert smooth.get_ydata()[-1] == 9
        fig.clear()
    x = np.arange(60000)
    y = np.zeros_like(x)
    y[32761:32763] = [-1, 9]
    reduced, values = plots._envelope(x, y)
    assert len(reduced) < 4000 and (reduced[0], reduced[-1]) == (0, len(x)-1)
    assert (min(values), max(values)) == (-1, 9)


def test_dashboard_counts_and_missing_samples(folder):
    _write(folder/'metrics.jsonl',
           dict(update=3, league=dict(expired_pairs=10, expired_age_pairs=6, expired_overflow_pairs=4,
                                     fault_pairs=2, normal_pairs=0, normal_score=0),
                actions=dict(free=0, play_rate=0, unit_plays=0, unit_top4_tile_share=0),
                learn=dict(rollback=dict(ppo=1), ppg_attempted=False, ppg_steps=0)),
           dict(update=4, league=dict(expired_pairs=13, expired_age_pairs=8, expired_overflow_pairs=5,
                                     fault_pairs=2, normal_pairs=1, normal_score=0),
                collector=dict(stale_rejected=3), targets=dict(engine_steps=100),
                learn=dict(rollback=dict(ppo=1), ppg_attempted=True, ppg_steps=8,
                           card_uniform_kl_weight=.002,ppo=dict(weighted_card_uniform_kl=.015))))
    data, _, _ = plots._training_data(folder)
    assert 'play_rate' not in data and 'unit_top4_tile_share' not in data
    for key, value in [('expired_pairs', 3), ('fault_pairs', 0), ('normal_score', 0),
                       ('expired_age_pairs', 2), ('expired_overflow_pairs', 1),
                       ('card_uniform_kl_weight', .002), ('ppo.weighted_card_uniform_kl', .015),
                       ('ppg_steps', 8), ('stale_rate', .015)]:
        np.testing.assert_allclose(plots._xy(data, key), [[4], [value]])
    np.testing.assert_allclose(plots._xy(data, 'rollback.ppo'), [[3, 4], [1, 2]])


def test_elo_scheduled_points_and_confidence_band(folder, monkeypatch):
    (folder/'config.json').write_text(json.dumps(dict(config=dict(eval_every=50))))
    events = [dict(update=u, pool='fixed', global_elo=dict(
        ladder_id='same', rating=1000+u, ci95=[950+u, 1060+u])) for u in (25, 50, 75, 100, 121)]
    path = folder/'eval_metrics.jsonl'
    _write(path, *events)
    original = path.read_bytes()

    def check_plot(fig, folder, name):
        axis = fig.axes[0]
        np.testing.assert_allclose(axis.lines[0].get_xdata(), [50, 100])
        np.testing.assert_allclose(axis.lines[0].get_ydata(), [1050, 1100])
        band, = axis.collections
        vertices = band.get_paths()[0].vertices
        assert set(map(tuple, vertices)) == {(50, 1000), (50, 1110), (100, 1050), (100, 1160)}
        fig.clear()
        return name

    monkeypatch.setattr(plots, '_save', check_plot)
    assert plots._global_elo(folder, 25) == []
    for last in (100, 121):
        assert plots._global_elo(folder, last) == ['global_elo.png']
    assert path.read_bytes() == original
    events[-1]['global_elo']['ladder_id'] = 'another'
    _write(path, *events)
    with pytest.raises(ValueError):
        plots._global_elo(folder, 121)


def test_paired_seats_tempo_and_intervals(folder):
    decks = [fixed('hog-cycle').card_ids, fixed('log-bait').card_ids]
    games = [dict(blue=0, red=1, winner=1, tick=3600, decks=decks, plays=[8, 5]),
             dict(blue=1, red=0, winner=1, tick=2400, decks=decks, plays=[9, 4])]
    rates, counts = plots._matchups(games)
    assert counts.sum() == 2 and np.isnan(rates[0, 0])
    assert rates[0, 1] == 1 and rates[1, 0] == 0
    _write(folder/'eval_metrics.jsonl', dict(update=10, pairs=24, score=.5, wins=12, results=games*24),
           dict(update=20, score=1))
    data, latest = plots._evaluation_data(folder, 10)
    assert latest['update'] == 10
    radius = math.sqrt(math.log(40)/48)
    for name, expected in [('duration', 150), ('own', 6), ('enemy', 7), ('rate', .25),
                           ('low', .5-radius), ('high', .5+radius)]:
        assert plots._xy(data, name)[1, 0] == pytest.approx(expected)


def test_adaptive_diagnostics(folder):
    cfg = dict(ppo_kl_target=.0015, ppo_kl_tolerance=.2, pfsp_min_frac=.1, pfsp_max_frac=.5)
    (folder/'config.json').write_text(json.dumps(dict(config=cfg)))
    _write(folder/'metrics.jsonl', dict(update=600, learn=dict(
        ppo=dict(clip_fraction=.02, wait_clip_fraction=.01, card_clip_fraction=.06, tile_clip_fraction=.05,
                 emagnet_kl=.02, slow_emagnet_kl=.5, old_policy_kl=.001, weighted_old_policy_kl=.00025),
        regularization_grad=dict(fast=dict(norm=.4, cosine=-.4, ratio=.03)),
        target_kl=dict(target=.0015, beta=.25, next_beta=.3125, window_median=.003, final_kl=.002)),
        league=dict(adaptive_pfsp=dict(target=.19, fraction=.2, pairs=120, score=.71,
                    modes=dict(hard=dict(score=.55,pairs=60)),expected_hard_score=.53),
                    new_versions={'0':1,'200':1,'550':2}, pfsp_opponents={'550':dict(score=.61,mass=7)}),
        collector=dict(history_fraction=.21, history_learner_fraction=.117)))
    data, _, _ = plots._training_data(folder)
    for key, val in [('control.beta',.25),('control.window_median',.003),('reg.fast.cosine',-.4),
                     ('ppo.tile_clip_fraction',.05),('pfsp.hard.score',.55),('pfsp.age0',.5),
                     ('pfsp.age1',.25),('pfsp.age2',.25),('history_learner_fraction',.117)]:
        np.testing.assert_allclose(plots._xy(data,key), [[600],[val]])
    assert {'regularization.png', 'pfsp.png', 'optimization.png'} <= _pngs(plots.plot_run(folder)).keys()


def test_offline_redraw(folder):
    _write(folder/'metrics.jsonl', dict(update=1, learn={'ppo':{'loss':.165}}))
    _write(folder/'eval_metrics.jsonl', dict(update=1, pairs=24, wins=0, score=0, pair_scores=[0]*24))
    first = _pngs(plots.plot_run(folder))
    assert set(first) == {'overview.png', 'strength.png', 'behavior.png', 'value.png', 'belief.png',
                          'optimization.png', 'performance.png'}
    assert _pngs(plots.plot_run(folder)) == first


def test_autoelo_plots(folder):
    result = dict(timeline=[dict(arm=name, update=i, elapsed=i*40, elo=1000+i*delta)
                            for name, delta in [('a', 25), ('b', -25)] for i in range(2)],
                  final=dict(labels=['a@1', 'b@1'], win_rates=[[.5, .75], [.25, .5]],
                             nash=dict(weights=[1., 0.]), prd=dict(weights=[.8, .2])))
    assert set(_pngs(plots.plot_autoelo(folder, result))) == {'elo.png', 'population.png'}


def test_autoelo_sample_and_hardware_axes(folder,monkeypatch):
    panels = {}
    heading = plots._heading
    def read(ax,title,handles=(),**kw):
        panels[title] = [h.get_label() for h in handles]
        heading(ax,title,handles,**kw)
    monkeypatch.setattr(plots,'_heading',read)
    rows = [dict(arm=arm,update=300,elapsed=hours*3600,frames=29491200,elo=1000,gpu=gpu)
            for arm,gpu,hours in [('a0_full','5090',3),('a1_no_cycle','5080',5)]]
    plots.plot_autoelo(folder,dict(timeline=rows))
    assert any('Elo by update' in s and '29.5M frames @ u300' in s for s in panels)
    right = panels['Elo by training time (h)']
    assert 'a0_full [5090]' in right[0] and 'a1_no_cycle [5080]' in right[1]


def test_joint_chart_uses_one_fit_and_same_clock_for_both_runs(folder,monkeypatch):
    ref = folder/'ref'
    (ref/'elo').mkdir(parents=True)
    (folder/'config.json').write_text(json.dumps(dict(eval_every=2,elo_reference=str(ref))))
    (ref/'config.json').write_text(json.dumps(dict(eval_every=1)))
    def point(u,r):
        return dict(update=u, rating=r, ci95=[r-5,r+5],sha256=str(u))
    external = [point(0,0),point(1,13)]
    (ref/'elo/joint.json').write_text(json.dumps(dict(ladder_id='x',snapshots=external)))
    _write(ref/'metrics.jsonl',dict(update=1,wall_s=3600,equivalent_5090_factor=.6))
    _write(folder/'metrics.jsonl',*[dict(update=i,wall_s=360,equivalent_5090_factor=1.) for i in (1,2,3)])
    _write(folder/'eval_metrics.jsonl',
           dict(update=2,pool='fixed',global_elo=dict(ladder_id='x',timeline=[point(0,0),point(2,5)])),
           dict(update=3,pool='fixed',global_elo=dict(ladder_id='x',reference_timeline=external,
                timeline=[point(0,0),point(2,17),point(3,20)])))
    def check(fig,folder,name):
        axis = fig.axes[0]
        assert '5090' in axis.get_xlabel() and len(axis.collections)==2
        np.testing.assert_allclose(axis.lines[0].get_xdata(),[0,.2])
        np.testing.assert_allclose(axis.lines[0].get_ydata(),[0,17])
        np.testing.assert_allclose(axis.lines[1].get_xdata(),[0,.6])
        np.testing.assert_allclose(axis.lines[1].get_ydata(),[0,13])
        fig.clear()
        return name
    monkeypatch.setattr(plots,'_save',check)
    data,_,_ = plots._training_data(folder)
    assert plots._global_elo(folder,3,data)


def test_training_overview_new_and_old_data(folder):
    actions = dict(free=200, forced_wait=40, play_by_mana={'ge95':[.7,60],'0_2':[0.,0]},
                   spell_coverage=dict(sampled=10,candidates=14,empty=1,tower=2,unit=3,both=4),
                   card_counts=dict(Fireball=dict(accepted=2,attempts=4,legal=12),
                                    Poison=dict(accepted=0,attempts=1,legal=8),
                                    Log=dict(accepted=1,attempts=3,legal=30),
                                    GoblinBarrel=dict(accepted=0,attempts=0,legal=0),
                                    Archer=dict(accepted=20,attempts=22,legal=30)))
    _write(folder/'metrics.jsonl',
           dict(update=1,actions=dict(play_by_mana={'lt5':[.3,12]})),
           dict(update=2,actions=actions,league=dict(deck_wr={'xbow':.6},arch_gap=.15,
                recent2_completed_share=.8,old_completed_share=.2),
                learn=dict(ppo=dict(dynamics_gain_6=.4,dynamics_gain_8=.2,dyn_count_8=4))))
    train,latest,_ = plots._training_data(folder)
    for key, value in [('casts.heavy',2),('casts.utility',1),('casts.summon',0),
                       ('attempt.heavy',.25),('spell_legal.Fireball',1/3),('cover.both',.4),
                       ('deck.xbow',.6),('recent2_completed_share',.8),('ppo.dynamics_gain_8',.2)]:
        np.testing.assert_allclose(plots._xy(train,key), [[2],[value]])
    assert 'attempt.summon' not in train and '0_2' not in train
    with rc_context(plots.STYLE):
        fig = plots._overview(folder,train,latest,{},'Status',{},None)
        assert len(fig.axes) >= 12
        mana = fig.axes[4]
        assert len(mana.lines)==1 and '9.5' in mana.lines[0].get_label()
        assert '10/14' in fig.axes[9].get_title(loc='left')
        fig.clear()
        fig = plots._behavior(train,latest,'Status')
        assert not any('Accepted / legal' in ax.get_title(loc='left') for ax in fig.axes)
        fig.clear()


def test_offline_fit_only_uses_matching_policies_and_pinned_plan(folder):
    policies = folder/'policies'
    policies.mkdir()
    path = policies/'actor_u000004.npz'
    path.write_bytes(b'fixture')
    plan = folder/'plan.json'
    plan.write_text(json.dumps(dict(entries={'Y4': dict(update=4,sha256=plots.digest(path))})))
    joint = folder/'joint.json'
    joint.write_text(json.dumps(dict(complete=True,plans=[dict(path=str(plan),sha256=plots.digest(plan))],
        curves=[dict(id='Y',name='Y4',update=4,eq_h=1.3)],ratings={'Y4':dict(rating=101,ci95=[10,201])})))
    assert plots._joint_points(folder,joint,4)==[(4,1.3,101,10,201)]
    with pytest.raises(ValueError,match='one matching run'):
        plots._joint_points(folder,joint,3)
    path.write_bytes(b'same filename, different policy')
    with pytest.raises(ValueError,match='one matching run'):
        plots._joint_points(folder,joint,4)
    plan.write_bytes(b'{}')
    with pytest.raises(ValueError,match='plan changed'):
        plots._joint_points(folder,joint,4)


def test_group_redraw_uses_separate_directories(folder,monkeypatch):
    for name in ('first','second'):
        run = folder/'runs'/name
        run.mkdir(parents=True)
        _write(run/'metrics.jsonl',dict(update=1))
    (folder/'runs'/'pending').mkdir()
    def save(fig,output,name):
        fig.clear()
        return output/'plots'/name
    monkeypatch.setattr(plots,'_save',save)
    outputs = plots.plot_run(folder,output_dir=folder/'views')
    assert {p.parent.parent for p in outputs} == {folder/'views'/'runs'/a for a in ('first','second')}
    assert not list((folder/'runs').rglob('*.png'))
