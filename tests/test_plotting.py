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

from crrlv2 import plotting as plots
from crrlv2.env.decks import fixed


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
           dict(update=2, wall_s=4, learn=dict(ppg_attempted=True, ppg_kl_heads=[.01, .02]),
                actions=dict(play_by_mana={'lt5':[.4, 10], '5_7':[0., 0]},
                             play_by_cost={'1_2':1, '3_4':3}, full=0, full_wait_rate=0.),
                collector=dict(learner_drop=25, learners=500)))
    with path.open('ab') as f:
        f.write(b'{"update":3')
    data, latest, elapsed = plots._training_data(folder)
    assert latest['update'] == 2 and elapsed == 9
    assert '5_7' not in data and 'full_wait_rate' not in data
    for key, value in [('lt5', .4), ('1_2', .25), ('3_4', .75), ('drop', .05), ('kl.1', .02)]:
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


def test_offline_redraw(folder):
    _write(folder/'metrics.jsonl', dict(update=1, learn={'ppo':{'loss':.165}}))
    _write(folder/'eval_metrics.jsonl', dict(update=1, pairs=24, wins=0, score=0, pair_scores=[0]*24))
    first = _pngs(plots.plot_run(folder))
    assert set(first) == {'training.png', 'health.png', 'evaluation.png'}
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
            for arm,gpu,hours in [('a0_full','5090',3),('a1_no_oracle','5080',5)]]
    plots.plot_autoelo(folder,dict(timeline=rows))
    assert any('Elo by update' in s and '29.5M frames @ u300' in s for s in panels)
    right = panels['Elo by training time (h)']
    assert 'a0_full [5090]' in right[0] and 'a1_no_oracle [5080]' in right[1]
