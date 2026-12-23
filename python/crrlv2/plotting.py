"""Headless One Dark dashboards from committed JSONL rows and AutoElo reports."""
from array import array
from collections import defaultdict
from io import BytesIO
import json
import math
from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
import numpy as np

from sim.crsim_vecenv_v2 import TICKS_PER_SEC
from .env.decks import CLASSIC6, fixed
from .env.schema import ROOT
from .training.checkpoint import atomic

CANVAS = '#1e2127'
BACKGROUND = '#282c34'
FOREGROUND = '#abb2bf'
TITLE = '#c8ccd4'
BORDER = '#454c5a'
GRID = '#3b4250'
REFERENCE = '#768398'
LEGEND_BG = '#21252b'
COLORS = ('#61afef', '#98c379', '#e5c07b', '#e06c75', '#c678dd', '#56b6c2', '#d19a66', '#a3a9f5')
STYLE = {
    'figure.facecolor': CANVAS, 'savefig.facecolor': CANVAS, 'axes.facecolor': BACKGROUND,
    'font.family': 'DejaVu Sans', 'font.size': 9.5, 'text.color': FOREGROUND,
    'axes.titlecolor': TITLE, 'axes.labelcolor': FOREGROUND, 'axes.edgecolor': BORDER,
    'axes.unicode_minus': False, 'axes.grid': True, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.formatter.useoffset': False,
    'xtick.color': FOREGROUND, 'ytick.color': FOREGROUND, 'grid.color': GRID, 'grid.alpha': .65,
    'legend.facecolor': LEGEND_BG, 'legend.edgecolor': BORDER, 'legend.labelcolor': FOREGROUND,
    'lines.marker': 'None',
}
MANA = {'lt5': '< 5', '5_7': '5–7', '7_9': '7–9', '9_965': '9–9.65', 'ge965': '≥ 9.65'}
COST = {'1_2': '1–2', '3_4': '3–4', '5_6': '5–6', '7p': '7+'}
DECK_LABELS = {'hog-cycle': '2.6 Hog', 'log-bait': 'Log Bait', 'xbow': 'X-Bow',
               'pekka-bridge': 'PEKKA', 'golem-night-witch': 'Golem NW', 'lava-balloon': 'LavaLoon'}


def _canvas(rows, cols, title, status, width, height):
    fig = Figure(figsize=(cols*width, rows*height + .85), dpi=150, layout='constrained')
    FigureCanvasAgg(fig)
    header, body = fig.subfigures(2, 1, height_ratios=(.82, rows*height))
    header.text(.5, .68, title, ha='center', va='center', fontsize=17, color=TITLE, weight='bold')
    header.text(.5, .22, status, ha='center', va='center', fontsize=10)
    axes = body.subplots(rows, cols, squeeze=False).ravel()
    for ax in axes:
        ax.tick_params(labelsize=8.5, length=3)
        ax.margins(x=.025, y=.09)
    return fig, axes


def _save(fig, folder, name):
    path = folder/'plots'/name
    try:
        with BytesIO() as buf:
            fig.savefig(buf, format='png', dpi=150)
            atomic(path, buf.getvalue())
    finally:
        fig.clear()
    return str(path)


def _rows(path):
    if path.is_file():
        with path.open('rb') as stream:
            for line in stream:
                # A writer can be midway through appending the last update.
                if line.endswith(b'\n') and line.strip():
                    yield json.loads(line)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _append(data, key, x, y):
    if _number(y) and _number(x):
        data[key].extend((x, y))


def _xy(data, key):
    return np.frombuffer(data[key], dtype=np.float64).reshape(-1, 2).T


def _envelope(x, y):
    """Bound Agg path sizes on long histories, retaining extrema and both endpoints."""
    if len(x) <= 4000:
        return x, y
    stride = math.ceil(len(x)/1900)
    blocks = y[:len(y)//stride*stride].reshape(-1, stride)
    starts = np.arange(len(blocks))*stride
    idx = np.unique(np.r_[0, len(y)-1, starts+blocks.argmin(1), starts+blocks.argmax(1),
                          np.arange(blocks.size, len(y))])
    return x[idx], y[idx]


def _trend(ax, x, y, label, color, fmt='.3g', style='-'):
    text = f'{label}  {y[-1]:{fmt}}'
    if len(y) >= 12:
        ax.plot(*_envelope(x, y), color=color, alpha=.22, lw=.9, marker='None')
        span = min(101, max(5, round(len(y)*.06)))
        end = np.arange(1, len(y)+1)
        start = np.maximum(end-span, 0)
        sums = np.r_[0., np.cumsum(y-y[0], dtype=np.float64)]
        y = y[0] + (sums[end]-sums[start])/(end-start)
    single = len(y) == 1
    if single:
        # A short horizontal stroke keeps a lone observation visible without a marker.
        x, y = x[0]+np.array([-.35, .35]), np.repeat(y, 2)
    return ax.plot(*_envelope(x, y), color=color, lw=1.2 if single else 1.9,
                   label=text, ls=style, marker='None')[0]


def _heading(ax, title, handles=(), columns=2, *, aligned=False):
    # Keep the legend in a separate strip above the data, including on dual-axis charts.
    pad = 7
    if handles:
        n = min(columns, len(handles))
        rows = math.ceil(len(handles)/n)
        # Give a one-line legend the same height as its two-line neighbours.
        spacious = aligned and rows == 1
        ax.legend(handles=handles, ncols=n, fontsize=8, loc='lower left', mode='expand',
                  bbox_to_anchor=(0, 1.025, 1, 0), framealpha=1, fancybox=False,
                  borderpad=1.14 if spacious else .4,
                  borderaxespad=0, columnspacing=.8, handlelength=1.55, handletextpad=.55)
        pad += 7 + 12*(2 if spacious else rows)
    ax.set_title(title, loc='left', fontsize=11, weight='semibold', y=1., pad=pad)


def _reference(ax, levels):
    for level in levels:
        ax.axhline(level, color=REFERENCE, lw=1, ls='--', zorder=1)


def _axis(ax, fmt):
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=fmt == ',.0f', min_n_ticks=2))
    if fmt.endswith('%'):
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
    elif fmt.endswith('e'):
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.1e}'))
    elif fmt == ',.0f':
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))


def _panel(ax, title, data, left, *, right=(), fmt='.3g', rfmt='.3g', refs=(), rrefs=(),
           columns=2, xlabel='Update', styles=(), aligned=False):
    """Keys on the right axis have a right arrow in the shared legend."""
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=xlabel == 'Update', min_n_ticks=1))
    handles = []
    second = None
    for is_right, keys, spec in ((False, left, fmt), (True, right, rfmt)):
        if not keys:
            continue
        offset = len(left) if is_right else 0
        target = ax
        if is_right:
            if not any(data.get(k) for k, _ in right):
                continue
            second = target = ax.twinx()
            second.grid(False)
            second.tick_params(axis='y', labelsize=8.5, colors=COLORS[offset % len(COLORS)])
            second.margins(y=.09)
        _axis(target, spec)
        _reference(target, rrefs if is_right else refs)
        for i, (key, name) in enumerate(keys, offset):
            if data.get(key):
                label = ('→ ' if is_right else '') + name
                style = styles[i % len(styles)] if styles else '-'
                handles.append(_trend(target, *_xy(data, key), label, COLORS[i % len(COLORS)], spec, style))
        if spec == ',.0f' and target.has_data():
            lo, hi = target.dataLim.intervaly
            if hi-lo < 1:
                target.set_ylim(max(-.05, lo-1), hi+1.05)
                target.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    _heading(ax, title, handles, columns, aligned=aligned)
    if not handles:
        ax.text(.5, .5, 'Awaiting data', ha='center', va='center', color=REFERENCE,
                transform=ax.transAxes, bbox=dict(facecolor=BACKGROUND, edgecolor='none'))
    return second


def _training_data(folder):
    # Sparse numeric pairs only. Neither decoded rows nor the training state are retained.
    data = defaultdict(lambda: array('d'))
    elapsed = 0.
    latest = {}
    for row in _rows(folder/'metrics.jsonl'):
        u = row.get('update')
        if not _number(u):
            continue
        latest = row
        learn = row.get('learn') or {}
        actions = row.get('actions') or {}
        collector = row.get('collector') or {}
        if _number(row.get('wall_s')):
            elapsed += row['wall_s']

        def group(values, keys, prefix=''):
            for key in keys.split():
                _append(data, prefix+key, u, values.get(key))

        group(row, 'wall_s rollout_s target_s learner_sps total_sps peak_allocated_gib peak_reserved_gib')
        group(learn, 'lr beta_prior beta_tile actor_steps ppg_steps ppo_s ppg_s critic_s')
        group(learn.get('ppo') or {}, 'loss pg prior value actor_val_ev h_gate h_opt h_tile h_chosen '
              'tile_entropy leak z grad_norm', 'ppo.')
        group(learn.get('critic') or {}, 'loss long short wdl online_ev grad_norm online_long '
              'replay_long online_wdl replay_wdl', 'critic.')
        group(learn.get('rollback') or {}, 'ppo ppg critic nonfinite', 'rollback.')
        for i, v in enumerate(learn.get('k3_max') or []):
            _append(data, f'k3.{i}', u, v)
        probe = [v for v in learn.get('mb0_k3') or [] if _number(v)]
        if probe:
            _append(data, 'mb0', u, max(probe))
        if learn.get('ppg_attempted', True):
            group(learn.get('ppg') or {}, 'loss hand elixir delta spatial long wdl kd grad_norm', 'ppg.')
            for i, v in enumerate(learn.get('ppg_kl_heads') or []):
                _append(data, f'kl.{i}', u, v)
        group(row.get('league') or {}, 'normal_score sharp_score arch_gap pool_size max_fifo_len '
              'oldest_pair_age expired_pairs fault_pairs')
        group(row.get('targets') or {}, 'replay_size replay_samples replay_inserted')
        group(collector, 'leak_rate frozen_drop faults refused')
        if _number(collector.get('learners')) and collector['learners'] > 0 and _number(collector.get('learner_drop')):
            _append(data, 'drop', u, collector['learner_drop']/collector['learners'])
        group(actions, 'play_rate unit_top4_tile_share unit_unique_tiles')
        if actions.get('full') != 0:
            group(actions, 'full_wait_rate')
        if actions.get('mixed_plays') != 0:
            group(actions, 'spell_share_mixed')
        for bucket, sample in (actions.get('play_by_mana') or {}).items():
            if isinstance(sample, list) and len(sample) == 2 and sample[1]:
                _append(data, bucket, u, sample[0])
        costs = actions.get('play_by_cost') or {}
        total = sum(v for v in costs.values() if _number(v))
        if total > 0:
            for bucket in COST:
                if _number(costs.get(bucket)):
                    _append(data, bucket, u, costs[bucket]/total)
    if not latest:
        raise ValueError('No completed training rows')
    return data, latest, elapsed


def _status(row, elapsed):
    def show(x, fmt):
        return format(x, fmt) if _number(x) else '—'

    return '   ·   '.join((
        f"Update {row['update']:,}", f'Elapsed {elapsed/3600:.2f} h',
        f"Frames {show(row.get('frames'), ',.0f')}", f"Profile {row.get('profile') or '—'}",
        f"Pool {(row.get('collector') or {}).get('pool') or '—'}",
        f"LR {show((row.get('learn') or {}).get('lr'), '.2e')}",
        f"Learner {show(row.get('learner_sps'), ',.0f')} sps",
        f"Peak VRAM {show(row.get('peak_reserved_gib'), '.2f')} GiB"))


def _training(data, status):
    fig, axes = _canvas(3, 4, 'CRRLv2   ·   Training Diagnostics', status, 5.05, 3.7)

    def panel(i, title, left, **options):
        return _panel(axes[i], title, data, left, aligned=True, **options)

    panel(0, 'PPO Losses', [('ppo.loss', 'PPO Loss'), ('ppo.pg', 'PG'), ('ppo.prior', 'Prior')],
          right=[('ppo.value', 'Value')])
    ev = panel(1, 'Critic Losses & Explained Variance',
               [('critic.loss', 'Loss'), ('critic.long', 'Long'), ('critic.short', 'Short'), ('critic.wdl', 'WDL')],
               right=[('critic.online_ev', 'Critic EV'), ('ppo.actor_val_ev', 'Actor EV')], columns=3)
    # Preserve large negative opening EVs without flattening all later values near one.
    if ev is not None and ev.get_ylim()[0] < -3:
        ev.set_yscale('symlog', linthresh=1)
        ev.set_yticks([x for x in (-100, -10, -1, 0, .5, 1) if ev.get_ylim()[0] <= x <= ev.get_ylim()[1]])
        ev.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
    panel(2, 'PPG World-Model & Auxiliary Losses',
          [('ppg.loss', 'Loss'), ('ppg.hand', 'Hand'), ('ppg.elixir', 'Elixir'), ('ppg.delta', 'Delta'),
           ('ppg.spatial', 'Spatial'), ('ppg.long', 'Long'), ('ppg.wdl', 'WDL')], columns=4)
    panel(3, 'PPO Candidate Max k3 KL   ·   0.025 / 0.090',
          [('k3.0', 'Joint'), ('k3.1', 'Action'), ('k3.2', 'Tile'), ('mb0', 'MB0 max')], refs=(.025, .090))
    panel(4, 'Policy Entropies',
          [('ppo.h_gate', 'Gate'), ('ppo.h_opt', 'Option'), ('ppo.h_tile', 'Tile'),
           ('ppo.h_chosen', 'Chosen'), ('ppo.tile_entropy', 'Tile entropy')], columns=3)
    panel(5, 'Anti-Leak KL & Z-Loss', [('ppo.leak', 'Leak KL'), ('ppg.kd', 'PPG KD')],
          right=[('ppo.z', 'Z-Loss')])
    panel(6, 'Learning Rate & Prior / Tile Schedule', [('lr', 'LR')], fmt='.2e',
          right=[('beta_prior', 'Prior β'), ('beta_tile', 'Tile β')])
    panel(7, 'Gradient Norms   ·   Pre-Clip at 2.0',
          [('ppo.grad_norm', 'PPO'), ('critic.grad_norm', 'Critic'), ('ppg.grad_norm', 'PPG')], refs=(2.,))
    panel(8, 'Paired PFSP & Pool', [('normal_score', 'Normal'), ('sharp_score', 'Sharp'),
          ('arch_gap', 'Archive gap')], fmt='.1%', refs=(.5,), right=[('pool_size', 'Pool')], rfmt=',.0f')
    panel(9, 'Optimizer Steps & Rollbacks', [('actor_steps', 'PPO steps'), ('ppg_steps', 'PPG steps')],
          right=[('rollback.ppo', 'PPO RB'), ('rollback.ppg', 'PPG RB'), ('rollback.critic', 'Critic RB'),
                 ('rollback.nonfinite', 'Nonfinite')], fmt=',.0f', rfmt=',.0f', columns=3)
    panel(10, 'Update Wall-Time Breakdown (s)',
          [('wall_s', 'Wall'), ('rollout_s', 'Rollout'), ('ppo_s', 'PPO'),
           ('critic_s', 'Critic'), ('ppg_s', 'PPG'), ('target_s', 'Targets')], fmt='.2f', columns=3)
    panel(11, 'Throughput & Peak VRAM   ·   28 GiB cap', [('learner_sps', 'Learner/s'), ('total_sps', 'Total/s')],
          right=[('peak_allocated_gib', 'Alloc GiB'), ('peak_reserved_gib', 'Res GiB')],
          fmt=',.0f', rfmt='.2f', rrefs=(28.,))
    return fig


def _health(data, status):
    fig, axes = _canvas(3, 3, 'CRRLv2   ·   Policy & League Health', status, 5.85, 3.75)

    def panel(i, title, left, **options):
        return _panel(axes[i], title, data, left, aligned=True, **options)

    panel(0, 'Elixir Tempo & Leak', [('play_rate', 'Play'), ('full_wait_rate', 'Wait ≥ 9.65'),
          ('leak_rate', 'Leak')], fmt='.1%', columns=3)
    panel(1, 'Spatial Diversity', [('unit_top4_tile_share', 'Top 4 tile share')], fmt='.1%',
          right=[('unit_unique_tiles', 'Unique tiles')], rfmt=',.0f')
    panel(2, 'Play Rate by Mana Bucket', list(MANA.items()), fmt='.1%', columns=3)
    panel(3, 'Play Share by Card Cost & Spell Share',
          [*COST.items(), ('spell_share_mixed', 'Mixed spells')], fmt='.1%', columns=3)
    panel(4, 'Exact KL After PPG   ·   0.020 / 0.050', [('kl.0', 'Action'), ('kl.1', 'Tile')], refs=(.020, .050))
    panel(5, 'Critic Online vs Replay Losses',
          [('critic.online_long', 'Online long'), ('critic.replay_long', 'Replay long')],
          right=[('critic.online_wdl', 'Online WDL'), ('critic.replay_wdl', 'Replay WDL')])
    panel(6, 'TerminalReplay Pool & Mixing', [('replay_size', 'Pool')],
          right=[('replay_samples', 'Samples'), ('replay_inserted', 'Inserted')], fmt=',.0f', rfmt=',.0f')
    panel(7, 'League Async Queue Health', [('max_fifo_len', 'Max FIFO'), ('expired_pairs', 'Expired'),
          ('fault_pairs', 'Fault pairs')], right=[('oldest_pair_age', 'Oldest age')], fmt=',.0f', rfmt=',.0f')
    panel(8, 'Collector Drop & Integrity', [('drop', 'Learner drop')], fmt='.2%',
          right=[('frozen_drop', 'Frozen drop'), ('faults', 'Faults'), ('refused', 'Refused')], rfmt=',.0f')
    return fig


def _heatmap(ax, title, values, labels, *, counts=None):
    cmap = LinearSegmentedColormap.from_list('matchup', ('#a14550', BACKGROUND, '#3f765b'))
    cmap.set_bad(CANVAS)
    ax.grid(False)
    image = ax.imshow(values, vmin=0, vmax=1, cmap=cmap, aspect='auto', interpolation='nearest')
    scale = ax.get_figure().colorbar(image, ax=ax, pad=.02, format=PercentFormatter(1.))
    scale.set_ticks([0, .25, .5, .75, 1])
    _heading(ax, title)
    ids = np.arange(len(labels))
    ax.set_xticks(ids, labels, rotation=25 if max(map(len, labels)) > 9 else 0)
    ax.set_yticks(ids, labels)
    ax.set_xticks(ids[:-1]+.5, minor=True)
    ax.set_yticks(ids[:-1]+.5, minor=True)
    ax.tick_params(which='minor', length=0)
    ax.grid(which='minor', color=BORDER, lw=.75)
    for (i, j), value in np.ndenumerate(values):
        if np.isfinite(value):
            text = f'{value:.1%}' if counts is None else f'{value:.0%}  ·  {counts[i,j]}'
            ax.text(j, i, text, ha='center', va='center', color='#f0f2f6', fontsize=8.5)


def _matchups(games):
    # The cards stay with physical seats. Policy zero changes sides on the second leg.
    decks = {tuple(sorted(fixed(name).card_ids)): i for i, name in enumerate(CLASSIC6)}
    wins = np.zeros((len(decks), len(decks)))
    counts = np.zeros_like(wins, dtype=int)
    for game in games:
        if (len(game.get('decks') or []) != 2 or game.get('winner') not in (-1, 0, 1)
                or game.get('blue') not in (0, 1)):
            continue
        own = 0 if game.get('blue') == 0 else 1
        i, j = (decks.get(tuple(sorted(game['decks'][seat]))) for seat in (own, 1-own))
        if i is not None and j is not None:
            wins[i, j] += (1 + game['winner']*(1-2*own))/2
            counts[i, j] += 1
    return np.divide(wins, counts, out=np.full_like(wins, np.nan), where=counts > 0), counts


def _evaluation_data(folder, update):
    data = defaultdict(lambda: array('d'))
    latest = None
    for row in _rows(folder/'eval_metrics.jsonl'):
        u = row.get('update')
        if not _number(u) or u > update:
            continue
        latest = row
        games = row.get('results') or []
        pairs = row.get('pairs') or len(row.get('pair_scores') or []) or len(games)//2
        _append(data, 'score', u, row.get('score'))
        if pairs:
            if _number(row.get('wins')):
                _append(data, 'rate', u, row['wins']/(2*pairs))
            bot = row.get('heuristic')
            if bot and bot.get('pairs'):
                _append(data, 'bot_rate', u, bot['wins']/(2*bot['pairs']))
            if _number(row.get('score')):
                # Hoeffding uses the number of independent opening pairs, not legs.
                radius = math.sqrt(math.log(40)/(2*pairs))
                _append(data, 'low', u, max(0., row['score']-radius))
                _append(data, 'high', u, min(1., row['score']+radius))
        duration, own, enemy = [], [], []
        for g in games:
            if _number(g.get('tick')):
                duration.append(g['tick']/TICKS_PER_SEC)
            plays = g.get('plays') or []
            if len(plays) == 2 and all(map(_number, plays)) and g.get('blue') in (0, 1):
                side = g['blue']
                own.append(plays[side])
                enemy.append(plays[1-side])
        for key, values in [('duration', duration), ('own', own), ('enemy', enemy)]:
            if values:
                _append(data, key, u, sum(values)/len(values))
        for k in ('seconds', 'wins', 'draws', 'losses'):
            _append(data, k, u, row.get('total_seconds',row.get(k)) if k=='seconds' else row.get(k))
    return data, latest


def _evaluation(data, latest, status):
    policies = latest.get('policies') or []
    opponent = Path(policies[1].get('name', '').split('@')[-1]).stem if len(policies) > 1 else ''
    title = 'CRRLv2   ·   Anchor Evaluation' if latest.get('anchor') else 'CRRLv2   ·   Frozen Benchmark'
    if opponent:
        title += f'   /   {opponent}'
    fig, axes = _canvas(2, 2, title, status, 7.45, 4.25)
    score, tempo, opening, matrix = axes
    if data.get('low'):
        x, low = _xy(data, 'low')
        _, high = _xy(data, 'high')
        if len(x) == 1:
            x = x[0] + np.array([-.35, .35])
            low, high = np.repeat(low, 2), np.repeat(high, 2)
        score.fill_between(x, low, high, color=COLORS[0], alpha=.16, lw=0)
    if data.get('bot_rate'):
        _panel(score, 'Win Rate   ·   Frozen score with 95% paired CI', data,
               [('score','Frozen score'), ('rate','Frozen WR'), ('bot_rate','Bot WR')],
               fmt='.1%', refs=(.5,), styles=(':', '-', '-'), columns=3)
    else:
        _panel(score, 'Score & Win Rate   ·   95% Paired Hoeffding CI', data,
               [('score', 'Paired score'), ('rate', 'Win rate')], fmt='.1%', refs=(.5,), styles=('-', '--'))
    score.set_ylim(-.04, 1.04)
    _panel(tempo, 'Match Tempo vs Benchmark', data, [('duration', 'Duration (s)')],
           right=[('own', 'Own plays'), ('enemy', 'Opponent plays')], fmt='.1f', rfmt='.1f',
           refs=(180,), columns=3)

    u = latest['update']
    record = '   '.join(f'{latest.get(k, "—")} {k[0].upper()}' for k in ('wins', 'draws', 'losses'))
    _heading(opening, f'Latest Opening-Pair Scores   ·   u{u}   /   {record}')
    values = np.asarray(latest.get('pair_scores') or [], dtype=float)
    if len(values):
        ids = np.arange(1, len(values)+1)
        colors = np.where(values < .5, COLORS[3], np.where(values > .5, COLORS[1], COLORS[2]))
        opening.bar(ids, values, width=.72, color=colors)
        zeros = ids[values == 0]
        if len(zeros):
            opening.hlines(np.zeros_like(zeros), zeros-.36, zeros+.36, color=COLORS[3], lw=2)
        if len(zeros) == len(ids):
            opening.text(.5, .62, f'All {len(ids)} opening pairs scored 0%', transform=opening.transAxes,
                         ha='center', color=TITLE, bbox=dict(facecolor=LEGEND_BG, edgecolor=BORDER, pad=6))
        if len(values) <= 26:
            opening.set_xticks(ids)
        else:
            opening.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
    else:
        opening.text(.5, .6, 'Awaiting pair scores', transform=opening.transAxes, ha='center')
    _reference(opening, (.5,))
    opening.set(xlabel='Opening pair', ylim=(-.025, 1.04))
    opening.set_yticks(np.arange(5)/4)
    opening.yaxis.set_major_formatter(PercentFormatter(1.))
    if latest.get('pool') == 'classic6' and latest.get('results'):
        rates, counts = _matchups(latest['results'])
        _heatmap(matrix, f'Directed Deck Matchups   ·   u{u}   /   score · games', rates,
                 [DECK_LABELS[name] for name in CLASSIC6], counts=counts)
        matrix.set(xlabel='Opponent deck   ·   blank cells unplayed', ylabel='Own deck')
    else:
        _panel(matrix, 'Outcomes & Evaluation Time', data,
               [('wins', 'Wins'), ('draws', 'Draws'), ('losses', 'Losses')],
               right=[('seconds', 'Elapsed (s)')], fmt=',.0f', rfmt='.1f')
    return fig


def _output(run_dir):
    folder = Path(run_dir).resolve()
    if not folder.is_relative_to(ROOT):
        raise ValueError('Plot output must be inside CRRLv2')
    return folder


def plot_run(run_dir):
    folder = _output(run_dir)
    for target in (folder/'autoelo', folder):
        if (target/'results.json').exists():
            return plot_autoelo(target, json.loads((target/'results.json').read_bytes()))
    data, latest, elapsed = _training_data(folder)
    status = _status(latest, elapsed)
    with rc_context(STYLE):
        paths = [_save(_training(data, status), folder, 'training.png'),
                 _save(_health(data, status), folder, 'health.png')]
        evaluation, report = _evaluation_data(folder, latest['update'])
        if report:
            paths.append(_save(_evaluation(evaluation, report, status), folder, 'evaluation.png'))
    return paths


def plot_autoelo(folder, result):
    folder = _output(folder)
    rows = result['timeline']
    arms = list(dict.fromkeys(r['arm'] for r in rows))
    hardware = {r['arm']:r['gpu'] for r in rows if r.get('gpu')}
    last = {r['arm']:(r['update'],r.get('frames')) for r in rows}
    final = set(last.values())
    status = (f"{len(arms)} arm{'s' if len(arms)!=1 else ''}   ·   {len(rows)} policies   ·   "
              f"{len(result.get('matches', []))} paired comparisons   ·   Mean Elo 1,000")
    if result.get('partial_history'):
        status += '   ·   Partial history'
    if 'elo_ci95' in result:
        status += '   ·   Shading shows 95% bootstrap CI'
    with rc_context(STYLE):
        fig, axes = _canvas(1, 2, 'AutoElo   ·   Bradley–Terry Ratings', status, 7., 4.6)
        for ax, field, label in zip(axes, ('update', 'elapsed'), ('Update', 'Training time (h)')):
            data = defaultdict(lambda: array('d'))
            for r in rows:
                x = r.get(field)
                if field == 'elapsed' and _number(x):
                    x /= 3600
                _append(data, r['arm'], x, r.get('elo'))
            ax.set_xlabel(label)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=field=='update'))
            _axis(ax,',.1f')
            lines = []
            for i,arm in enumerate(arms):
                x,y = _xy(data,arm)
                color = COLORS[i%len(COLORS)]
                ci = [r['elo_ci95'] for r in rows if r['arm']==arm and 'elo_ci95' in r]
                if ci and len(ci)==len(x):
                    ax.fill_between(x,*np.asarray(ci).T,color=color,alpha=.16,lw=0)
                gpu = hardware.get(arm) if field=='elapsed' else None
                name = f'{arm} [{gpu}]' if gpu else arm
                lines.append(ax.plot(x,y,color=color,lw=1.8,marker='o',ms=3,
                                     label=f'{name}  {y[-1]:,.1f}')[0])
            title = 'Elo by '+label.lower()
            if field=='update' and len(final)==1:
                update,frames = next(iter(final))
                if frames:
                    title += f'   ·   {frames/1e6:.1f}M frames @ u{update}'
            _heading(ax,title,lines)
        paths = [_save(fig, folder, 'elo.png')]
        matrices = result.get('deck_matrix')
        if matrices:
            cols = min(2,len(matrices))
            fig, axes = _canvas(math.ceil(len(matrices)/cols),cols,'Classic6   ·   Final Deck Scores',
                'Blue rows vs red columns   ·   Score and game count   ·   Draws count as half a win',8.,5.3)
            for ax,(name,m) in zip(axes,matrices.items()):
                labels = [DECK_LABELS[k] for k in m['labels']]
                scores = np.array([[c['score'] if c else np.nan for c in row] for row in m['cells']])
                _heatmap(ax,name,scores,labels,counts=np.full(scores.shape,m['pairs']))
                for j in range(len(labels)):
                    ax.text(j,j,'N/A',color=REFERENCE,ha='center',va='center',fontsize=8.5)
            for ax in axes[len(matrices):]:
                ax.set_visible(False)
            paths.append(_save(fig,folder,'deck_matrix.png'))
        if 'final' in result:
            final = result['final']
            labels = final.get('labels') or arms
            ids = np.arange(len(labels))
            fig, (matrix, weights) = _canvas(1, 2, 'AutoElo   ·   Final Cross-Play',
                'Row policy vs column policy   ·   Draws count as half a win', 7., 4.8)
            _heatmap(matrix, 'Paired Score Matrix', np.asarray(final['win_rates']), labels)
            bars = []
            for i, key in enumerate(('nash', 'prd')):
                bars.append(weights.bar(ids+(i-.5)*.38, final[key]['weights'], .38,
                                        color=COLORS[i], label=key.upper()))
            weights.set_xticks(ids, labels, rotation=20)
            weights.set_ylim(0., 1.05)
            weights.yaxis.set_major_formatter(PercentFormatter(1.))
            _heading(weights, 'Population Mixture Weights', bars)
            paths.append(_save(fig, folder, 'population.png'))
    return paths
