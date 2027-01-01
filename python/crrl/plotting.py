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
from .training.checkpoint import atomic, digest
from .training.spells import OUTCOMES, spell_groups

CANVAS = '#1e2127'
BACKGROUND = '#282c34'
FOREGROUND = '#abb2bf'
TITLE = '#c8ccd4'
BORDER = '#454c5a'
GRID = '#3b4250'
REFERENCE = '#768398'
LEGEND_BG = '#21252b'
COLORS = ('#61afef', '#98c379', '#e5c07b', '#e06c75', '#c678dd', '#56b6c2', '#d19a66', '#a3a9f5', '#f2a9c8')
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
OLD_MANA = {'lt5': '< 5', '5_7': '5–7', '7_9': '7–9', '9_965': '9–9.65', 'ge965': '≥ 9.65'}
MANA = {'0_2': '0–2', '2_4': '2–4', '4_6': '4–6', '6_8': '6–8', '8_95': '8–9.5', 'ge95': '≥ 9.5'}
SPELL_GROUPS = {'heavy': 'Heavy', 'utility': 'Light / utility', 'summon': 'Summon'}
COST = {'1_2': '1–2', '3_4': '3–4', '5_6': '5–6', '7p': '7+'}
DECK_LABELS = {'hog-cycle': '2.6 Hog', 'log-bait': 'Log Bait', 'xbow': 'X-Bow',
               'pekka-bridge': 'PEKKA', 'golem-night-witch': 'Golem NW', 'lava-balloon': 'LavaLoon'}


def _canvas(rows, cols, title, status, width, height):
    fig = Figure(figsize=(cols*width, rows*height + .85), dpi=150, layout='constrained')
    FigureCanvasAgg(fig)
    header, body = fig.subfigures(2, 1, height_ratios=(.82, rows*height))
    for y, text, size, color, weight in ((.68, title, 17, TITLE, 'bold'), (.22, status, 10, FOREGROUND, 'normal')):
        artist = header.text(.5, y, text, ha='center', va='center', fontsize=size, color=color, weight=weight)
        span = artist.get_window_extent(fig.canvas.get_renderer()).width
        if span > .95 * fig.bbox.width:
            artist.set_fontsize(size * .95 * fig.bbox.width / span)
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


def _trend(ax, x, y, label, color, fmt='.3g', style='-', *, smooth=True, raw=True):
    text = f'{label}  {y[-1]:{fmt}}'
    if smooth and len(y) >= 12:
        if raw:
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
           columns=2, xlabel='Update', styles=(), aligned=False, smooth=True, raw=True):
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
                handles.append(_trend(target, *_xy(data, key), label, COLORS[i % len(COLORS)],
                                      spec, style, smooth=smooth, raw=raw))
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


def _spell_data(data, actions, u):
    counts = actions.get('card_counts') or {}
    if counts and 'free' in actions and 'forced_wait' in actions:
        minutes = (actions['free'] + actions['forced_wait']) / 240
        groups = spell_groups()
        for name, rec in counts.items():
            if name not in groups:
                continue
            if minutes:
                _append(data, 'spell_min.'+name, u, rec['accepted'] / minutes)
            if rec.get('legal') and 'attempts' in rec:
                _append(data, 'spell_legal.'+name, u, rec['attempts'] / rec['legal'])
                _append(data, 'opportunities.'+name, u, rec['legal'])
        for group in SPELL_GROUPS:
            cards = [v for k, v in counts.items() if groups.get(k) == group]
            if not cards:
                continue
            if minutes:
                _append(data, 'casts.'+group, u, sum(c['accepted'] for c in cards) / minutes)
            legal = sum(c['legal'] for c in cards)
            if legal and all('attempts' in c for c in cards):
                _append(data, 'attempt.'+group, u, sum(c['attempts'] for c in cards) / legal)
    coverage = actions.get('spell_coverage') or {}
    if coverage.get('sampled'):
        for key in OUTCOMES:
            _append(data, 'cover.'+key, u, coverage[key] / coverage['sampled'])


def _training_data(folder):
    # Sparse numeric pairs only. Neither decoded rows nor the training state are retained.
    data = defaultdict(lambda: array('d'))
    elapsed = 0.
    latest = {}
    rollbacks = defaultdict(int)
    previous_league = {}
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

        group(row, 'wall_s rollout_s target_s update_s commit_s training_frames_per_second '
              'all_player_decisions_per_second free_decisions_per_second peak_allocated_gib peak_reserved_gib')
        if _number(row.get('equivalent_5090_factor')) and _number(row.get('wall_s')):
            _append(data, 'equivalent_s', u, row['equivalent_5090_factor']*(row['wall_s']-(row.get('commit_s') or 0)))
        group(learn, 'lr critic_lr wait_entropy_weight card_entropy_weight card_uniform_kl_weight tile_entropy_weight '
              'actor_steps critic_steps ppo_planned_steps ppo_rollback_fraction ppo_s ppg_s critic_s')
        group(learn.get('ppo') or {}, 'loss policy_loss value actor_value_explained_variance wait_entropy '
              'dynamics dynamics_copy dynamics_linear dynamics_gain_2 dynamics_gain_4 dynamics_gain_5 '
              'dyn_count_2 dyn_count_4 dyn_count_5 dynamics_gain_6 dynamics_gain_8 dyn_count_6 dyn_count_8 '
              'dynamics_gain_wait dynamics_gain_play dyn_count_wait dyn_count_play '
              'non_wait_action_entropy card_entropy legal_card_tile_entropy chosen_card_tile_entropy '
              'weighted_tile_entropy weighted_card_entropy weighted_card_uniform_kl emagnet_kl slow_emagnet_kl '
              'old_policy_kl weighted_emagnet_kl weighted_slow_emagnet_kl weighted_old_policy_kl '
              'wait_clip_fraction card_clip_fraction tile_clip_fraction z_loss grad_norm clip_fraction gradient_clip_fraction '
              'opp_deck opp_cycle opp_elixir self_cycle deck_recall cycle_accuracy self_cycle_accuracy elixir_mae', 'ppo.')
        group(learn.get('critic') or {}, 'loss main win_loss critic_value_explained_variance grad_norm '
              'gradient_clip_fraction online_main replay_main replay_win_loss '
              'replay_brier outcome_label_fraction', 'critic.')
        for name,diag in (learn.get('aux_grad') or {}).items():
            if isinstance(diag,dict):
                group(diag, 'norm cosine ratio', name+'.')
        group(learn.get('target_kl') or {}, 'target beta next_beta final_kl window_median', 'control.')
        for name, diag in (learn.get('regularization_grad') or {}).items():
            if isinstance(diag, dict):
                group(diag, 'norm cosine ratio', 'reg.'+name+'.')
        for key in ('initial_policy_kl', 'peak_policy_kl'):
            for i,v in enumerate(learn.get(key) or []):
                _append(data, f'{key}.{i}', u, v)
        for when in ('before','after'):
            rows = [r for r in learn.get('policy_kl_'+when+'_step',[]) if r]
            if rows:
                for i,v in enumerate(zip(*rows)):
                    _append(data, f'{when}.{i}', u, max(v))
        for phase, count in (learn.get('rollback') or {}).items():
            if _number(count):
                rollbacks[phase] += count
                _append(data, 'rollback.'+phase, u, rollbacks[phase])
        if learn.get('ppg_attempted', True):
            group(learn, 'ppg_steps')
            group(learn.get('ppg') or {}, 'loss value opp_deck opp_elixir opp_cycle self_cycle self_cycle_accuracy kd grad_norm '
                  'dynamics dynamics_copy dynamics_linear dynamics_gain_2 dynamics_gain_4 dynamics_gain_5 '
                  'dyn_count_2 dyn_count_4 dyn_count_5', 'ppg.')
            for i, v in enumerate(learn.get('ppg_kl_heads') or []):
                _append(data, f'kl.{i}', u, v)
        league = row.get('league') or {}
        adaptive = league.get('adaptive_pfsp') or {}
        group(adaptive, 'fraction target score pairs expected_hard_score', 'pfsp.')
        for mode, stats in (adaptive.get('modes') or {}).items():
            group(stats, 'score pairs', 'pfsp.'+mode+'.')
        group(collector, 'history_fraction history_learner_fraction')
        draws = (league.get('new_versions') or {}) if adaptive else {}
        total_draws = sum(draws.values())
        if total_draws:
            ages = [0, 0, 0]
            for version, count in draws.items():
                age = u - 1 - int(version)
                ages[0 if age < 100 else 1 if age < 500 else 2] += count
            for i, count in enumerate(ages):
                _append(data, f'pfsp.age{i}', u, count/total_draws)
        group(league, 'arch_gap pool_size max_fifo_len oldest_pair_age recent2_completed_share '
              'old_completed_share completed_frozen_pairs normal_pairs')
        for name, value in (league.get('deck_wr') or {}).items():
            _append(data, 'deck.'+name, u, value)
        for kind in ('normal',):
            if league.get(kind+'_pairs') != 0:
                group(league, kind+'_score')
        for key in ('expired_pairs', 'fault_pairs', 'expired_age_pairs', 'expired_overflow_pairs',
                    'expired_sp_pairs', 'expired_pfsp_pairs'):
            count = league.get(key)
            if _number(count):
                previous = previous_league.get(key, 0 if u == 1 else None)
                if _number(previous) and count >= previous:
                    _append(data, key, u, count-previous)
        previous_league = league
        group(row.get('targets') or {}, 'replay_size replay_samples replay_inserted')
        group(collector, 'leak_rate faults refused nonfinite frozen_inference_rows frozen_inference_calls '
              'frozen_graph_calls frozen_eager_calls frozen_graph_cached_rows')
        calls = collector.get('frozen_inference_calls')
        if calls:
            _append(data,'opponent_batch',u,collector['frozen_inference_rows']/calls)
            if 'frozen_graph_calls' in collector:
                _append(data,'graph_hit_rate',u,collector['frozen_graph_calls']/calls)
        group(actions, 'wasted_elixir_per_minute cards_per_minute repeated_slot_rate '
              'rejected_intent_rate voluntary_wait_rate mean_card_cost')
        _spell_data(data, actions, u)
        if actions.get('stale_intents'):
            _append(data,'repeated_share',u,actions['stale_repeated_slot']/actions['stale_intents'])
        if actions.get('forced_wait',0)+actions.get('free',0):
            _append(data,'forced_rate',u,actions.get('forced_wait',0)/(actions.get('forced_wait',0)+actions.get('free',0)))
        steps = (row.get('targets') or {}).get('engine_steps')
        if _number(steps) and steps > 0 and _number(collector.get('stale_rejected')):
            _append(data, 'stale_rate', u, collector['stale_rejected']/(2*steps))
        if actions.get('free') != 0:
            group(actions, 'play_rate')
        if actions.get('unit_plays') != 0:
            group(actions, 'unit_top4_tile_share unit_unique_tiles')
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


def _status(row, elapsed, cfg, joint):
    def show(x, fmt):
        return format(x, fmt) if _number(x) else '—'

    pool = (row.get('collector') or {}).get('pool') or cfg.get('pool')
    name = 'Deck '+cfg['deck'] if pool == 'fixed' and cfg.get('deck') else f"Pool {pool or '—'}"
    clock = f'{elapsed/3600:.2f} h logged'
    if joint and joint[-1][0] == row['update']:
        clock += f'   ·   {joint[-1][1]:.2f} h on 5090 (eq.)'
    return '   ·   '.join((
        f"Update {row['update']:,}", clock,
        f"Frames {show(row.get('frames'), ',.0f')}", row.get('profile') or '—',
        name,
        f"LR {show((row.get('learn') or {}).get('lr'), '.2e')}",
        f"Learner {show(row.get('training_frames_per_second'), ',.0f')} sps",
        f"Peak VRAM {show(row.get('peak_reserved_gib'), '.2f')} GiB"))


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
        elo = row.get('global_elo') or {}
        for group in ('local','reference'):
            edges = [e for e in elo.get('opponents',[]) if e.get('name')==group and e.get('pairs')]
            if edges:
                _append(data,group,u,sum(e['score']*e['pairs'] for e in edges)/sum(e['pairs'] for e in edges))
        _append(data,'elo_seconds',u,elo.get('seconds'))
        if _number(row.get('total_seconds')):
            _append(data,'match_seconds',u,row['total_seconds']-elo.get('seconds',0))
        duration, own, enemy = [], [], []
        attempts = rejected = same = 0
        for g in games:
            if _number(g.get('tick')):
                duration.append(g['tick']/TICKS_PER_SEC)
            plays = g.get('plays') or []
            if len(plays) == 2 and all(map(_number, plays)) and g.get('blue') in (0, 1):
                side = g['blue']
                own.append(plays[side])
                enemy.append(plays[1-side])
                if g.get('stale_by_seat'):
                    rejected += g['stale_by_seat'][side]
                    attempts += plays[side]+g['stale_by_seat'][side]
                    same += g.get('stale_same_slot',[0,0])[side]
        if attempts:
            _append(data,'rejected',u,rejected/attempts)
        if rejected:
            _append(data,'same',u,same/rejected)
        for key, values in [('duration', duration), ('own', own), ('enemy', enemy)]:
            if values:
                _append(data, key, u, sum(values)/len(values))
        for k in ('seconds', 'wins', 'draws', 'losses'):
            _append(data, k, u, row.get('total_seconds',row.get(k)) if k=='seconds' else row.get(k))
    return data, latest


def _output(run_dir):
    folder = Path(run_dir).resolve()
    if not folder.is_relative_to(ROOT) or any(folder.is_relative_to(ROOT/'data'/name)
            for name in ('baseline_v1_classic6', 'official_weights', 'reference')):
        raise ValueError('Plot output must be inside a writable CRRL directory')
    return folder


def _plot_config(folder):
    manifest = folder/'config.json'
    if manifest.is_file():
        obj = json.loads(manifest.read_bytes())
        return obj.get('config', obj)
    effective = folder/'provenance'/'effective_config.json'
    return json.loads(effective.read_bytes()) if effective.is_file() else {}


def _elo_reference(cfg, fit):
    # Use only ratings refitted together. The other run supplies clocks,
    # never a second independently fitted series of ratings.
    ref = cfg.get('elo_reference')
    timeline = fit.get('reference_timeline')
    if not ref or not timeline:
        return [],None
    folder = ROOT/ref
    source = folder/'elo'/'joint.json'
    if not source.exists() or not (folder/'metrics.jsonl').exists():
        return [],None
    graph = json.loads(source.read_bytes())
    if (graph.get('ladder_id')!=fit['ladder_id'] or
            [(p['update'],p['sha256']) for p in timeline] !=
            [(p['update'],p['sha256']) for p in graph['snapshots']]):
        return [],None
    every = _plot_config(folder).get('eval_every')
    points = [p for p in timeline if not every or p['update']%every==0]
    if len(points)<2:
        return [],None
    clock = defaultdict(lambda: array('d'))
    for r in _rows(folder/'metrics.jsonl'):
        _append(clock,'wall_s',r['update'],r.get('wall_s'))
        if _number(r.get('equivalent_5090_factor')) and _number(r.get('wall_s')):
            _append(clock,'equivalent_s',r['update'],r['equivalent_5090_factor']*(r['wall_s']-(r.get('commit_s') or 0)))
    return points,clock


def _elo_hours(data, updates, key):
    if not data or not data.get(key):
        return None
    u,seconds = _xy(data,key)
    if max(updates)>len(u) or not np.array_equal(u,np.arange(1,len(u)+1)):
        return None
    return np.r_[0.,np.cumsum(seconds)/3600][updates]


def _global_elo(folder, update, training=None, ax=None):
    rows = sorted((r for r in _rows(folder/'eval_metrics.jsonl') if r.get('update',update+1)<=update
                   and 'global_elo' in r), key=lambda row:row['update'])
    if not rows:
        return []
    ladder, = {r['global_elo']['ladder_id'] for r in rows}
    cfg = _plot_config(folder)
    every = cfg.get('eval_every')
    # All joint ratings must come from the *same* fit. Off-cycle measurements
    # constrain the fit, but do not create additional points on the chart.
    latest = rows[-1]['global_elo']
    timeline = latest.get('timeline') or [dict(r['global_elo'],update=r['update']) for r in rows]
    points = [p for p in timeline if p['update']<=update and (not every or p['update']%every==0)]
    if not points or points[-1]['update']==0:
        return []
    updates = [p['update'] for p in points]
    ref,clock = _elo_reference(cfg,latest)
    other = [p['update'] for p in ref]
    x,rx,label = updates,other,'Update'
    for key,title in [('equivalent_s','5090-equivalent training time (h)'),
                      ('wall_s','Training time (h, excluding evaluation)')]:
        local = _elo_hours(training,updates,key)
        remote = _elo_hours(clock,other,key) if ref else []
        if local is not None and remote is not None:
            x,rx,label = local,remote,title
            break
    y = [p['rating'] for p in points]
    lo,hi = np.asarray([p['ci95'] for p in points]).T
    standalone = ax is None
    if standalone:
        status = f"{rows[-1]['pool']}   /   ladder {ladder[:12]}   /   u{updates[-1]}   {y[-1]:.0f} Elo   [{lo[-1]:.0f}, {hi[-1]:.0f}]"
        fig,(ax,) = _canvas(1,1,'Global Elo',status,8,3.5)
    if len(x) == 1:
        ax.vlines(x[0],lo[0],hi[0],color=COLORS[0],alpha=.45,lw=5)
    else:
        ax.fill_between(x,lo,hi,color=COLORS[0],alpha=.2,lw=0)
    ax.plot(x,y,'o-',color=COLORS[0],ms=3.8,lw=1.9,label='Current')
    if ref:
        low,high = np.asarray([p['ci95'] for p in ref]).T
        ax.fill_between(rx,low,high,color=COLORS[1],alpha=.14,lw=0)
        ax.plot(rx,[p['rating'] for p in ref],'.--',color=COLORS[1],lw=1.6,label='Reference')
        ax.legend(fontsize=8)
    ax.set_xlabel(label)
    if standalone:
        ax.set_ylabel('Elo (95% paired bootstrap)')
        return [_save(fig,folder,'global_elo.png')]
    name = 'Joint Elo' if latest.get('timeline') else 'Anchor Elo'
    _heading(ax,f'{name}  ·  {y[-1]:.0f}  [{lo[-1]:.0f}, {hi[-1]:.0f}]  ·  95% CI')
    return True


def _probes(folder, update):
    data = defaultdict(lambda: array('d'))
    last = {}
    for row in _rows(folder/'probe_metrics.jsonl'):
        if row['update']>update:
            continue
        if last and last['trajectory_sha256']!=row['trajectory_sha256']:
            raise ValueError('Mixed fixed probe trajectories')
        last = row
        for k,v in row.items():
            if isinstance(v,dict):
                for name,value in v.items():
                    _append(data,k+'.'+name,row['update'],value)
            else:
                _append(data,k,row['update'],v)
    return data,last


def _empty(ax, title, text):
    _heading(ax,title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(.5,.5,text,ha='center',va='center',color=FOREGROUND,transform=ax.transAxes)


def _joint_points(folder, path, update):
    """Read one finished offline league. Match policies by file digest, never model name."""
    fit = json.loads(Path(path).read_bytes())
    if not fit.get('complete') or fit.get('pending') or not fit.get('plans'):
        raise ValueError('Expected a completed joint fit with hashed match plans')
    entries = {}
    for plan in fit['plans']:
        src = Path(plan['path']).resolve()
        if not src.is_relative_to(ROOT/'data') or digest(src) != plan['sha256']:
            raise ValueError('Joint fit match plan changed or outside data/')
        for key, row in json.loads(src.read_bytes())['entries'].items():
            if key in entries and entries[key]['sha256'] != row['sha256']:
                raise ValueError('Conflicting weights for joint participant')
            entries[key] = row
    matches = defaultdict(list)
    checked = {}
    for point in fit['curves']:
        u, name = point['update'], point['name']
        if u > update:
            continue
        if u not in checked:
            policy = folder/'policies'/f'actor_u{u:06d}.npz'
            checked[u] = digest(policy) if policy.is_file() else None
        entry = entries[name]
        if checked[u] and u == entry['update'] and checked[u] == entry['sha256']:
            rating = fit['ratings'][name]
            matches[point['id']].append((u, point['eq_h'], rating['rating'], *rating['ci95']))
    candidates = [sorted(v) for v in matches.values() if any(p[0] > 0 for p in v)]
    if len(candidates) != 1:
        raise ValueError('Expected one matching run in the offline ladder beyond initialization')
    return candidates[0]


def _offline_elo(ax, points):
    _, hours, elo, low, high = np.asarray(points).T
    if len(hours) == 1:
        ax.vlines(hours, low, high, color=COLORS[0], alpha=.45, lw=5)
    else:
        ax.fill_between(hours, low, high, color=COLORS[0], alpha=.2, lw=0)
    ax.plot(hours, elo, 'o-', color=COLORS[0], ms=3.8, lw=1.9)
    ax.set_xlabel('5090-equivalent training time (h)')
    _heading(ax, f'Joint Elo  ·  offline  ·  {elo[-1]:.0f}  [{low[-1]:.0f}, {high[-1]:.0f}]  ·  95% CI')


def _strength(folder, train, latest, data, report, status, cfg, joint):
    if not report:
        fig,a = _canvas(2,2,'Training league  ·  no periodic match results',status,6.5,3.4)
        _elo_panel(a[0], folder, latest, train, cfg, joint)
        _scores(a[1], train, data, cfg)
        _decks(a[2], train, latest)
        _opponents(a[3], train)
        return fig
    fig,a = _canvas(2,3,'Playing strength',status,5.3,3.25)
    _elo_panel(a[0], folder, latest, train, cfg, joint)
    primary = 'Policy' if cfg.get('eval_opponent') else 'Bot'
    _panel(a[1],'Paired score  ·  draws count half',data,
           [('score',primary),('local','History'),('reference','Reference')],fmt='.1%',refs=[.5],smooth=False)
    _panel(a[2],'Match wins  ·  draws excluded from wins',data,
           [('rate',primary),('bot_rate','Bot')],fmt='.1%',smooth=False)
    _panel(a[3],'Actions per game  ·  seconds on right',data,
           [('own','Model'),('enemy',primary)],right=[('duration','Time')],smooth=False)
    _panel(a[4],'Rejected intents during evaluation',data,
           [('rejected','Per intent'),('same','Repeats / rejects')],fmt='.1%',smooth=False)
    matrix,counts = _matchups((report or {}).get('results',[]))
    if counts.sum() and cfg.get('pool')=='classic6':
        _heatmap(a[5],f'Model (rows) vs {primary}  ·  score and games',matrix,
                 [DECK_LABELS[d] for d in CLASSIC6],counts=counts)
    else:
        _panel(a[5],'Results  ·  games',data,[('wins','Won'),('draws','Drew'),('losses','Lost')],
               fmt=',.0f',smooth=False)
    return fig


def _mana_panel(ax, data):
    keys = MANA if any(data.get(k) for k in MANA) else OLD_MANA
    title = 'Action intent by available elixir'
    if keys is MANA and any(data.get(k) for k in OLD_MANA):
        title += '  ·  new bins only'
    _panel(ax, title, data, list(keys.items()), fmt='.1%', columns=3)


def _pace(ax, data):
    _panel(ax, 'Pace per minute', data, [('cards_per_minute','Accepted cards')],
           right=[('wasted_elixir_per_minute','Lost elixir')])


def _entropy(ax, data):
    _panel(ax, 'Normalized entropy  ·  available choices', data,
           [('ppo.wait_entropy','Wait'),('ppo.card_entropy','Card'),
            ('ppo.chosen_card_tile_entropy','Chosen tile'),('ppo.legal_card_tile_entropy','All tiles')], fmt='.1%')


def _tiles(ax, actions, key, label):
    hist = actions.get(key)
    if not hist or not sum(hist):
        _empty(ax, label, 'Not logged in this run' if hist is None else 'No intents this update')
        return
    ax.grid(False)
    im = ax.imshow(np.log1p(np.reshape(hist,(32,18))), cmap='magma', origin='lower',
                   interpolation='nearest', aspect='auto')
    ax.get_figure().colorbar(im, ax=ax, pad=.02)
    _heading(ax, f'{label}  ·  log(1 + n)  ·  {sum(hist):,} intents')
    ax.set(xlabel='Column', ylabel='Row')


def _casts(ax, data, *, per_legal=False):
    prefix = 'attempt.' if per_legal else 'casts.'
    title = 'Spells  ·  attempts / legal opportunities' if per_legal else 'Spells  ·  accepted per minute'
    series = [(prefix+k, label) for k, label in SPELL_GROUPS.items()]
    if any(data.get(k) for k, _ in series):
        _panel(ax, title, data, series, fmt='.2%' if per_legal else '.3g')
    else:
        _empty(ax, title, 'No spell opportunities logged')


def _coverage_panel(ax, data, actions):
    title = 'Estimated spell coverage'
    counts = actions.get('spell_coverage')
    if counts is None and any(data.get('attempt.'+k) for k in SPELL_GROUPS):
        # Historical runs recorded intent counts but no future target locations.
        _casts(ax, data, per_legal=True)
        return
    if not any(data.get('cover.'+k) for k in OUTCOMES):
        _empty(ax, title, 'Not logged in this run' if counts is None else 'No complete casts yet')
        return
    if counts:
        title += f"  ·  latest n = {counts['sampled']}/{counts['candidates']}"
    _panel(ax, title, data, [('cover.'+k, label) for k, label in zip(OUTCOMES,
           ('Empty', 'Tower only', 'Units only', 'Both'))], fmt='.1%')


def _decks(ax, train, latest):
    series = [('deck.'+name, DECK_LABELS[name]) for name in CLASSIC6]
    if any(train.get(k) for k, _ in series):
        gap = (latest.get('league') or {}).get('arch_gap')
        title = 'PFSP score by deck' + (f'  ·  gap {gap:.1%}' if _number(gap) else '')
        _panel(ax, title, train, series, columns=3, fmt='.1%', smooth=False)
    elif train.get('arch_gap'):
        _panel(ax, 'PFSP deck spread', train, [('arch_gap','Gap')], fmt='.1%', smooth=False)
    else:
        _panel(ax, 'PFSP pairs  ·  effective on right', train, [('completed_frozen_pairs','Completed')],
               right=[('normal_pairs','Decayed')], fmt=',.0f', rfmt=',.0f')


def _opponents(ax, train):
    _panel(ax, 'PFSP opponent mix  ·  completed pairs', train,
           [('recent2_completed_share','Latest two'),('old_completed_share','Older')],
           right=[('pool_size','Pool size')], fmt='.1%', rfmt=',.0f')


def _scores(ax, train, evaluation, cfg):
    series = [('normal_score','PFSP score')]
    key = 'bot_rate' if cfg.get('eval_opponent') else 'rate'
    scores = dict(train, bot_wins=evaluation.get(key))
    if scores['bot_wins']:
        series.append(('bot_wins','Bot wins'))
    _panel(ax, 'History score and bot wins' if len(series)>1 else 'PFSP score  ·  decayed pairs',
           scores, series, fmt='.1%', refs=[.5], smooth=False)


def _elo_panel(ax, folder, latest, train, cfg, joint):
    if joint is not None:
        _offline_elo(ax, joint)
    elif not _global_elo(folder, latest['update'], train, ax):
        message = ('Periodic evaluation disabled' if not cfg.get('eval_every') else
                   'Elo disabled' if not cfg.get('elo_ladder') else 'Awaiting scheduled evaluation')
        _empty(ax, 'Elo', message)


def _overview(folder, train, latest, evaluation, status, cfg, joint):
    fig, a = _canvas(3, 4, 'Training overview', status, 5.05, 3.15)
    actions = latest.get('actions') or {}
    _elo_panel(a[0], folder, latest, train, cfg, joint)
    _scores(a[1], train, evaluation, cfg)
    _decks(a[2], train, latest)
    _opponents(a[3], train)
    _mana_panel(a[4], train)
    _pace(a[5], train)
    _entropy(a[6], train)
    _tiles(a[7], actions, 'unit_tile_histogram', 'Unit placements')
    _casts(a[8], train)
    _coverage_panel(a[9], train, actions)
    _panel(a[10], 'Training accuracy and explained variance', train,
           [('ppo.deck_recall','Deck @8'), ('ppo.cycle_accuracy','Opp cycle'),
            ('ppo.self_cycle_accuracy','Own order'), ('ppo.actor_value_explained_variance','Actor EV'),
            ('critic.critic_value_explained_variance','Critic EV')],
           right=[('ppo.elixir_mae','MAE')], fmt='.1%', columns=3)
    _aux_loss(a[11], train)
    return fig


def _aux_loss(ax, data):
    _panel(ax, 'Auxiliary loss before weighting', data,
           [('ppo.opp_deck','Deck'),('ppo.opp_cycle','Cycle'),('ppo.opp_elixir','Elixir'),
            ('ppo.value','Value'),('ppo.self_cycle','Own order'),('ppo.dynamics','Forecast')], columns=3)


def _behavior(data, latest, status):
    fig, a = _canvas(3, 3, 'Decisions and execution', status, 5.3, 3.15)
    actions = latest.get('actions') or {}
    _panel(a[0], 'Waiting', data, [('voluntary_wait_rate','By choice'),('forced_rate','Forced')], fmt='.1%')
    _mana_panel(a[1], data)
    _panel(a[2], 'Execution  ·  model seats only', data, [('rejected_intent_rate','Rejected'),
           ('repeated_slot_rate','Same slot')], right=[('repeated_share','Repeats / rejects')],
           fmt='.2%', rfmt='.1%')
    _pace(a[3], data)
    _casts(a[4], data)
    _entropy(a[5], data)
    _coverage_panel(a[6], data, actions)
    _tiles(a[7], actions, 'unit_tile_histogram', 'Unit placements')
    _tiles(a[8], actions, 'spell_tile_histogram', 'Spell placements')
    return fig


def _spells(data, status):
    fig, a = _canvas(2, 2, 'Spell use  ·  up to nine cards with the most legal opportunities', status, 6.5, 3.4)
    _casts(a[0], data)
    _casts(a[1], data, per_legal=True)
    total = {k: _xy(data, 'opportunities.'+k)[1].sum() for k in spell_groups() if data.get('opportunities.'+k)}
    cards = sorted(total, key=total.get, reverse=True)[:9]
    _panel(a[2], 'Accepted per minute by card', data, [('spell_min.'+k,k) for k in cards], columns=3, raw=False)
    _panel(a[3], 'Attempts / legal opportunities by card', data, [('spell_legal.'+k,k) for k in cards],
           fmt='.3%', columns=3, raw=False)
    # A card can go from a 10% attempt rate to below 0.01% and then recover.
    # Keep zero visible while separating rare uses in the tail.
    for ax, threshold, ticks, labels in (
            (a[2], .01, [0,.01,.1,1,10,100], ['0','0.01','0.1','1','10','100']),
            (a[3], .0001, [0,.0001,.001,.01,.1,1], ['0','0.01%','0.1%','1%','10%','100%'])):
        if ax.has_data() and ax.dataLim.ymax > 10 * threshold:
            lim = ax.dataLim.ymax
            ax.set_yscale('symlog', linthresh=threshold)
            ax.set_yticks(ticks, labels)
            ax.set_ylim(-.04 * threshold, 1.25 * lim)
            ax.set_ylabel('Linear near zero, then log')
    return fig


def _belief(train, data, status):
    fig,a = _canvas(3,3,'Card memory and elixir   /   fixed bot trajectories unless marked',status,5.3,3.15)
    pct = dict(fmt='.1%',smooth=False)
    _panel(a[0],'Training batches  ·  changing positions',train,
           [('ppo.deck_recall','Deck @8'),('ppo.cycle_accuracy','Opp cycle'),('ppo.self_cycle_accuracy','Own order')],
           right=[('ppo.elixir_mae','Elixir MAE')],fmt='.1%')
    _panel(a[1],'Deck identification',data,
           [('deck_recall_at_8','Recall @8'),('deck_exact_match','All 8')],**pct)
    _panel(a[2],'Deck recall by match time',data,
           [('deck_recall_by_second.'+k,k+' s') for k in ('10','30','60','120')],**pct)
    _panel(a[3],'Hand recall  ·  4 predictions',data,
           [('hand_recall_at_4','All cards'),('known_deck_hand_recall_at_4','Given deck'),
            ('hand_exact_match','All 4'),('out_of_deck_rate','Outside deck')],**pct)
    _panel(a[4],'Queue and return to hand',data,
           [('next_card_accuracy','Next @1'),('return_to_hand_recall','Return @4'),
            ('queue_position_accuracy','Opp slot'),('cycle_macro_f1','Macro F1'),
            ('self_cycle_accuracy','Own order')],**pct)
    _panel(a[5],'Elixir error  ·  elixir units',data,[('elixir_mae','MAE'),('elixir_rmse','RMSE'),
           ('elixir_bias','Bias')],refs=[0],smooth=False)
    _panel(a[6],'Absolute elixir error',data,[('within_half_elixir','≤ 0.5'),('within_one_elixir','≤ 1'),
           ('off_by_two_elixir','≥ 2')],**pct)
    _panel(a[7],'Elixir MAE by generation rate',data,
           [('elixir_mae_by_rate.'+k,k) for k in ('1x','2x','3x')],smooth=False)
    _panel(a[8],'Elixir MAE by true amount',data,
           [('elixir_mae_by_amount.'+k,label) for k,label in zip(('low','medium','high'),('< 3','3 to < 7','≥ 7'))],
           smooth=False)
    return fig


def _value(train, data, probe, status):
    fig,a = _canvas(3,3,'Value and final outcome',status,5.3,3.15)
    _panel(a[0],'Explained variance  ·  online',train,[('ppo.actor_value_explained_variance','Actor'),
           ('critic.critic_value_explained_variance','Critic')],refs=[0])
    _panel(a[1],'Value cross-entropy',train,[('ppo.value','Actor'),('critic.online_main','Critic'),
           ('critic.replay_main','Replay')])
    _panel(a[2],'Final score BCE  ·  replay',train,[('critic.replay_win_loss','Labeled positions')])
    _panel(a[3],'Terminal replay  ·  positions',train,[('replay_size','Stored')],
           right=[('replay_inserted','New'),('replay_samples','Used')],fmt=',.0f',rfmt=',.0f')
    _panel(a[4],'Critic positions used for outcome BCE',train,[('critic.outcome_label_fraction','Fraction')],fmt='.2%')
    _panel(a[5],'Replay Brier  ·  lower is better',train,[('critic.replay_brier','Replay')],refs=[.25])
    for ax,key,title in [(a[6],'actor_critic_mae','Actor vs Critic MAE'),(a[7],'outcome_brier','Outcome Brier')]:
        _panel(ax,title+'  ·  fixed',data,[(key,'Overall')]+[(key+'_by_stage.'+k,t) for k,t in
               zip(('early','middle','late'),('< 60 s','60–120 s','120 s +'))],smooth=False)
    bins = probe.get('calibration')
    if bins:
        ax = a[8]
        ax.plot([0,1],[0,1],ls='--',color=REFERENCE)
        ax.scatter([b['predicted'] for b in bins],[b['observed'] for b in bins],color=COLORS[0],
                   s=[15+200*b['samples']/probe['valid_decisions'] for b in bins])
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted score',ylabel='Observed score')
        _heading(ax,'Calibration  ·  latest fixed positions')
    else:
        _empty(a[8],'Calibration','Awaiting fixed trajectories')
    return fig


def _optimization(data, status, cfg):
    split = any(data.get(f'ppo.{k}_clip_fraction') for k in ('wait','card','tile'))
    fig,a = _canvas(4 if split else 3,3,'Optimization and safeguards',status,5.3,3.15)
    for i,name in enumerate(('joint','action','tile')):
        limit = cfg.get(f'ppo_{name}_kl_limit')
        _panel(a[i],name.title()+' KL  ·  minibatch peaks',data,
               [(f'before.{i}','Pre-step'),(f'after.{i}','Post-step'),(f'initial_policy_kl.{i}','Initial')],
               refs=[limit] if limit else [],smooth=False)
    _panel(a[3],'PPO steps and dropped tail',data,[('ppo_planned_steps','Planned'),('actor_steps','Kept')],
           right=[('ppo_rollback_fraction','Dropped')],fmt=',.0f',rfmt='.1%',smooth=False)
    gradients = [('ppo.gradient_clip_fraction','Actor grad'),('critic.gradient_clip_fraction','Critic grad')]
    if split:
        _panel(a[4],'Gradient clipping  ·  optimizer steps',data,gradients,fmt='.1%')
        _panel(a[9],'Joint ratio outside clip range',data,[('ppo.clip_fraction','All free'),
               ('ppo.wait_clip_fraction','WAIT')],fmt='.2%')
        _panel(a[10],'Card plays  ·  joint ratio',data,[('ppo.card_clip_fraction','Card + tile')],fmt='.2%')
        _panel(a[11],'Card plays  ·  conditional tile ratio',data,[('ppo.tile_clip_fraction','Tile')],fmt='.2%')
    else:
        _panel(a[4],'Clipping frequency',data,[('ppo.clip_fraction','Ratio'), *gradients],fmt='.1%')
    _panel(a[5],'Gradient norm before clipping',data,[('ppo.grad_norm','Actor'),('critic.grad_norm','Critic')],
           refs=[cfg['max_grad_norm']] if cfg.get('max_grad_norm') else [])
    exploration = [('card_uniform_kl_weight','Card KL'), ('card_entropy_weight','Card H'),
                   ('tile_entropy_weight','Tile H')]
    _panel(a[6],'Learning rate and exploration weights',data,[('lr','Actor'),('critic_lr','Critic')],
           right=[(k,n) for k,n in exploration if data.get(k) and any(_xy(data,k)[1])],
           fmt='.2e',rfmt='.2e',smooth=False,styles=('-','-','-','--',':'))
    _aux_loss(a[7], data)
    if cfg.get('aux_grad_every'):
        _panel(a[8],'Gradient cosine vs policy',data,[(k+'.cosine',n) for k,n in
               zip(('opp_deck','opp_cycle','opp_elixir','value','self_cycle'),('Deck','Cycle','Elixir','Value','Own order'))],
               refs=[0],smooth=False)
    else:
        _panel(a[8],'Rollbacks  ·  cumulative',data,[('rollback.ppo','PPO'),('rollback.ppg','PPG'),
               ('rollback.critic','Critic'),('rollback.nonfinite','Nonfinite')],fmt=',.0f',smooth=False)
    return fig


def _regularization(data, status, cfg):
    terms = [('fast','emagnet_kl','Fast EMA'), ('slow','slow_emagnet_kl','Slow EMA'),
             ('old','old_policy_kl','Rollout')]
    if not data.get('control.beta'):
        fig, a = _canvas(1, 2, 'EMAgnet regularization', status, 6.5, 3.65)
        for _, key, _ in terms[:2]:
            weight = cfg.get(key.removesuffix('_kl')+'_weight')
            if weight and data.get('ppo.'+key):
                for x, y in zip(*_xy(data,'ppo.'+key)):
                    _append(data,'ppo.weighted_'+key,float(x),float(y*weight))
        _panel(a[0], 'EMA to policy  ·  pre-step KL', data,
               [('ppo.'+k, label) for _, k, label in terms[:2]], fmt='.2e')
        _panel(a[1], 'Weighted KL losses', data,
               [('ppo.weighted_'+k, label) for _, k, label in terms[:2]], fmt='.2e')
        return fig
    fig, a = _canvas(3, 3, 'Policy regularization', status, 5.3, 3.15)
    for i, (_, key, name) in enumerate(terms):
        _panel(a[i], name+' to policy  ·  pre-step KL', data, [('ppo.'+key, 'Mean')], fmt='.2e')
    _panel(a[3], 'Weighted KL losses', data,
           [('ppo.weighted_'+k, label) for _, k, label in terms], fmt='.2e')
    for index, key, title in ((4,'norm','Weighted gradient norm'),(5,'cosine','Gradient cosine vs policy'),
                              (8,'ratio','Gradient norm relative to policy')):
        _panel(a[index], title+'  ·  post-PPO', data,
               [('reg.'+name+'.'+key, label) for name, _, label in terms],
               refs=[0] if key=='cosine' else [], smooth=False, fmt='.2%' if key=='ratio' else '.3g')
    target, tolerance = cfg.get('ppo_kl_target',0), cfg.get('ppo_kl_tolerance',0)
    if target:
        a[6].axhspan(target*(1-tolerance), target*(1+tolerance), color=COLORS[1], alpha=.16)
    _panel(a[6],'Joint KL  ·  final minibatch',data,
           [('control.final_kl','Post-step'), ('control.window_median','Median'), ('control.target','Target')],
           fmt='.2e', styles=('-','-','--'), smooth=False)
    _panel(a[7],'Rollout KL coefficient',data,[('control.beta','Beta used')],smooth=False)
    return fig


def _pfsp(data, latest, status, cfg):
    fig, a = _canvas(3, 3, 'Adaptive PFSP', status, 5.5, 3.35)
    _panel(a[0],'History share  ·  environment slots',data,
           [('pfsp.target','Target'),('pfsp.fraction','Set'),('history_fraction','Actual')],
           refs=[cfg[k] for k in ('pfsp_min_frac','pfsp_max_frac') if k in cfg],
           fmt='.1%', smooth=False, styles=(':','--','-'))
    _panel(a[1],'History share  ·  learner decisions',data,[('history_learner_fraction','Actual')],
           fmt='.1%', smooth=False)
    _panel(a[2],'Available opponents',data,[('pool_size','Pool')],fmt=',.0f',smooth=False)
    _panel(a[3],'Completed pairs  ·  last 100 updates',data,[('pfsp.score','Score')],
           right=[('pfsp.pairs','Pairs')],fmt='.1%',rfmt=',.0f',refs=[.5],smooth=False)
    _panel(a[4],'Score by selection mode  ·  last 100',data,
           [('pfsp.'+k+'.score',k.title()) for k in ('uniform','hard','balanced')],
           fmt='.1%',refs=[.5],smooth=False)
    _panel(a[5],'Hard opponents  ·  score',data,
           [('pfsp.expected_hard_score','Expected now'),('pfsp.hard.score','Last 100')],
           fmt='.1%',refs=[.5],smooth=False)
    _panel(a[6],'Opponent age at draw  ·  updates',data,
           [(f'pfsp.age{i}',k) for i,k in enumerate(('< 100','100–499','500+'))],fmt='.1%')
    versions = ((latest.get('league') or {}).get('pfsp_opponents') or {})
    scores = defaultdict(lambda: array('d'))
    for v in sorted(versions,key=int):
        if versions[v].get('mass'):
            _append(scores, 'score', int(v), versions[v].get('score'))
    _panel(a[7],'Current estimates by opponent',scores,[('score','Score')],
           xlabel='Snapshot update',fmt='.1%',refs=[.5],smooth=False)
    _panel(a[8],'Score by deck  ·  decayed',data,[('deck.'+k,v) for k,v in DECK_LABELS.items()],
           fmt='.1%',refs=[.5],smooth=False)
    return fig


def _performance(data, evaluation, probe, status):
    fig,a = _canvas(3,3,'Throughput and cost',status,5.3,3.15)
    _panel(a[0],'Decisions per training second',data,[('training_frames_per_second','Learner'),
           ('all_player_decisions_per_second','Both sides'),('free_decisions_per_second','Free')],fmt=',.0f')
    _panel(a[1],'Seconds per update',data,[('wall_s','Total'),('rollout_s','Collect'),
           ('target_s','Targets'),('commit_s','Save + misc')])
    _panel(a[2],'Optimizer time  ·  seconds',data,[('ppo_s','PPO'),('critic_s','Critic'),('ppg_s','PPG')])
    _panel(a[3],'Peak GPU memory  ·  GiB',data,[('peak_allocated_gib','Allocated'),('peak_reserved_gib','Reserved')])
    evaluation['probe_seconds'] = probe.get('seconds',[])
    _panel(a[4],'Evaluation time  ·  seconds',evaluation,[('match_seconds','Match'),
           ('elo_seconds','Elo'),('probe_seconds','Probes')],smooth=False)
    _panel(a[5],'Historical opponents',data,[('pool_size','Pool'),('oldest_pair_age','Age (u)')],
           right=[('normal_score','Score')],rfmt='.1%')
    _panel(a[6],'Frozen inference  ·  work per update',data,[('frozen_inference_rows','Rows')],
           right=[('frozen_inference_calls','Calls')],fmt=',.0f',rfmt=',.0f')
    _panel(a[7],'Frozen inference  ·  batching',data,[('opponent_batch','Rows per call')],
           right=[('graph_hit_rate','Graph hits')],rfmt='.1%')
    expired = ([('expired_age_pairs','Timeout'), ('expired_overflow_pairs','Overflow')]
               if data.get('expired_age_pairs') else [('expired_pairs','Expired')])
    _panel(a[8],'Faults and dropped pairs',data,[('faults','Engine'),('nonfinite','Nonfinite'),
           ('fault_pairs','Fault pairs'),*expired],fmt=',.0f',smooth=False,columns=3)
    return fig


def _ppg(data, status):
    fig, a = _canvas(2, 2, 'Auxiliary phase and shared PPO gradients', status, 6.5, 3.4)
    _panel(a[0], 'KL to frozen post-PPO policy', data, [('kl.0','Action'),('kl.1','Tile')], smooth=False)
    _panel(a[1], 'Accepted PPG steps per phase', data, [('ppg_steps','Accepted')],
           right=[('rollback.ppg','Cumulative rollbacks')], smooth=False)
    _panel(a[2], 'PPG losses before weighting', data,
           [('ppg.opp_deck','Deck'),('ppg.opp_cycle','Cycle'),('ppg.opp_elixir','Elixir'),
            ('ppg.value','Value'),('ppg.dynamics','Forecast')])
    _panel(a[3], 'Weighted sum of PPO auxiliary gradients', data, [('combined.ratio','Norm / policy norm')],
           right=[('combined.cosine','Cosine vs policy')], fmt='.1%', rrefs=[0], smooth=False)
    return fig


def _dynamics(data, status):
    phase = 'ppg' if data.get('ppg.dynamics') else 'ppo'
    fig, a = _canvas(2, 2, 'Public board prediction  ·  '+phase.upper()+' samples', status, 6.5, 3.4)
    horizons = ((2,'0.50 s'), (4,'1.00 s'), (5,'1.25 s'), (6,'1.50 s'), (8,'2.00 s'),
                ('play','Play'), ('wait','Wait'))
    _panel(a[0], 'Error reduction vs copying the board', data,
           [(f'{phase}.dynamics_gain_{k}', label) for k, label in horizons], refs=[0], fmt='.1%')
    _panel(a[1], 'Squared error per board', data,
           [(phase+'.dynamics','Forecast'), (phase+'.dynamics_copy','Copy')],
           right=[(phase+'.dynamics_linear','Linear field extrapolation')])
    _panel(a[2], 'Pairs per '+phase.upper()+' phase', data,
           [(f'{phase}.dyn_count_{k}', label) for k, label in horizons], fmt=',.0f')
    if phase == 'ppg':
        _panel(a[3], 'KL to frozen post-PPO policy', data, [('kl.0','Action'),('kl.1','Tile')], smooth=False)
    else:
        _panel(a[3], 'Shared gradients before weighting', data, [('dynamics.norm','Forecast norm')],
               right=[('dynamics.cosine','Cosine vs PPO')], rrefs=[0], smooth=False)
    return fig


def plot_run(run_dir, *, output_dir=None, joint_fit=None):
    folder = Path(run_dir).resolve()
    output = _output(output_dir or folder)
    if (folder/'runs').is_dir() and not (folder/'metrics.jsonl').is_file():
        arms = [p for p in sorted((folder/'runs').iterdir()) if (p/'metrics.jsonl').is_file()]
        if arms:
            paths = []
            for p in arms:
                paths.extend(plot_run(p, output_dir=output/'runs'/p.name, joint_fit=joint_fit))
            if (folder/'autoelo/results.json').is_file():
                paths.extend(plot_autoelo(output/'autoelo', json.loads((folder/'autoelo/results.json').read_bytes())))
            return paths
    for target in (folder/'autoelo', folder):
        if (target/'results.json').exists():
            return plot_autoelo(output if output_dir else target, json.loads((target/'results.json').read_bytes()))
    data, latest, elapsed = _training_data(folder)
    cfg = _plot_config(folder)
    evaluation, report = _evaluation_data(folder, latest['update'])
    probes, last = _probes(folder, latest['update'])
    joint = _joint_points(folder, joint_fit, latest['update']) if joint_fit else None
    status = _status(latest, elapsed, cfg, joint)
    with rc_context(STYLE):
        outputs = [_save(renderer(*args),output,renderer.__name__[1:]+'.png') for renderer,args in (
            (_overview,(folder,data,latest,evaluation,status,cfg,joint)),
            (_strength,(folder,data,latest,evaluation,report,status,cfg,joint)),
            (_behavior,(data,latest,status)),(_belief,(data,probes,status)),
            (_value,(data,probes,last,status)),(_optimization,(data,status,cfg)),
            (_performance,(data,evaluation,probes,status)))]
        if any(data.get('casts.'+k) for k in SPELL_GROUPS):
            outputs.append(_save(_spells(data, status), output, 'spells.png'))
        if data.get('control.beta') or data.get('ppo.emagnet_kl') or data.get('ppo.slow_emagnet_kl'):
            outputs.append(_save(_regularization(data, status, cfg), output, 'regularization.png'))
        if data.get('pfsp.fraction'):
            outputs.append(_save(_pfsp(data, latest, status, cfg), output, 'pfsp.png'))
        if data.get('ppg_steps'):
            outputs.append(_save(_ppg(data, status), output, 'ppg.png'))
        if data.get('ppo.dynamics') or data.get('ppg.dynamics'):
            outputs.append(_save(_dynamics(data, status), output, 'dynamics.png'))
        return outputs


def plot_autoelo(folder, result):
    folder = _output(folder)
    rows = result['timeline']
    arms = list(dict.fromkeys(r['arm'] for r in rows))
    hardware = {r['arm']:r['gpu'] for r in rows if r.get('gpu')}
    last = {r['arm']:(r['update'],r.get('frames')) for r in rows}
    final = set(last.values())
    status = (f"{len(arms)} arm{'s' if len(arms)!=1 else ''}   ·   {len(rows)} policies   ·   "
              f"{len(result.get('matches', []))} paired comparisons   ·   Mean Elo 1,000")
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
