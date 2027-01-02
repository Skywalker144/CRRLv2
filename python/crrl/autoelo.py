"""Paired checkpoint comparisons, a joint sparse Elo fit and full final cross-play."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from time import perf_counter
from itertools import combinations
import json
import math
import re
from pathlib import Path

import numpy as np

from .evaluation import (BLOCK, MAX_REPLAY_STREAMS, RECURRENT_BLOCK, RECURRENT_EXECUTOR, SAMPLER,
                         packet_protocol, play_pooled, summary_counts)
from .env.decks import CLASSIC6, POOLS, fixed, sample_pair
from .env.schema import Observation, match_protocol
from .publication import observation_from_manifest
from .models.registry import profile_name
from .models.apex_deploy import temperatures
from .profiles import output_dir, read_sections
from .provenance import fingerprints, lease, matches_planned_config
from .solvers import bradley_terry_elo, solve_projected_replicator_dynamics, solve_symmetric_nash
from .training import checkpoint as cp

DEFAULTS = dict(pairs=8, seed=7301, stride=1, neighbors=1, final_cross=True,
                temperature='standard', prd_exploration_gamma=.4, prior_games=2., match_by='update',
                skip_strides='', anchor_first=False, precision='bf16_compensated',
                pool_envs=256, workers=16, recurrent_streams=MAX_REPLAY_STREAMS,
                bootstrap=1000, deck_matrix_pairs=0,
                stratified_decks=True, cross_milestones='',
                eval_pool='', eval_deck='', eval_exclude7='', eval_exclude8='')

EVAL_KEYS = ('eval_pool', 'eval_deck', 'eval_exclude7', 'eval_exclude8')


@dataclass(frozen=True)
class EvalSpec:
    pool: str
    deck: str
    exclude7: bool
    exclude8: bool

    @classmethod
    def resolve(cls, settings, arms=()):
        configs = [a['config'] for a in arms]
        views = [Observation(**{k:c[k] for k in asdict(Observation()) if k in c}) for c in configs]
        if views:
            match_protocol(views)
            packet_protocol((c['profile'] for c in configs if 'profile' in c),
                            seatwise_views=settings.get('seatwise_views', False))
        explicit = settings.get('eval_pool')
        if explicit and len(set(views)) > 1:
            raise ValueError('Cross-pool evaluation requires identical Observation contracts')
        if not explicit and len({tuple(c[k] for k in ('pool','deck','exclude7','exclude8'))
                                 for c in configs}) != 1:
            raise ValueError('Mismatched evaluation pools')
        first = configs[0] if configs else {}
        pool = explicit or first['pool']
        deck = settings.get('eval_deck') or ('xbow' if explicit else first['deck'])

        def flag(key):
            override = settings.get('eval_'+key)
            if override:
                return override == 'true'
            return pool not in ('fixed', 'classic6') if explicit else first[key]

        return cls(pool, deck, flag('exclude7'), flag('exclude8'))


def _strides(cfg):
    raw = cfg.get('skip_strides','').strip()
    if not raw:
        return range(1,1+cfg['neighbors'])
    jumps = sorted(set(map(int,raw.split(','))))
    if jumps[0]<1:
        raise ValueError('Expected positive skip_strides')
    return jumps


def _milestones(cfg):
    raw = cfg.get('cross_milestones','').strip()
    points = set(map(int,raw.split(','))) if raw else set()
    if any(u<0 for u in points):
        raise ValueError('Expected nonnegative cross_milestones')
    return points


def _validate(cfg):
    if type(cfg.get('seatwise_views', False)) is not bool:
        raise ValueError('seatwise_views must be a boolean')
    if type(cfg.get('recurrent_cuda_graphs',True)) is not bool:
        raise ValueError('recurrent_cuda_graphs must be a boolean')
    streams = cfg.get('recurrent_streams', MAX_REPLAY_STREAMS)
    if type(streams) is not int or not 1 <= streams <= MAX_REPLAY_STREAMS:
        raise ValueError(f'recurrent_streams must be an integer in [1, {MAX_REPLAY_STREAMS}]')
    _strides(cfg)
    _milestones(cfg)
    for key in EVAL_KEYS:
        value = cfg.get(key)
        value = '' if value is None else str(value).strip().strip('"').strip("'").lower()
        choices = POOLS if key == 'eval_pool' else CLASSIC6 if key == 'eval_deck' else ('true','false')
        if value and value not in choices:
            raise ValueError(f'Invalid {key}')
        cfg[key] = value
    if (not 0<=cfg['seed']<=2**64-max(cfg['pairs'],36*cfg['deck_matrix_pairs'])
            or min(cfg['pairs'],cfg['stride'],cfg['pool_envs'],cfg['workers'])<1
            or cfg['workers']>128 or min(cfg['bootstrap'],cfg['deck_matrix_pairs'],cfg['neighbors'])<0
            or cfg['precision'] not in ('bf16_train','bf16_compensated')
            or not 0<=cfg['prd_exploration_gamma']<=1 or not 0<cfg['prior_games']<math.inf
            or cfg['match_by'] not in ('update','elapsed')):
        raise ValueError('Invalid AutoElo schedule')
    temperatures(cfg['temperature'])
    return cfg


def load_evaluation(path):
    schema = {'evaluation': {k:type(v) for k,v in DEFAULTS.items()}}
    schema['evaluation']['recurrent_cuda_graphs'] = bool
    schema['evaluation']['seatwise_views'] = bool
    source, sections, _ = read_sections(path, 'eval.cfg', schema)
    cfg = DEFAULTS | sections['evaluation']
    return _validate(dict(cfg, config=str(source)))


def _history(arm):
    folder = Path(arm['run_dir'])
    doc = json.loads((folder/'config.json').read_bytes())
    body = {k:doc[k] for k in ('config','hashes','origin')}
    if sha256(cp.canonical(body)).hexdigest()!=doc['run_id']:
        raise ValueError('Arm configuration mismatch')
    if not matches_planned_config(doc['config'], arm['config']):
        raise ValueError('Arm configuration mismatch')
    _, head = cp.load(folder/'checkpoints', config=doc['config'],
                      hashes=dict(doc['hashes'],run_id=doc['run_id']), verify_only=True)
    times = {0:0.}
    frames = {0:0}
    gpu = None
    elapsed = 0.
    with (folder/'metrics.jsonl').open() as stream:
        for line in stream:
            if not line.endswith('\n'):
                break
            row = json.loads(line)
            if row['update']>head['update']:
                break
            if (row['run_id']!=doc['run_id'] or row['update']!=len(times)
                    or not 0<=row['wall_s']<math.inf):
                raise ValueError('Discontinuous arm history')
            elapsed += row['wall_s']
            times[row['update']] = elapsed
            frames[row['update']] = row.get('frames')
            if row['update']==1:
                gpu = (row.get('collector') or {}).get('gpu')
                match = re.search(r'RTX\s*(\d{4})',gpu or '',re.I)
                if match:
                    gpu = match[1]
    if len(times) != head['update'] + 1:
        raise ValueError('Missing committed training rows')
    entries = []
    directory = folder/'policies'
    expected = Observation(**{k:doc['config'][k] for k in asdict(Observation()) if k in doc['config']})
    files = {p.with_suffix('.json') for p in directory.glob('actor_u*') if p.suffix in ('.json','.npz')}
    for file in files:
        path = file.with_suffix('.npz')
        u = int(file.stem.removeprefix('actor_u'))
        if u>head['update']:
            continue
        if not file.is_file() or not path.is_file():
            raise ValueError(f'Incomplete policy {path}')
        raw = file.read_bytes()
        meta = json.loads(raw)
        obs = observation_from_manifest(meta)
        if (obs != expected or meta['profile'] != profile_name(doc['config']['profile']) or
                type(meta['update']) is not int or
                meta['update'] != u or meta['npz_sha256'] != cp.digest(path) or u not in times):
            raise ValueError(f'Invalid published policy {path}')
        entries.append(dict(arm=arm['name'], update=u, elapsed=times[u], frames=frames[u], gpu=gpu, path=str(path),
                            sha256=meta['npz_sha256'], manifest=sha256(raw).hexdigest(), observation=asdict(obs),
                            architecture=meta['profile'], layout_sha256=meta['layout_sha256']))
    entries.sort(key=lambda e:e['update'])
    updates = {e['update'] for e in entries}
    if len(updates) != len(entries):
        raise ValueError('Duplicate published update')
    if not entries:
        raise ValueError('No committed policies')
    expected = {0,head['update']}
    for field in ('snapshot_every','checkpoint_every','eval_every'):
        step = arm['config'].get(field)
        if step:
            expected.update(range(step,head['update'],step))
    if expected-updates:
        raise ValueError(f'Missing published updates {sorted(expected-updates)}')
    return entries


def selection(plan, settings):
    entries, histories, edges = {}, [], set()

    def connect(x, y):
        if x != y:
            edges.add(tuple(sorted((x,y))))

    for arm in plan['arms']:
        all_rows = _history(arm)
        rows = all_rows[::settings['stride']]
        if rows[-1]!=all_rows[-1]:
            rows.append(all_rows[-1])
        history = []
        for row in rows:
            name = f"{arm['name']}@{row['update']}"
            entries[name] = row
            history.append(name)
        histories.append(history)
        jumps = _strides(settings)
        for i, first in enumerate(history):
            if settings.get('anchor_first'):
                connect(first,history[0])
            for step in jumps:
                if i+step >= len(history):
                    break
                connect(first,history[i+step])
    field = settings['match_by']
    milestones = _milestones(settings)
    for x,y in combinations(histories,2):
        for a in x:
            if entries[a]['update'] in milestones:
                for b in y:
                    if entries[b]['update'] in milestones:
                        connect(a,b)
        for a,b in ((x,y),(y,x)):
            for name in a:
                nearby = min(b, key=lambda k:(abs(entries[k][field]-entries[name][field]),entries[k]['update']))
                connect(name, nearby)
    finals = [h[-1] for h in histories]
    if settings['final_cross']:
        for x,y in combinations(finals,2):
            connect(x,y)
    # Reject disconnected timelines before paying for the first game.
    adjacency = {name: set() for name in entries}
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    seen, stack = set(), finals[:1]
    while stack:
        name = stack.pop()
        if name not in seen:
            seen.add(name)
            stack.extend(adjacency[name] - seen)
    if len(seen) != len(entries):
        raise ValueError('Disconnected AutoElo schedule. Increase neighbors or adjust stride.')
    return entries, sorted(edges), finals


def _ratings(n,left,right,games,wins,prior):
    """Batched BT Newton solves on scheduled edges with one fixed reference logit.

    The Hessian is the weighted graph Laplacian. Removing its last row/column
    fixes the translation nullspace. Test the score directly, avoiding loss
    subtraction near convergence on large histories.
    """
    from scipy.special import expit
    if n==1:
        return np.full((len(wins),1),1000.)
    count = games+prior
    incidence = np.zeros((len(left),n))
    edges = np.arange(len(left))
    incidence[edges,left],incidence[edges,right] = 1.,-1.
    ids = np.arange(n)
    ratings = np.zeros((len(wins),n))
    for start in range(0,len(wins),64):
        x = ratings[start:start+64]
        success = wins[start:start+64]+prior/2
        h = np.zeros((len(x),n,n))
        for _ in range(64):
            prob = expit(x[:,left]-x[:,right])
            score = (success-count*prob) @ incidence
            if np.max(np.abs(score)) < 1e-9:
                break
            h[:,left,right] = h[:,right,left] = -count*prob*(1.-prob)
            h[:,ids,ids] = 0
            h[:,ids,ids] = -h.sum(2)
            step = np.linalg.solve(h[:,:-1,:-1],score[:,:-1,None])[...,0]
            x[:,:-1] += step/np.maximum(1.,np.max(np.abs(step),axis=1,keepdims=True)/2)
        else:
            raise RuntimeError('BT score failed to converge')
    return 1000.+400./np.log(10)*(ratings-ratings.mean(1,keepdims=True))


def fit(entries, records, finals, settings):
    labels = list(entries)
    index = {k:i for i,k in enumerate(labels)}
    left,right = np.empty((2,len(records)),dtype=int)
    reps = settings.get('bootstrap',0)
    rng = np.random.default_rng(settings['seed'])
    games = np.empty(len(records))
    wins = np.empty((1+reps,len(records)))
    for k,m in enumerate(records):
        left[k],right[k] = index[m['left']],index[m['right']]
        games[k] = m['games']
        wins[0,k] = m['wins']+.5*m['draws']
        if reps:
            scores = np.asarray(m['pair_scores'])
            if 2*len(scores)!=games[k] or 2*scores.sum()!=wins[0,k]:
                raise ValueError('Invalid paired scores')
            wins[1:,k] = rng.choice(scores,(reps,len(scores))).sum(axis=1)*2
    ratings = _ratings(len(labels),left,right,games,wins,settings['prior_games'])
    elo,samples = ratings[0],ratings[1:]
    result = dict(settings=settings, labels=labels, matches=records, elo=elo.tolist(),
                  timeline=[dict(entries[name],label=name,elo=float(elo[index[name]])) for name in labels])
    if reps:
        result['elo_ci95'] = np.quantile(samples,[.025,.975],axis=0).T.tolist()
        for row,ci in zip(result['timeline'],result['elo_ci95']):
            row['elo_ci95'] = ci
    if settings['final_cross'] and len(finals)>1:
        ids = [index[name] for name in finals]
        sub = np.ix_(ids,ids)
        g,w = np.zeros((2,len(labels),len(labels)))
        g[left,right] = g[right,left] = games
        w[left,right],w[right,left] = wins[0],games-wins[0]
        g,w = g[sub],w[sub]
        if (g+np.eye(len(ids))<=0).any():
            raise ValueError('Missing final match')
        rates = np.divide(w,g,out=np.full_like(w,.5),where=g>0)
        prd = solve_projected_replicator_dynamics(rates, exploration_gamma=settings['prd_exploration_gamma'])
        result['final']=dict(labels=finals,win_rates=rates.tolist(),games=g.tolist(),
                             elo=bradley_terry_elo(w,g,prior_games=settings['prior_games']).tolist(),
                             nash=solve_symmetric_nash(rates).as_dict(),prd=prd.as_dict())
    return result


def _edge_counts(games, specs, core):
    # A paired opening swaps policy owners, leaving decks in physical seat order.
    sides = [dict(effective_plays=0, accepted_cards=0, stale_rejected=0, same_slot=0,
                  stale_same_slot=0, archetypes={}) for _ in range(2)]
    for g, (_, _, _, decks) in zip(games, specs):
        for seat, owner in enumerate((g['blue'], g['red'])):
            row = sides[owner]
            row['effective_plays'] += g['plays'][seat]
            row['stale_rejected'] += g['stale_by_seat'][seat]
            for k in ('accepted_cards', 'same_slot', 'stale_same_slot'):
                row[k] += g[k][seat]
            if core:
                key = str(decks[seat].archetype_id)
                bucket = row['archetypes'].setdefault(key, dict(wins=0, draws=0, losses=0))
                outcome = g['winner'] * (1 if seat == 0 else -1)
                bucket[{1:'wins', 0:'draws', -1:'losses'}[outcome]] += 1
    return sides


def _summaries(records, core):
    from collections import Counter
    totals, archetypes = {}, {}
    for record in records:
        for name, row in zip((record['left'], record['right']), record['sides']):
            counts = totals.setdefault(name, Counter())
            counts.update({k:v for k,v in row.items() if k != 'archetypes'})
            if core:
                buckets = archetypes.setdefault(name, {str(i):Counter(wins=0, draws=0, losses=0)
                                                       for i in range(8)})
                for key, scores in row['archetypes'].items():
                    buckets[key].update(scores)
    for row in totals.values():
        # Delayed masks were checked before submission, and all other rejections abort.
        n = row['eligible_non_wait_intents'] = row['effective_plays'] + row['stale_rejected']
        row['r_stale'] = row['stale_rejected']/n if n else None
        row['same_slot_repeat_rate'] = row['same_slot']/n if n else None
    for buckets in archetypes.values():
        buckets['overall'] = {k:sum(row[k] for row in buckets.values()) for k in ('wins','draws','losses')}
        for row in buckets.values():
            n = row['games'] = row['wins'] + row['draws'] + row['losses']
            row['score'] = (row['wins'] + .5*row['draws'])/n if n else None
            row['win_rate'] = row['wins']/n if n else None
    return dict(diagnostics=totals, archetypes=archetypes)


def _compare(folder, key, specs, games=None):
    """One immutable cache record per edge (or per final deck sweep)."""
    file = folder/'cache_v2'/(sha256(cp.canonical(key)).hexdigest()+'.json')
    write = games is not None
    if not write:
        if not file.exists():
            return None
        doc = json.loads(file.read_bytes())
        if (not isinstance(doc,dict) or doc.get('key')!=key or not isinstance(doc.get('games'),list)
                or doc.get('digest')!=sha256(cp.canonical(doc['games'])).hexdigest()):
            raise ValueError('Invalid cached match digest')
        games = doc['games']
    if len(games)!=len(specs):
        raise ValueError('Incomplete cached match')
    for i,(g,(blue,red,seed,decks)) in enumerate(zip(games,specs)):
        if ((g['blue'],g['red'],g['seed']) != (blue,red,seed)
                or g['decks'] != [list(d.card_ids) for d in decks]
                or g['winner'] not in (-1,0,1) or not 0 < g['tick'] <= 8000
                or len(g['plays']) != 2 or any(type(p) is not int or not 0<=p<=1600 for p in g['plays'])
                or type(g['state_hash']) is not int):
            raise ValueError('Invalid cached game')
        for field in ('stale_by_seat', 'same_slot', 'stale_same_slot', 'accepted_cards'):
            if len(g[field]) != 2 or any(type(v) is not int or not 0 <= v <= 1600 for v in g[field]):
                raise ValueError('Invalid seat diagnostics')
        if sum(g['stale_by_seat']) != g['stale_rejected']:
            raise ValueError('Invalid stale count')
        if key['kind']=='edge' and i%2 and g['state_hash']!=games[i-1]['state_hash']:
            raise ValueError('Paired opening drift')
    if write:
        cp.atomic(file,cp.canonical(dict(key=key, games=games,digest=sha256(cp.canonical(games)).hexdigest())))
    if key['kind'] != 'edge':
        return games
    sides = _edge_counts(games, specs, key['rules']['pool'] == 'core80')
    return dict(cache=file.name, games=len(games), sides=sides, **summary_counts(games))


def _matrix(games, pairs):
    labels = list(CLASSIC6)
    cells = [[None]*6 for _ in labels]
    for g in games:
        i,j = g['blue'],g['red']
        if cells[i][j] is None:
            cells[i][j] = dict(wins=0,draws=0,losses=0)
        cells[i][j][{1:'wins',0:'draws',-1:'losses'}[g['winner']]] += 1
    for row in cells:
        for c in row:
            if c:
                c['score'] = (c['wins']+.5*c['draws'])/pairs
    return dict(labels=labels,pairs=pairs,cells=cells)


def _openings(cfg,rules):
    rng = np.random.default_rng(cfg['seed'])
    count = cfg['pairs']
    if rules['pool']!='classic6' or not cfg['stratified_decks']:
        return [sample_pair(rng=rng,**rules) for _ in range(count)]
    decks = [fixed(name,exclude7=rules['exclude7'],exclude8=rules['exclude8']) for name in CLASSIC6]
    rows = []
    while len(rows)<count:
        # Stratify evaluation by all 36 ordered pairs. Every six openings
        # include one mirror, matching the independent training marginals.
        cross = [(a,b) for a in decks for b in decks if a is not b]
        rng.shuffle(cross)
        for i, j in enumerate(rng.permutation(len(decks))):
            block = cross[i*5:i*5+5] + [(decks[j],decks[j])]
            rng.shuffle(block)
            rows.extend(block)
    return rows[:count]


def _matches(folder,entries,edges,finals,cfg,rules,stopping,*,edge_pairs=None):
    from .env.engine import library
    from .eval_suite import check_seeds
    # Variable edge budgets share opening prefixes and one pooled GPU launch.
    if edge_pairs is not None and (set(edge_pairs)!=set(edges) or any(
            type(n) is not int or not 1<=n<=cfg['pairs'] for n in edge_pairs.values())):
        raise ValueError('Invalid per-edge match budget')
    sweep = 36*cfg['deck_matrix_pairs'] if rules['pool']=='classic6' and finals else 0
    check_seeds(cfg['seed'], max(cfg['pairs'],sweep), allow_holdout=cfg.get('holdout_evaluation',False))
    names = list(entries)
    ids = {name:i for i,name in enumerate(names)}
    views = [Observation(**e['observation']) for e in entries.values()]
    protocol = match_protocol(views)
    protocol.update(packet_protocol((e['architecture'] for e in entries.values()),
                                    seatwise_views=cfg.get('seatwise_views', False)))
    common = dict(diagnostics_version=2, abi=fingerprints(), engine=cp.digest(library()), **views[0].versions, **protocol, rules=rules,
                  seed=cfg['seed'], temperature=cfg['temperature'], precision=cfg['precision'],
                  sampler=SAMPLER, block=BLOCK, stratified_decks=cfg['stratified_decks'])
    def identity(name):
        item = {k:entries[name].get(k) for k in
                ('sha256','manifest','observation','architecture','layout_sha256')}
        item['recurrent_block'] = RECURRENT_BLOCK
        item['recurrent_executor'] = RECURRENT_EXECUTOR if cfg.get('recurrent_cuda_graphs',True) else 'eager'
        return item
    openings = _openings(cfg,rules)
    paired = [(i,1-i,cfg['seed']+k,d) for k,d in enumerate(openings) for i in (0,1)]
    count = cfg['deck_matrix_pairs'] if rules['pool']=='classic6' else 0
    decks = [fixed(name, exclude7=rules['exclude7'], exclude8=rules['exclude8'])
             for name in CLASSIC6] if count else []
    ordered = ((i,j) for i in range(6) for j in range(6) for _ in range(count))
    sweep = [(i,j,cfg['seed']+k,(decks[i],decks[j])) for k,(i,j) in enumerate(ordered)]
    tasks = [(a,b) for a,b in edges]+([(a,) for a in finals] if count else [])
    pending, done, jobs = {}, {}, []
    for task in tasks:
        edge = len(task)==2
        pairs = cfg['pairs'] if edge else count
        if edge and edge_pairs is not None:
            pairs = edge_pairs[task]
        specs = paired[:2*pairs] if edge else sweep
        key = dict(common, kind='edge' if edge else 'deck_matrix', pairs=pairs,
                   identity=[identity(n) for n in task],
                   openings=sha256(cp.canonical([[s,*[list(d.card_ids) for d in ds]] for _,_,s,ds in specs])).hexdigest())
        cached = None if cfg.get('force_recompute') else _compare(folder,key,specs)
        if cached is not None:
            done[task] = cached
            continue
        pending[task] = key, specs, {}
        for k,(blue,red,seed,ds) in enumerate(specs):
            actors = (ids[task[blue]],ids[task[red]]) if edge else (ids[task[0]],)*2
            jobs.append(dict(task=task,index=k,actors=actors,seed=seed,decks=ds,blue=blue,red=red))
    hits = len(done)
    start = perf_counter()
    def complete(job, result):
        task,i = job['task'],job['index']
        key,specs,games = pending[task]
        games[i] = dict(result,seed=job['seed'],blue=job['blue'],red=job['red'],
                        decks=[list(d.card_ids) for d in job['decks']])
        if len(task)==2 and (i^1) in games and games[i^1]['state_hash']!=result['state_hash']:
            raise ValueError('Paired opening drift')
        if len(games)==len(specs):
            done[task] = _compare(folder,key,specs,[games[k] for k in range(len(specs))])
            del pending[task]
            cp.atomic(folder/'PROGRESS.md', f"# AutoElo\n\nCompleted {len(done)} of {len(tasks)} batches.\n".encode())
    stats = (play_pooled(list(entries.values()), jobs, cfg, complete, stopping) or {}) if jobs else {}
    elapsed = perf_counter()-start
    if pending:
        return None
    records = [dict(left=a,right=b,**done[a,b]) for a,b in edges]
    matrices = {a:_matrix(done[a,],count) for a in finals} if count else {}
    return records,matrices,dict(cache_hits=hits, simulated_games=len(jobs), seconds=elapsed,
                                 games_per_second=len(jobs)/max(elapsed,1e-9),sampler=SAMPLER,block=BLOCK,**stats)


def run_autoelo(work_dir=None, config=None, dry_run=False, *, plan=None, stopping=None,
                run_dir=None, pool_envs=None, workers=None):
    from .plotting import plot_autoelo
    if run_dir is not None:
        paths = run_dir if isinstance(run_dir,(list,tuple)) else [run_dir]
        specs = [str(p) for p in paths]
        if any(path.endswith('.npz') for path in specs):
            # Standalone snapshots have no training history or implicit training pool.
            from .eval_suite import _entries, check_seeds
            if not work_dir or not all(path.endswith('.npz') for path in specs):
                raise ValueError('Use only [NAME=]POLICY.npz and supply --work-dir')
            settings = load_evaluation(config) if config else DEFAULTS.copy()
            settings['eval_pool'] = settings['eval_pool'] or 'core80'
            for key,value in (('pool_envs',pool_envs),('workers',workers)):
                if value is not None:
                    settings[key] = value
            _validate(settings)
            check_seeds(settings['seed'],max(settings['pairs'],36*settings['deck_matrix_pairs']))
            rules = asdict(EvalSpec.resolve(settings))
            entries = _entries(paths, seatwise_views=settings.get('seatwise_views', False))
            chosen = entries,list(combinations(entries,2)),list(entries)
            if dry_run:
                return dict(settings=settings,rules=rules,selection=chosen)
            protocol = match_protocol(Observation(**e['observation']) for e in entries.values())
            return rate_policies(output_dir('.',work_dir)/'autoelo',*chosen,settings,rules,protocol,
                                 stopping=stopping)
        sources = [Path(p).resolve() for p in specs]
        names = [p.name for p in sources]
        if not sources or len(set(names))!=len(sources):
            raise ValueError('Expected distinct run directory names')
        if len(sources)==1:
            source = sources[0]
            work_dir = work_dir or source.parent/(names[0]+'_ratings')
        elif not work_dir:
            raise ValueError('Supply --work-dir for joint histories')
        arms = [dict(name=name,run_dir=str(p),config=json.loads((p/'config.json').read_bytes())['config']) for name,p in zip(names,sources)]
        plan = dict(arms=arms,evaluation=DEFAULTS,work_dir=str(Path(work_dir).resolve()))
    elif config and (Path(config).name == 'exp.cfg' or Path(config).match('exp_*.cfg')
                     or (Path(config)/'exp.cfg').is_file()):
        from .experiment import experiment_plan
        plan = experiment_plan(config,work_dir)
        work_dir,config = plan['work_dir'],None
    if work_dir is None:
        raise ValueError('Supply --run-dir, --work-dir or an experiment --config')
    root = output_dir(config or '.',work_dir)
    folder = root/'autoelo'
    manifest = root/'plan.json'
    if run_dir is None:
        if manifest.exists():
            saved = json.loads(manifest.read_bytes())
            if plan and saved != plan:
                raise ValueError('Experiment plan changed')
            plan = saved
        elif plan is None or not dry_run:
            raise ValueError('Missing experiment plan.json')
    if str(root)!=plan['work_dir']:
        raise ValueError('Experiment path changed')
    settings = load_evaluation(config) if config else plan['evaluation']
    if not settings or not plan['arms']:
        raise ValueError('Missing AutoElo settings or arms')
    settings = DEFAULTS | settings
    if pool_envs is not None:
        settings['pool_envs'] = pool_envs
    if workers is not None:
        settings['workers'] = workers
    _validate(settings)
    rules = asdict(EvalSpec.resolve(settings, plan['arms']))
    protocol = match_protocol(Observation(**{k:a['config'][k] for k in asdict(Observation()) if k in a['config']})
                              for a in plan['arms'])
    if dry_run and run_dir is None and not manifest.exists():
        return dict(settings=settings, rules=rules, arms=plan['arms'], work_dir=str(root))
    entries,edges,finals = selection(plan,settings)
    if dry_run:
        return dict(settings=settings,rules=rules,selection=(entries,edges,finals))
    return rate_policies(folder, entries, edges, finals, settings, rules, protocol,
                         stopping=stopping, plot=plot_autoelo)


def rate_policies(folder, entries, edges, finals, settings, rules, protocol, *,
                  stopping=None, plot=None):
    layout = packet_protocol((e['architecture'] for e in entries.values()),
                             seatwise_views=settings.get('seatwise_views', False))
    protocol = {**protocol, **layout}
    with lease(folder):
        measured = _matches(folder,entries,edges,finals,settings,rules,stopping)
        if measured is None:
            return dict(interrupted=True)
        records,matrices,stats = measured
        result = fit(entries,records,finals,settings)
        result.update(deck_matrix=matrices,performance=stats,rules=rules,
                      **_summaries(records, rules['pool'] == 'core80'), **protocol)
        if settings.get('holdout_evaluation'):
            result['holdout_evaluation'] = True
        cp.atomic(folder/'results.json',cp.canonical(result))
        _report(folder,result)
        if plot:
            plot(folder,result)
        return result


def _report(folder,result):
    cfg = result['settings']
    perf = result['performance']
    lines = ['# AutoElo','',f"D{result['command_delay_ticks']} · "
             f"{result['rules']['pool']} · {cfg['precision']} · {cfg['temperature']} · seed {cfg['seed']}",
             '',f"{len(result['matches'])} comparisons · {cfg['pairs']} openings each · {cfg['bootstrap']} paired bootstrap draws",
             '',f"{perf['simulated_games']} new games in {perf['seconds']:.2f} s · "
             f"{perf['games_per_second']:.2f} games/s · {perf['cache_hits']} cache hits",
             '', 'Elo is centered at 1000. Both legs of each opening are resampled together within each edge.',
             '', '| Arm | GPU | Update | Frames | Training seconds | Joint BT Elo | elo_ci95 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in result['timeline']:
        ci = ', '.join(f'{x:.2f}' for x in row.get('elo_ci95', []))
        lines.append(f"| {row['arm']} | {row.get('gpu') or '—'} | {row['update']} | "
                     f"{row.get('frames')} | {row['elapsed']:.3f} | {row['elo']:.2f} | [{ci}] |")
    if 'final' in result:
        end = result['final']
        finals = end['labels']
        lines += ['', '## Final cross-play', '', '| Policy | '+' | '.join(finals)+' | Nash | PRD |',
                  '|---|'+'---:|'*(len(finals)+2)]
        for i,name in enumerate(finals):
            lines.append(f'| {name} | '+' | '.join(f'{v:.1%}' for v in end['win_rates'][i])+
                         f" | {end['nash']['weights'][i]:.4f} | {end['prd']['weights'][i]:.4f} |")
        lines += ['', f"Nash duality gap {end['nash']['duality_gap']:.3g} · PRD exploitability {end['prd']['max_exploit']:.3g}"]
        if np.all(np.asarray(end['win_rates']) == .5):
            lines += ['', 'All final scores are tied. Every mixture is a Nash equilibrium.']
    def pct(x):
        return 'N/A' if x is None else f'{x:.2%}'

    lines += ['', '## Paired games', '',
              'Repeats count consecutive decisions with the same non-WAIT slot. Both rates use eligible non-WAIT intents.',
              '', '| Policy | Intents | Stale | Stale rate | Repeat rate | Stale repeats | Accepted | Cards |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,d in result['diagnostics'].items():
        lines.append(f"| {name} | {d['eligible_non_wait_intents']} | {d['stale_rejected']} | {pct(d['r_stale'])} | "
                     f"{pct(d['same_slot_repeat_rate'])} | {d['stale_same_slot']} | {d['effective_plays']} | {d['accepted_cards']} |")
    for name,buckets in result['archetypes'].items():
        lines += ['', f'## Core80 · {name}', '', '| Own archetype | Games | W/D/L | Win rate | Score |',
                  '|---|---:|---:|---:|---:|']
        for key,r in buckets.items():
            lines.append(f"| {key} | {r['games']} | {r['wins']}/{r['draws']}/{r['losses']} | "
                         f"{pct(r['win_rate'])} | {pct(r['score'])} |")
    for name,m in result['deck_matrix'].items():
        lines += ['',f'## Classic6 · {name}', '', 'Blue rows vs red columns. Cells show W/D/L and mean score.',
                  '', '| Deck | '+' | '.join(m['labels'])+' |','|---|'+'---:|'*6]
        for d,row in zip(m['labels'],m['cells']):
            cells = [f"{c['wins']}/{c['draws']}/{c['losses']} ({c['score']:.1%})" if c else 'N/A' for c in row]
            lines.append(f"| {d} | "+' | '.join(cells)+' |')
    cp.atomic(folder/'REPORT.md', ('\n'.join(lines)+'\n').encode())
