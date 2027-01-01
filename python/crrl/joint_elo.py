"""Online paired Bradley–Terry ratings, jointly refitted from measured edges.

The origin is a policy digest, never an estimated number carried from an earlier
fit. Historical versions in eval_metrics.jsonl remain valid as-of that update.
"""
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import autoelo
from .env.schema import ROOT
from .eval_suite import _entries, check_seeds
from .global_elo import _key, _protocol
from .provenance import lease
from .publication import observation_from_manifest
from .training import checkpoint as cp


def _policy(directory, update):
    return directory/'policies'/f'actor_u{update:06d}.npz'


def _raw(directory, edge):
    name = edge['cache']
    if len(name) != 69 or not name.endswith('.json') or any(c not in '0123456789abcdef' for c in name[:-5]):
        raise ValueError('Invalid Elo cache name')
    return directory/f"u{edge['update']:06d}"/'cache_v2'/name


@lru_cache(maxsize=8192)
def _digest(path, version):
    return cp.digest(path)


def _checked(path, expected):
    # Avoid re-reading every historical policy on each evaluation. A fresh
    # process verifies every byte, as does any inode/content/metadata change.
    try:
        s = path.stat()
    except FileNotFoundError as exc:
        raise ValueError(f'Missing Elo history or policy at {path}') from exc
    if _digest(path,(s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns)) != expected:
        raise ValueError(f'Changed Elo history or policy digest at {path}')


def _verify(directory, protocol):
    doc = json.loads((directory/'joint.json').read_bytes())
    digest = doc.pop('digest')
    if digest != _key(doc) or doc['protocol'] != protocol:
        raise ValueError('Joint Elo protocol or history digest mismatch')
    updates = [item['update'] for item in doc['snapshots']]
    if (not updates or updates[0]!=0 or updates!=sorted(set(updates))
            or doc['ladder_id']!=_key(dict(protocol=protocol,origin=doc['origin']))
            or [p['update'] for p in doc['timeline']]!=updates):
        raise ValueError('Invalid joint Elo timeline')
    for item in doc['snapshots']:
        path = _policy(directory,item['update'])
        _checked(path,item['sha256'])
        _checked(path.with_suffix('.json'),item['manifest'])
    for edge in doc['matches']:
        _checked(_raw(directory,edge),edge['cache_sha256'])
        check_seeds(protocol['seed'],len(edge['pair_scores']))
    return dict(doc,digest=digest)


def _context(cfg):
    budget = cfg.elo_pairs+2*cfg.elo_skip_pairs
    check_seeds(cfg.elo_seed,budget)
    check_seeds(cfg.eval_seed,cfg.eval_pairs)
    if max(cfg.eval_seed,cfg.elo_seed) < min(cfg.eval_seed+cfg.eval_pairs,cfg.elo_seed+budget):
        raise ValueError('Elo and bot evaluation seeds overlap')
    protocol = dict(_protocol(cfg),format='paired-joint-bt-v1',seed=cfg.elo_seed,
                    prior_games=autoelo.DEFAULTS['prior_games'])
    reference = None
    if cfg.elo_reference:
        reference = _verify((ROOT/cfg.elo_reference/'elo').resolve(),protocol)
        if reference['reference_digest'] or len(reference['snapshots']) < 2:
            raise ValueError('Use a standalone joint reference run with at least one evaluation')
        if reference['origin'] != reference['snapshots'][0]['sha256']:
            raise ValueError('Invalid reference origin')
    settings = dict(protocol=protocol,reference_digest=reference and reference['digest'],
                    every=cfg.elo_reference_every,previous=cfg.elo_pairs,skip=cfg.elo_skip_pairs,
                    bootstrap=cfg.elo_bootstrap)
    return protocol,reference,_key(settings)


def fingerprint(cfg):
    """Pin the source run, matching protocol and sampling budget at train startup."""
    return _context(cfg)[2]


def _fit(labels, records, origin, *, seed, draws, prior):
    """Shared opening indices preserve covariance across all edges and both legs.

    Every edge uses a prefix of the same physical openings. Stratify at the
    observed prefix boundaries so each edge keeps exactly its original budget.
    """
    labels = list(dict.fromkeys(labels))
    index = {name:i for i,name in enumerate(labels)}
    if origin not in index:
        raise ValueError('Missing joint Elo origin')
    n = len(labels)
    graph = [set() for _ in labels]
    left,right = np.empty((2,len(records)),dtype=int)
    scores = []
    for k,record in enumerate(records):
        a,b = record['left'],record['right']
        if a not in index or b not in index or a==b or index[b] in graph[index[a]]:
            raise ValueError('Unknown, self or repeated joint Elo edge')
        i,j = index[a],index[b]
        left[k],right[k] = i,j
        graph[i].add(j)
        graph[j].add(i)
        x = np.asarray(record['pair_scores'],dtype=np.float64)
        if x.ndim!=1 or not len(x) or not np.isin(x,[0.,.25,.5,.75,1.]).all():
            raise ValueError('Invalid paired opening scores')
        scores.append(x)
    reached,stack = set(),[index[origin]]
    while stack:
        i = stack.pop()
        if i not in reached:
            reached.add(i)
            stack.extend(graph[i]-reached)
    if len(reached)!=n:
        raise ValueError('Cannot fit disconnected joint Elo histories')
    lengths = np.array([len(s) for s in scores],dtype=int)
    wins = np.zeros((1+draws,len(records)))
    wins[0] = [2*s.sum() for s in scores]
    rng = np.random.default_rng(seed)
    start = 0
    for stop in np.unique(lengths):
        size = stop-start
        ix = np.flatnonzero(lengths>=stop)
        block = np.stack([scores[i][start:stop] for i in ix])
        counts = rng.multinomial(size,np.full(size,1./size),size=draws)
        wins[1:,ix] += 2*(counts @ block.T)
        start = stop
    out = autoelo._ratings(n,left,right,2*lengths,wins,prior)
    out -= out[:,[index[origin]]]
    ci = np.quantile(out[1:],[.025,.975],axis=0).T
    return {name:dict(rating=float(out[0,i]),ci95=ci[i].tolist()) for i,name in enumerate(labels)}


def _schedule(cfg, history, external, candidate, played):
    """Spend a single fixed pair budget on at most three distinct opponents."""
    new = candidate['sha256']
    unavailable = {new}
    for game in played:
        if new in (game['left'],game['right']):
            unavailable.update((game['left'],game['right']))
    result = []
    def choose(pool, target, source):
        choices = (p for p in pool if p['sha256'] not in unavailable)
        selected = min(choices,key=lambda p:(abs(p['update']-target),-p['update']),default=None)
        if selected:
            result.append((source,selected))
            unavailable.add(selected['sha256'])

    update = candidate['update']
    choose(history,update,'local')
    bridge = bool(external and len(history)==1 and history[0]['sha256']!=external[0]['sha256'])
    choose(history,.75*update,'local')
    if external and (bridge or len(history)%cfg.elo_reference_every==0):
        # A different random initialization must be connected on the first
        # measurement, even before the periodic external comparisons begin.
        choose(external,0 if bridge else update,'reference')
    if len(result)<3:
        choose(history,.5*update,'local')
    if not result:
        return []
    amounts = [cfg.elo_pairs+(3-len(result))*cfg.elo_skip_pairs]+[cfg.elo_skip_pairs]*(len(result)-1)
    return [(source,opponent,n) for (source,opponent),n in zip(result,amounts)]


def _measure(cfg, directory, protocol, current, schedule):
    if not schedule:
        return [],dict(simulated_games=0,cache_hits=0)
    u = current['update']
    sources = {'local':directory}
    if cfg.elo_reference:
        sources['reference'] = ROOT/cfg.elo_reference/'elo'
    selected = [('local',current)]+[(source,p) for source,p,_ in schedule]
    entries = _entries([f"{p['sha256']}={_policy(sources[source],p['update'])}" for source,p in selected])
    for _,p in selected:
        if any(entries[p['sha256']][k]!=p[k] for k in ('manifest','update','sha256')):
            raise ValueError('Joint Elo policy changed while loading')
    budgets = {(current['sha256'],p['sha256']):n for _,p,n in schedule}
    settings = dict(autoelo.DEFAULTS,seed=cfg.elo_seed,pairs=max(budgets.values()),
                    temperature=cfg.eval_temperature,precision=protocol['precision'],
                    workers=cfg.elo_workers,pool_envs=cfg.elo_pool_envs)
    result = autoelo._matches(directory/f'u{u:06d}',entries,list(budgets),[],settings,protocol['rules'],
                              None,edge_pairs=budgets)
    if result is None:
        raise RuntimeError('Interrupted Elo evaluation')
    records,_,performance = result
    for record,(source,opponent,count) in zip(records,schedule,strict=True):
        record.pop('sides')
        record.update(update=u,source=source,opponent_update=opponent['update'],pairs=count)
        record['cache_sha256'] = cp.digest(_raw(directory,record))
    return records,performance


def _advance(cfg,directory,doc,reference,current):
    external = reference['snapshots'] if reference else []
    previous = reference['matches'] if reference else []
    schedule = _schedule(cfg,doc['snapshots'],external,current,previous+doc['matches'])
    records,perf = _measure(cfg,directory,doc['protocol'],current,schedule)
    doc['snapshots'].append(current)
    doc['matches'].extend(records)
    ratings = _fit([p['sha256'] for p in external+doc['snapshots']],previous+doc['matches'],doc['origin'],
                   seed=cfg.elo_seed,draws=cfg.elo_bootstrap,prior=doc['protocol']['prior_games'])

    def timeline(snapshots):
        return [dict(p,**ratings[p['sha256']]) for p in snapshots]
    doc.update(timeline=timeline(doc['snapshots']),reference_timeline=timeline(external))
    # Commit only after all edges and the complete joint fit. On interruption
    # the previous graph survives, completed new edges are reusable by digest.
    cp.atomic(directory/'joint.json',cp.canonical(dict(doc,digest=_key(doc))))
    return perf


def measure_joint(cfg, folder, candidate, update, rows, expected_id):
    """Resume from the last complete graph, including any pending bot-only rows."""
    start = perf_counter()
    directory = (Path(folder)/'elo').resolve()
    if Path(candidate).resolve()!=_policy(directory,update) or update<=0:
        raise ValueError('Expected a published positive-update Elo candidate')
    protocol,ref,identity = _context(cfg)
    if expected_id is not None and identity!=expected_id:
        raise ValueError('Elo reference changed after training started')
    with lease(directory):
        if (directory/'joint.json').exists():
            doc = _verify(directory,protocol)
            if doc['identity']!=identity:
                raise ValueError('Elo settings or reference changed during this run')
            prior_digest = doc.pop('digest')
        else:
            zero = _entries([f"origin={_policy(directory,0)}",f"candidate={candidate}"])['origin']
            autoelo.packet_protocol([cfg.profile, zero['architecture']])
            if zero['update']!=0:
                raise ValueError('Invalid initial Elo snapshot')
            origin = ref['origin'] if ref else zero['sha256']
            doc = dict(protocol=protocol,identity=identity,origin=origin,
                       ladder_id=_key(dict(protocol=protocol,origin=origin)),
                       reference_digest=ref and ref['digest'],
                       snapshots=[{k:zero[k] for k in ('update','sha256','manifest')}],matches=[])
            prior_digest = None

        last = doc['snapshots'][-1]['update']
        if update < last:
            raise ValueError('Cannot rewind an Elo history')
        history = {r['update']:r for r in rows if r['update']<=update}
        published = {p['update']:p['sha256'] for p in doc['snapshots']}
        for u,row in history.items():
            point = row.get('global_elo')
            if u in published and row.get('actor_sha256',published[u])!=published[u]:
                raise ValueError('Bot and Elo snapshots differ')
            if point and (point.get('ladder_id')!=doc['ladder_id'] or u>last
                          or point.get('sha256')!=published.get(u)
                          or u==last and point.get('joint_sha256')!=prior_digest):
                raise ValueError('Elo history does not match the recorded evaluations')

        pending = sorted({update,*history} - published.keys())
        if pending and pending[0]<=last:
            raise ValueError('Missing earlier Elo evaluation')
        simulated = hits = 0
        for u in pending:
            path = _policy(directory,u)
            current = dict(update=u,sha256=cp.digest(path),manifest=cp.digest(path.with_suffix('.json')))
            metadata = json.loads(path.with_suffix('.json').read_bytes())
            observation_from_manifest(metadata)
            autoelo.packet_protocol([cfg.profile, metadata['profile']])
            if (metadata['update']!=u or metadata['npz_sha256']!=current['sha256']
                    or u in history and history[u]['actor_sha256']!=current['sha256']):
                raise ValueError('Bot and Elo snapshots differ')
            stats = _advance(cfg,directory,doc,ref,current)
            simulated += stats['simulated_games']
            hits += stats['cache_hits']

        point = doc['timeline'][-1]
        records = [r for r in doc['matches'] if r['update']==update]
        if not pending:
            stats = {}
            hits = len(records)
        rates = {r['sha256']:r['rating'] for r in doc['timeline']+doc['reference_timeline']}
        opponents = [dict(name=r['source'],update=r['opponent_update'],sha256=r['right'],
                          rating=rates[r['right']],**{k:r[k] for k in
                            ('pairs','wins','draws','losses','score','cache')}) for r in records]
        return dict(point,ladder_id=doc['ladder_id'],origin=doc['origin'],joint_sha256=_key(doc),
                    timeline=doc['timeline'],reference_timeline=doc['reference_timeline'],
                    seed=cfg.elo_seed,pairs=sum(r['pairs'] for r in records),bootstrap=cfg.elo_bootstrap,
                    opponents=opponents,edges=len(doc['matches'])+(len(ref['matches']) if ref else 0),
                    saturated=bool(records) and all(r['score'] in (0.,1.) for r in records),
                    performance=dict(stats,simulated_games=simulated,cache_hits=hits),seconds=perf_counter()-start)
