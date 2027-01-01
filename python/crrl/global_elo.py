"""Protocol-isolated online joint ratings and explicitly calibrated frozen ladders."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import autoelo
from .env.schema import ROOT
from .eval_suite import _entries, check_seeds
from .models.registry import A1
from .provenance import fingerprints, lease
from .solvers import bradley_terry_elo
from .training import checkpoint as cp


def _protocol(cfg):
    if cfg.observation != A1:
        raise ValueError('Elo ladders require Player View, 20 command ticks and 5 reaction ticks')
    return dict(format='paired-bt-v2-strict-joint', rules=dict(pool=cfg.pool, deck=cfg.deck,
                exclude7=cfg.exclude7, exclude8=cfg.exclude8), temperature=cfg.eval_temperature,
                sampling_temperatures=list(autoelo.temperatures(cfg.eval_temperature)),
                observation=asdict(A1), **A1.versions, precision='bf16_compensated',
                sampler=autoelo.SAMPLER, recurrent=autoelo.RECURRENT_EXECUTOR,
                block=autoelo.BLOCK, abi={k:v for k,v in fingerprints().items() if k not in ('torch','algorithm')},
                stratified_decks=True, classic6_mirrors=True, **autoelo.packet_protocol([cfg.profile]))


def _measure(folder, cfg, protocol, entries, edges, seed, pairs):
    check_seeds(seed, pairs)
    settings = dict(autoelo.DEFAULTS, seed=seed, pairs=pairs, temperature=cfg.eval_temperature,
                    precision=protocol['precision'], pool_envs=cfg.elo_pool_envs, workers=cfg.elo_workers)
    # Queue all edges in one engine run. The opening, seats and RNG stay independent of batching.
    records, _, perf = autoelo._matches(folder, entries, edges, [], settings, protocol['rules'], None)
    return records, perf


def _key(doc):
    return sha256(cp.canonical(doc)).hexdigest()


def _observations(records, seed, draws):
    # All edges in the batch share the same openings, including both legs.
    scores = np.array([r['pair_scores'] for r in records], dtype=np.float64)
    if scores.ndim != 2 or not np.isin(scores, [0., .25, .5, .75, 1.]).all():
        raise ValueError('Malformed opening scores')
    n = scores.shape[1]
    index = np.random.default_rng(seed).integers(n, size=(draws, n))
    return 2*np.vstack((scores.sum(1), scores[:,index].sum(2).T)), 2*n


def _anchor_ratings(names, records, seed, draws, prior):
    # Fit only observed edges. Fix the middle anchor to 1000 in every resample.
    n = len(names)
    left, right = np.array([(names.index(r['left']), names.index(r['right'])) for r in records]).T
    counts, games = _observations(records, seed, draws)
    totals, points = np.zeros((2,n,n))
    totals[left,right] = totals[right,left] = games
    points[left,right], points[right,left] = counts[0], games-counts[0]
    point = bradley_terry_elo(points, totals, sparse=True, prior_games=prior)
    samples = autoelo._ratings(n, left, right, np.full(len(records),games), counts[1:], prior)
    ratings = np.vstack((point,samples))
    return ratings - ratings[:,[n//2]] + 1000.


def _check_calibration_seeds(cfg, seed, pairs):
    check_seeds(seed,pairs)
    span = cfg.elo_pairs+(2*cfg.elo_skip_pairs if cfg.elo_ladder=='joint' else 0)
    ranges = [(cfg.elo_seed,span),(cfg.eval_seed,cfg.eval_pairs)]
    if cfg.probe_games:
        ranges.append((cfg.probe_seed,cfg.probe_games))
    for other,n in ranges:
        check_seeds(other,n)
        if max(seed,other)<min(seed+pairs,other+n):
            raise ValueError('Calibration and evaluation openings overlap')


def calibrate(cfg, policies, work_dir, seed, pairs, dry_run=False):
    """Publish a self-contained ladder. An existing calibration is immutable."""
    _check_calibration_seeds(cfg,seed,pairs)
    protocol = _protocol(cfg)
    names = [f'anchor{i}' for i in range(len(policies))]
    entries = _entries([f'{name}={path}' for name,path in zip(names,policies)])
    autoelo.packet_protocol([cfg.profile, *(e['architecture'] for e in entries.values())])
    if len({e['sha256'] for e in entries.values()}) != len(entries) or len(entries) < cfg.elo_neighbors:
        raise ValueError('Supply distinct snapshots in order of increasing expected strength')
    edges = list(zip(names,names[1:]))
    plan = dict(protocol=protocol, seed=seed, pairs=pairs, edges=edges, games=2*pairs*len(edges))
    if dry_run:
        return dict(plan, entries=entries)
    with lease(work_dir) as folder:
        manifest = folder/'ladder.json'
        if manifest.exists():
            raise FileExistsError('Choose a new work directory for a new Elo scale')
        owners = []
        for name,entry in entries.items():
            src = Path(entry['path'])
            for ext,key in (('.npz','sha256'),('.json','manifest')):
                raw = src.with_suffix(ext).read_bytes()
                if sha256(raw).hexdigest() != entry[key]:
                    raise ValueError('Anchor changed during calibration')
                cp.atomic(folder/(name+ext), raw)
            entry['path'] = str(folder/(name+'.npz'))
            owners.append({k:entry[k] for k in ('arm','update','sha256','manifest','architecture')})
        records, perf = _measure(folder,cfg,protocol,entries,edges,seed,pairs)
        prior = autoelo.DEFAULTS['prior_games']
        scores = [{k:r[k] for k in ('left','right','pair_scores')} for r in records]
        fit = _anchor_ratings(names, scores, seed, cfg.elo_bootstrap, prior)
        body = dict(plan, anchors=owners, scores=scores, prior_games=prior)
        doc = dict(id=_key(body), calibration=body, elo=fit[0].tolist(),
                   ci95=np.quantile(fit[1:], [.025,.975], axis=0).T.tolist(), performance=perf)
        cp.atomic(folder/'calibration.json',cp.canonical(records))
        cp.atomic(manifest, cp.canonical(doc))
        return dict(id=doc['id'], elo=doc['elo'], ci95=doc['ci95'], performance=perf)


def load_ladder(cfg, *, verify_all=False):
    """Pin the rules, calibration and both files of every anchor before opening a run."""
    folder = (ROOT/cfg.elo_ladder).resolve()
    doc = json.loads((folder/'ladder.json').read_bytes())
    body = doc['calibration']
    if doc['id'] != _key(body) or body['protocol'] != _protocol(cfg):
        raise ValueError('Elo calibration or protocol mismatch')
    _check_calibration_seeds(cfg,body['seed'],body['pairs'])
    anchors = body['anchors']
    names = [a['arm'] for a in anchors]
    if len(names) < max(2,cfg.elo_neighbors) or names != [f'anchor{i}' for i in range(len(names))]:
        raise ValueError('Invalid ladder size or ordering')
    if verify_all:
        actual = _entries([f'{n}={folder/n}.npz' for n in names])
        for name, expected in zip(names,anchors):
            if any(actual[name][k] != expected[k] for k in expected):
                raise ValueError(f'Changed ladder anchor {name}')
    return doc


def _estimate(opponents, scores, games, prior):
    """Conditional BT estimate. Frozen ratings never move when a new run joins."""
    from scipy.special import expit
    scale = 400/np.log(10)
    lower = opponents.min(1) - 4000.
    upper = opponents.max(1) + 4000.
    successes = (scores + prior/2).sum(1)
    for _ in range(40):
        mid = (lower+upper)/2
        expected = (games+prior)*expit((mid[:,None]-opponents)/scale).sum(1)
        lower = np.where(expected < successes,mid,lower)
        upper = np.where(expected < successes,upper,mid)
    return (lower+upper)/2


def _neighbors(anchors, ratings, target, count, *, prefer_upper=False, exclude=()):
    eligible = [i for i,a in enumerate(anchors) if a['arm'] not in exclude]
    ordered = sorted(eligible,key=lambda i:abs(ratings[i]-target))
    if prefer_upper:
        # The previous policy covers the lower end during early rapid improvement.
        upper = next((i for i in ordered if ratings[i] >= target),None)
        if upper is not None:
            ordered.remove(upper)
            ordered.insert(0,upper)
    return [anchors[i]['arm'] for i in ordered[:count]]


def joint_fingerprint(cfg):
    from .joint_elo import fingerprint
    return fingerprint(cfg)


def measure(cfg, folder, candidate, update, rows, expected_id):
    if cfg.elo_ladder == 'joint':
        from .joint_elo import measure_joint
        return measure_joint(cfg,folder,candidate,update,rows,expected_id)
    start = perf_counter()
    doc = load_ladder(cfg)
    if doc['id'] != expected_id:
        raise ValueError('The frozen Elo ladder changed after training started')
    body = doc['calibration']
    anchors = body['anchors']
    names = [a['arm'] for a in anchors]
    draws = cfg.elo_bootstrap
    ratings = _anchor_ratings(names,body['scores'],body['seed'],draws,body['prior_games'])
    directory = folder/'elo'
    previous = max((r for r in rows if r['update'] < update and 'global_elo' in r),
                   key=lambda r:r['update'],default=None)
    target = ratings[0,0]
    candidate_sha = cp.digest(candidate)
    excluded = {a['arm'] for a in anchors if a['sha256']==candidate_sha}
    paths = [f'candidate={candidate}']
    references = {}
    if previous is not None:
        prev = previous['global_elo']
        if prev['ladder_id'] != expected_id or prev['seed'] != cfg.elo_seed or prev['pairs'] != cfg.elo_pairs:
            raise ValueError('Incompatible previous Elo observation')
        target = prev['rating']
        if cfg.elo_neighbors > 1 and prev['sha256'] != candidate_sha:
            if prev['bootstrap'] != draws:
                raise ValueError('Incompatible Elo bootstrap settings')
            excluded.update(a['arm'] for a in anchors if a['sha256']==prev['sha256'])
            u = previous['update']
            path = directory/f'u{u:06d}'/'samples.json'
            if cp.digest(path) != prev['sample_sha256']:
                raise ValueError('Invalid preceding rating samples')
            references['previous'] = np.asarray(json.loads(path.read_bytes()))
            paths.append(f'previous={directory}/policies/actor_u{u:06d}.npz')
    # Always include a frozen cross-run anchor. On the first evaluation both edges are fixed.
    chosen = _neighbors(anchors,ratings[0],target,cfg.elo_neighbors-len(references),
                        prefer_upper=bool(references), exclude=excluded)
    if not chosen:
        # The two competitors can themselves be the only two ladder policies.
        references.clear()
        paths = paths[:1]
        chosen = [a['arm'] for a in anchors if a['sha256']!=candidate_sha]
    for name in chosen:
        references[name] = ratings[:,names.index(name)]
        paths.append(f'{name}={ROOT/cfg.elo_ladder/name}.npz')
    entries = _entries(paths)
    if entries['candidate']['update'] != update:
        raise ValueError('Elo snapshot update mismatch')
    for name in references:
        ref = prev if name=='previous' else anchors[names.index(name)]
        if any(ref[k] != entries[name][k] for k in ('sha256','manifest')):
            raise ValueError(f'Changed Elo opponent {name}')
    edges = [('candidate',name) for name in references]
    with lease(directory/f'u{update:06d}') as out:
        records, perf = _measure(out,cfg,body['protocol'],entries,edges,cfg.elo_seed,cfg.elo_pairs)
        points, games = _observations(records,cfg.elo_seed,draws)
        # Use identical resampled opening indices across opponents and updates.
        estimates = _estimate(np.stack(list(references.values()),axis=1),points,games,body['prior_games'])
        samples = cp.canonical(estimates.tolist())
        cp.atomic(out/'samples.json',samples)
        cp.atomic(out/'matches.json',cp.canonical(records))
        opponents = [dict(name=r['right'], rating=float(references[r['right']][0]),
                          sha256=entries[r['right']]['sha256'],update=entries[r['right']]['update'],
                          **{k:r[k] for k in ('wins','draws','losses','score','cache')}) for r in records]
        outside = estimates[0] < ratings[0].min() or estimates[0] > ratings[0].max()
        return dict(ladder_id=expected_id, rating=float(estimates[0]),
                    outside_ladder=bool(outside), saturated=all(r['score'] in (0.,1.) for r in records),
                    ci95=np.quantile(estimates[1:],[.025,.975]).tolist(),
                    seed=cfg.elo_seed,pairs=cfg.elo_pairs,bootstrap=draws,opponents=opponents,
                    sample_sha256=sha256(samples).hexdigest(),sha256=entries['candidate']['sha256'],
                    manifest=entries['candidate']['manifest'],performance=perf,seconds=perf_counter()-start)

