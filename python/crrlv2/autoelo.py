"""Paired checkpoint comparisons, a joint sparse Elo fit and full final cross-play."""
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from .evaluation import evaluate, summary_counts
from .models.apex_deploy import temperatures
from .profiles import output_dir, read_sections
from .provenance import fingerprints, lease
from .solvers import bradley_terry_elo, solve_projected_replicator_dynamics, solve_symmetric_nash
from .training import checkpoint as cp

DEFAULTS = dict(pairs=8, seed=7301, stride=1, neighbors=1, final_cross=True,
                temperature='standard', prd_exploration_gamma=.4, prior_games=2., match_by='update')


def load_evaluation(path):
    schema = {'evaluation': {k:type(v) for k,v in DEFAULTS.items()}}
    source, sections, _ = read_sections(path, 'eval.cfg', schema)
    cfg = DEFAULTS | sections['evaluation']
    if (not 0<=cfg['seed']<=2**64-cfg['pairs'] or min(cfg['pairs'],cfg['stride'])<1
            or cfg['neighbors']<0 or not 0<=cfg['prd_exploration_gamma']<=1
            or not 0<cfg['prior_games']<math.inf or cfg['match_by'] not in ('update','elapsed')):
        raise ValueError('Invalid AutoElo schedule')
    temperatures(cfg['temperature'])
    return dict(cfg, config=str(source))


def _history(arm):
    folder = Path(arm['run_dir'])
    doc = json.loads((folder/'config.json').read_bytes())
    if doc['config'] != arm['config']:
        raise ValueError('Arm configuration mismatch')
    _, head = cp.load(folder/'checkpoints', config=arm['config'],
                      hashes=dict(doc['hashes'],run_id=doc['run_id']), verify_only=True)
    times = {0:0.}
    elapsed = 0.
    with (folder/'metrics.jsonl').open() as stream:
        for line in stream:
            if not line.endswith('\n'):
                break
            row = json.loads(line)
            if row['update']>head['update']:
                break
            if row['run_id']!=doc['run_id'] or row['update']!=len(times):
                raise ValueError('Discontinuous arm history')
            elapsed += row['wall_s']
            times[row['update']] = elapsed
    if len(times) != head['update'] + 1:
        raise ValueError('Missing committed training rows')
    entries = []
    for file in (folder/'policies').glob('actor_u*.json'):
        u = int(file.stem.removeprefix('actor_u'))
        if u>head['update']:
            continue
        meta = json.loads(file.read_bytes())
        path = file.with_suffix('.npz')
        if meta['update'] != u or meta['npz_sha256'] != cp.digest(path) or u not in times:
            raise ValueError(f'Invalid published policy {path}')
        entries.append(dict(arm=arm['name'], update=u, elapsed=times[u], path=str(path),
                            sha256=meta['npz_sha256'], manifest=cp.digest(file)))
    entries.sort(key=lambda e:e['update'])
    if not entries or entries[0]['update'] != 0 or entries[-1]['update'] != head['update']:
        raise ValueError('Missing initial or final published policy')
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
        for i, first in enumerate(history):
            for other in history[i+1:i+1+settings['neighbors']]:
                connect(first,other)
    field = settings['match_by']
    for x,y in combinations(histories,2):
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


def _compare(folder, left, right, settings, rules, abi):
    temp = settings['temperature']
    params = dict(pairs=settings['pairs'], seed=settings['seed'], device='cuda', **rules)
    key = dict(params, temperature=temp, abi=abi,
               identity=[[e['sha256'],e['manifest']] for e in (left,right)])
    checksum = sha256(cp.canonical(key)).hexdigest()
    file = folder/'cache'/(checksum+'.json')
    if file.exists():
        record = json.loads(file.read_bytes())
        if record['key'] != key or record['digest'] != sha256(cp.canonical(record['games'])).hexdigest():
            raise ValueError('Invalid cached paired match')
        results = record['games']
    else:
        result = evaluate([f"{temp}@{e['path']}" for e in (left,right)], **params)
        results = result['results']
        cp.atomic(file,cp.canonical(dict(key=key, games=results, digest=sha256(cp.canonical(results)).hexdigest())))
    if len(results) != 2*settings['pairs']:
        raise ValueError('Incomplete paired match')
    for i in range(settings['pairs']):
        a,b = results[2*i:2*i+2]
        if (a['seed'] != settings['seed']+i or a['seed'] != b['seed'] or a['decks'] != b['decks']
                or (a['blue'],a['red'],b['blue'],b['red']) != (0,1,1,0)
                or any(x['winner'] not in (-1,0,1) for x in (a,b))):
            raise ValueError('Pairing or verdict mismatch')
    return dict(cache=file.name,games=len(results),**summary_counts(results))


def fit(entries, records, finals, settings):
    labels = list(entries)
    index = {k:i for i,k in enumerate(labels)}
    wins, games = np.zeros((2,len(labels),len(labels)))
    for match in records:
        i,j=index[match['left']],index[match['right']]
        games[i,j]=games[j,i]=match['games']
        wins[i,j]=match['wins']+.5*match['draws']
        wins[j,i]=match['games']-wins[i,j]
    # Only scheduled edges carry a prior. Missing games must not act like draws.
    elo = bradley_terry_elo(wins,games,prior_games=settings['prior_games'],sparse=True)
    result = dict(settings=settings, labels=labels, matches=records, elo=elo.tolist(),
                  timeline=[dict(entries[name],label=name,elo=float(elo[index[name]])) for name in labels])
    if settings['final_cross']:
        ids = [index[name] for name in finals]
        sub = np.ix_(ids,ids)
        g,w = games[sub],wins[sub]
        if (g+np.eye(len(ids))<=0).any():
            raise ValueError('Missing final match')
        rates = np.divide(w,g,out=np.full_like(w,.5),where=g>0)
        prd = solve_projected_replicator_dynamics(rates, exploration_gamma=settings['prd_exploration_gamma'])
        result['final']=dict(labels=finals,win_rates=rates.tolist(),games=g.tolist(),
                             elo=bradley_terry_elo(w,g,prior_games=settings['prior_games']).tolist(),
                             nash=solve_symmetric_nash(rates).as_dict(),prd=prd.as_dict())
    return result


def run_autoelo(work_dir=None, config=None, dry_run=False, *, plan=None, stopping=None):
    from .plotting import plot_autoelo
    if config and (Path(config).name == 'exp.cfg' or (Path(config)/'exp.cfg').is_file()):
        from .experiment import experiment_plan
        plan = experiment_plan(config, work_dir)
        work_dir, config = plan['work_dir'], None
    if work_dir is None:
        raise ValueError('Supply --work-dir or an experiment --config')
    root = output_dir(config or '.', work_dir)
    folder = root/'autoelo'
    manifest = root/'plan.json'
    if manifest.exists():
        saved = json.loads(manifest.read_bytes())
        if plan and saved != plan:
            raise ValueError('Experiment plan changed')
        plan = saved
    elif plan is None or not dry_run:
        raise ValueError('Missing experiment plan.json')
    settings = load_evaluation(config) if config else plan['evaluation']
    if settings is None or len(plan['arms'])<2:
        raise ValueError('AutoElo requires two arms and evaluation settings')
    if str(root)!=plan['work_dir']:
        raise ValueError('Experiment path changed')
    rules = {k:plan['arms'][0]['config'][k] for k in ('pool','deck','exclude7','exclude8')}
    if any(any(a['config'][k]!=v for k,v in rules.items()) for a in plan['arms']):
        raise ValueError('Mismatched evaluation pools')
    if dry_run:
        if not manifest.exists():
            return dict(settings=settings, arms=plan['arms'], work_dir=str(root))
        return dict(settings=settings, selection=selection(plan,settings))
    with lease(folder):
        entries,edges,finals = selection(plan,settings)
        results = []
        abi = fingerprints()
        for a,b in edges:
            if stopping:
                return dict(interrupted=True, completed=len(results))
            match = _compare(folder,entries[a],entries[b],settings,rules,abi)
            results.append(dict(left=a,right=b,**match))
            cp.atomic(folder/'PROGRESS.md', f"# AutoElo\n\nCompleted {len(results)} of {len(edges)} comparisons.\n".encode())
        result = fit(entries,results,finals,settings)
        cp.atomic(folder/'results.json', cp.canonical(result))
        lines = ['# AutoElo','',f"{len(edges)} comparisons · pairs per comparison {settings['pairs']} · {settings['temperature']}",
                 '', '| Arm | Update | Training seconds | Joint BT Elo |','|---|---:|---:|---:|']
        for r in result['timeline']:
            lines.append(f"| {r['arm']} | {r['update']} | {r['elapsed']:.3f} | {r['elo']:.2f} |")
        if settings['final_cross']:
            end = result['final']
            lines += ['', '## Final cross-play', '', '| Policy | '+' | '.join(finals)+' | Nash | PRD |',
                      '|---|'+'---:|'*(len(finals)+2)]
            for i,name in enumerate(finals):
                lines.append(f'| {name} | '+' | '.join(f'{v:.1%}' for v in end['win_rates'][i])+
                             f" | {end['nash']['weights'][i]:.4f} | {end['prd']['weights'][i]:.4f} |")
            lines += ['', f"Nash duality gap {end['nash']['duality_gap']:.3g} · PRD exploitability {end['prd']['max_exploit']:.3g}"]
            if np.all(np.asarray(end['win_rates']) == .5):
                lines += ['', 'All final scores are tied. Every mixture is a Nash equilibrium.']
        lines += ['', 'Elo is centered at 1000. Draws score 0.5. Short matches are smoke tests only.']
        cp.atomic(folder/'REPORT.md', ('\n'.join(lines)+'\n').encode())
        plot_autoelo(folder,result)
        return result
