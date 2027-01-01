"""Stage 1/2 development arenas. Final holdouts have no entry point here."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

from . import autoelo, eval_suite, evaluation
from .config import TrainConfig
from .env.engine import library
from .env.schema import match_protocol
from .models import registry
from .profiles import output_dir
from .provenance import lease
from .publication import publish
from .training import checkpoint as cp

DIRECTORIES = ('policies',)
POOLS = ('classic6', 'core80')


def _read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def _key(value):
    return sha256(cp.canonical(value)).hexdigest()


def _recorded_config(config):
    """Read archived arm metadata without changing run identity or training inputs."""
    fields = dict(config)
    fields.setdefault('card_uniform_kl_weight', 0.)
    fields.setdefault('self_cycle_weight', 0.)
    fields.setdefault('ppg_self_cycle_weight', 0.)
    for old, new in (('ppo_value_weight', 'actor_value_weight'), ('ppg_value_weight', 'ppg_actor_value_weight'),
                     ('max_pending_pairs_per_slot', 'max_pending_pairs_per_queue')):
        if old in fields:
            if new in fields:
                raise ValueError(f'Ambiguous archived settings: {old}, {new}')
            fields[new] = fields.pop(old)
    return TrainConfig(**fields)


def _export(root, output, update):
    """Read a verified CR-Clean checkpoint without restoring an optimizer or RNG."""
    if not (root/'checkpoints').is_dir():
        raise ValueError(f'No published actor for update {update} in {root}. Supply a published A1 .npz')
    state, info = cp.load(root/'checkpoints',mapped=True)
    if update is not None and info['update'] != update:
        raise ValueError(f'No published actor at u{update} in {root}, checkpoint is u{info["update"]}')
    cfg = _recorded_config(info['config'])
    if cfg.observation != registry.A1:
        raise ValueError('Checkpoint export requires A1')
    hashes = info['hashes']
    options = registry.layout_options(cfg.profile, hashes.get('policy_layout'))
    actor = registry.build(cfg.profile,observation=cfg.observation,enabled_aux=cfg.enabled_aux,
                           idm=bool(cfg.idm_weight),dynamics=cfg.predict_dynamics,**options)
    tree = state['learner']['actor']['p']
    params = registry.parameter_map(actor)
    if (state['learner']['update'] != info['update'] or set(tree) != set(params)
            or any(v.dtype != np.float32 or tuple(params[k].shape)!=v.shape or not np.isfinite(v).all()
                   for k,v in tree.items())):
        raise ValueError('Invalid checkpoint actor')
    registry.load_parameters(actor, tree)
    return publish(output/'exported'/info['key'],actor,info['update'])


def _resolve(arg, update, output):
    spec = str(arg)
    alias, sep, raw = spec.partition('=')
    source = Path(raw if sep else alias).resolve()
    name = alias if sep else source.stem if source.is_file() else source.name
    if not name.strip() or any(c in name for c in '|\r\n'):
        raise ValueError('Expected a nonempty, single-line run alias')
    if source.is_file():
        if source.suffix != '.npz':
            raise ValueError('Supply a run directory or published .npz policy')
        root = source.parent
        if root.name in DIRECTORIES:
            root = root.parent
            if not sep:
                name = root.name
        path = source
    elif source.is_dir():
        root = source
        choices = {}
        for sub in DIRECTORIES:
            for file in (root/sub).glob('actor_u*.npz'):
                m = re.fullmatch(r'actor_u(\d+)',file.stem)
                if not m:
                    continue
                k = int(m[1])
                if update is None or k == update:
                    if k in choices and cp.digest(choices[k])!=cp.digest(file):
                        raise ValueError(f'Ambiguous policy at u{k} in {root}')
                    choices.setdefault(k,file)
        if choices:
            update = max(choices)
            path = choices[update]
        else:
            path = _export(root,output,update)
    else:
        raise FileNotFoundError(source)
    doc = _read(path.with_suffix('.json'))
    if type(doc.get('update')) is not int or doc['update']<0 or (update is not None and doc['update']!=update):
        raise ValueError(f'Missing or mismatched update at {path}')
    return name,root,path


def _purity(config):
    if not config:
        return dict.fromkeys(('Prior','PrivStateAux','PrivCritic','ValueAux','PPG'))
    def yn(flag):
        return 'Yes' if flag else 'No'
    cfg = _recorded_config(config)
    return dict(Prior=yn(cfg.wait_bias_init or cfg.elixir_prior_kl_weight or cfg.full_elixir_leak_weight),
                PrivStateAux=yn(cfg.enabled_aux - {'value'}), PrivCritic='Yes',
                ValueAux=yn('value' in cfg.enabled_aux), PPG=yn(cfg.ppg_every))


def _metadata(root, entry):
    prov = root/'provenance'
    doc = _read(root/'config.json')
    cfg = _read(prov/'effective_config.json') or doc.get('config',{})
    env = _read(prov/'environment.json')
    source = _read(prov/'source_manifest.json').get('source_sha256')
    profile,update = entry['architecture'],entry['update']
    if cfg.get('profile',profile)!=profile:
        raise ValueError(f'Run and policy profiles disagree at {root}')
    if any(k in cfg and cfg[k]!=v for k,v in doc.get('config',{}).items() if k not in ('updates','max_hours')):
        raise ValueError(f'Provenance and run configuration disagree at {root}')
    metrics = root/'metrics.jsonl'
    total = peak = 0.
    faults = rollbacks = nonfinite = seats = 0
    last = {}
    count = 0
    if update and metrics.is_file():
        with metrics.open() as f:
            for line in f:
                row = json.loads(line)
                if row['update']>update:
                    break
                if (row['update']!=count+1 or row.get('profile',profile)!=profile
                        or (doc.get('run_id') and row.get('run_id')!=doc['run_id'])
                        or not 0<row['wall_s']<math.inf):
                    raise ValueError(f'Inconsistent metrics at {metrics}')
                count += 1
                last = row
                total += row['wall_s']
                peak = max(peak,row.get('peak_reserved_gib',0.))
                t = row.get('targets',{})
                seats += t.get('valid_seats',0)
                faults += t.get('engine_faults',t.get('faults',0))
                nonfinite += row.get('collector',{}).get('nonfinite',0)
                rb = row.get('learn',{}).get('rollback',{})
                # nonfinite is a reason counter, already included in its phase.
                rollbacks += sum(rb.get(k,0) for k in ('ppo','ppg','critic'))
                if count==update:
                    break
        if count!=update:
            raise ValueError(f'Incomplete training prefix through u{update} at {root}')
    learn = last.get('learn',{})
    league = last.get('league',{})
    frames = last.get('frames',0 if update==0 else None)
    gpu = env.get('gpu')
    if isinstance(gpu,list):
        gpu = ', '.join(gpu)
    available = bool(last) or update==0
    return dict(profile=profile, update=update, path=entry['path'], sha256=entry['sha256'],
                layout_sha256=entry['layout_sha256'],run_dir=str(root),frames=frames,
                wall_hours=total/3600 if available else None,sec_per_upd=total/count if count else None,
                learner_sps=(seats or frames)/total if total and (seats or frames) else None,
                update_learner_sps=last.get('training_frames_per_second'),peak_vram_gib=peak or None,
                faults=faults if available else None,nonfinite=nonfinite if available else None,
                rollbacks_total=rollbacks if available else None,
                ev_a=learn.get('ppo',{}).get('actor_value_explained_variance'),ev_c=learn.get('critic',{}).get('critic_value_explained_variance'),
                normal_score=league.get('normal_score'),arch_gap=league.get('arch_gap'),
                source_sha256=source, gpu=last.get('collector',{}).get('gpu') or gpu,
                training_pool=cfg.get('pool'), purity=_purity(cfg))


def _cached(folder, spec, force, compute):
    """Check both identity and payload. Never count a partial write as a hit."""
    key = _key(spec)
    cache = folder/key/'cache.json'
    if not force and cache.is_file():
        saved = _read(cache)
        if saved['spec']!=spec or _key(saved['result'])!=saved['digest']:
            raise ValueError(f'Invalid cached result at {cache}')
        return saved['result']
    result = compute(cache.parent)
    cp.atomic(cache,cp.canonical(dict(spec=spec,result=result,digest=_key(result))))
    return result


def _leaderboard(result, anchor):
    rows = {}
    for item in result['timeline']:
        name = item['label']
        wins = draws = losses = 0
        versus = None
        for edge in result['matches']:
            left,right = edge['left'],edge['right']
            if name not in (left,right):
                continue
            w,d,l = edge['wins'],edge['draws'],edge['losses']
            if name==right:
                w,l = l,w
            wins += w
            draws += d
            losses += l
            if anchor and name!=anchor and anchor in (left,right):
                versus = dict(wins=w,draws=d,losses=l,win_rate=w/(w+d+l),score=(w+.5*d)/(w+d+l))
        games = wins+draws+losses
        rows[name] = dict(elo=item['elo'],elo_ci95=item['elo_ci95'],wins=wins,draws=draws,losses=losses,
                          win_rate=wins/games,score=(wins+.5*draws)/games,vs_benchmark=versus,
                          **result['diagnostics'][name])
    return rows


def _arena(folder,entries,edges,anchor,settings,force):
    rules = asdict(autoelo.EvalSpec.resolve(settings))
    def run(_):
        # Share validated edge records across roster revisions in this pool.
        return autoelo.rate_policies(folder,entries,edges,list(entries),
            dict(settings,force_recompute=force),rules,match_protocol([registry.A1]))
    spec = dict(version=1,engine=cp.digest(library()),protocol=asdict(registry.A1),
                sampler=evaluation.SAMPLER,block=evaluation.BLOCK,recurrent_block=evaluation.RECURRENT_BLOCK,
                recurrent_executor=evaluation.RECURRENT_EXECUTOR if settings['recurrent_cuda_graphs'] else 'eager',
                rules=rules,settings=settings,edges=[list(e) for e in edges],
                members=[[k,e['sha256'],e['manifest']] for k,e in entries.items()])
    result = _cached(folder,spec,force,run)
    return dict(leaderboard=_leaderboard(result,anchor),rules=rules,settings=settings,
                matches=result['matches'],deck_matrix=result['deck_matrix'],archetypes=result['archetypes'],
                performance=result['performance'])


def _fmt(x,fmt='.3f'):
    return '—' if x is None else format(x,fmt)


def _pct(value):
    return _fmt(value,'.2%')


def _markdown(report):
    names = report['labels']
    runs = report['runs']
    lines = ['# Stage 1/2 development arena','',
             f"Schedule {report['mode']} · benchmark {report['benchmark'] or '—'} · "
             f"seed {report['seed']} · {report['pairs']} paired openings per matchup · "
             f"{report['precision']} · {report['temperature']}",'',
             '## 1. Run registry, purity and efficiency','',
             'Training time sums committed updates through the selected policy. Throughput uses total valid seats '
             'divided by that time. Peak VRAM is the maximum across those updates. Missing data appears as —.',
             'The privileged Critic uses only the current state at submission.','']
    def table(columns,rows):
        lines.append('| '+' | '.join(columns)+' |')
        lines.append('|'+'---|'*len(columns))
        for row in rows:
            lines.append('| '+' | '.join('—' if x is None else str(x) for x in row)+' |')
        lines.append('')
    table(['Arm','Profile','Update','Frames','Hours','s/update','Seats/s','Peak GiB','GPU','Source','Policy SHA'],
          ([a,m['profile'],
            m['update'],m['frames'],_fmt(m['wall_hours']),_fmt(m['sec_per_upd']),
            _fmt(m['learner_sps'],'.1f'),_fmt(m['peak_vram_gib']),m['gpu'],
            (m['source_sha256'] or '—')[:12],m['sha256'][:12]] for a,m in runs.items()))
    tags = ('Prior','PrivStateAux','PrivCritic','ValueAux','PPG')
    table(['Arm','Training pool',*tags,'Faults','Nonfinite','Rollbacks','EV A','EV C','Normal score','Arch gap'],
          ([a,m['training_pool'],*(m['purity'][tag] for tag in tags),m['faults'],
            m['nonfinite'],m['rollbacks_total'],_fmt(m['ev_a']),_fmt(m['ev_c']),_pct(m['normal_score']),
            _fmt(m['arch_gap'])] for a,m in runs.items()))
    lines += ['BT Elo is centered at 1000 for this roster. Confidence intervals resample both sides of each opening together. '
              'WR counts wins only. Score gives draws half credit. Evaluation seconds are recorded separately from training.','']
    for pool,title in [('classic6','2. Classic6 arena'),('core80','3. Core80 zero-shot generalization arena')]:
        if pool not in report['pools']:
            continue
        body = report['pools'][pool]
        board = body['leaderboard']
        lines += ['## '+title,'',f"Evaluation time {_fmt(body['performance']['seconds'])} s",'']
        if pool=='core80':
            lines += ['Zero-shot applies only to arms trained outside Core80 without exposure to its evaluation openings. '
                      'Each pool has a separate Elo scale.','']
        table(['Arm','BT Elo','95% CI','W/D/L','WR','Score','vs benchmark WR','r_stale','Repeat'],
              ([a,_fmt(r['elo'],'.1f'),' – '.join(_fmt(v,'.1f') for v in r['elo_ci95']),
                f"{r['wins']}/{r['draws']}/{r['losses']}",_pct(r['win_rate']),_pct(r['score']),
                _pct((r['vs_benchmark'] or {}).get('win_rate')),_pct(r['r_stale']),_pct(r['same_slot_repeat_rate'])]
               for a,r in sorted(board.items(),key=lambda item:-item[1]['elo'])))
        for a in names:
            if a not in body['deck_matrix']:
                continue
            m = body['deck_matrix'][a]
            lines += [f'### {a} · Classic6 self-play WR by blue row and red column','']
            table(['Blue / red',*m['labels']],
                  ([label,*[_pct(c['wins']/m['pairs']) if c else '—' for c in row]]
                   for label,row in zip(m['labels'],m['cells'])))
        if body['archetypes']:
            lines += ['### Core80 WR by own archetype','']
            table(['Arm',*map(str,range(8))],
                  ([a,*[_pct(body['archetypes'][a][str(i)]['win_rate']) for i in range(8)]] for a in names))
    return '\n'.join(lines)+'\n'


def run_arena(runs,out_dir,*,benchmark=None,update=None,pools=POOLS,pairs=32,deck_matrix_pairs=1,
              seed=7301,mode=None,
              pool_envs=256,workers=16,precision='bf16_compensated',temperature='standard',
              force=False,bootstrap=1000,recurrent_cuda_graphs=True):
    mode = mode or ('both' if benchmark else 'round_robin')
    if mode not in ('both','benchmark','round_robin') or (mode!='round_robin' and not benchmark):
        raise ValueError('A benchmark schedule requires a benchmark')
    if (not runs or not pools or len(set(pools))!=len(pools) or set(pools)-set(POOLS)
            or bootstrap<1 or deck_matrix_pairs<0
            or (update is not None and update<0)):
        raise ValueError('Invalid arena geometry')
    # Validate every independent seed interval BEFORE opening a policy, cache,
    # checkpoint or device. No final-evaluation override exists in this module.
    eval_suite.check_seeds(seed,max(pairs,36*deck_matrix_pairs if 'classic6' in pools else 0))
    common = autoelo._validate(dict(autoelo.DEFAULTS,pairs=pairs,seed=seed,bootstrap=bootstrap,
        pool_envs=pool_envs,workers=workers,precision=precision,temperature=temperature,
        recurrent_cuda_graphs=recurrent_cuda_graphs,final_cross=mode!='benchmark'))
    output = output_dir('.',out_dir)
    with lease(output):
        sources = [_resolve(arg,update,output) for arg in runs]
        anchor = None
        if benchmark:
            # Explicit files pin a fixed reference even when its update differs.
            pinned = str(benchmark).split('=',1)[-1].endswith('.npz')
            sources.append(_resolve(benchmark,None if pinned else update,output))
            anchor = sources[-1][0]
        entries = eval_suite._entries([f'{a}={path}' for a,_,path in sources])
        names = list(entries)
        registry_rows = {a:_metadata(root,entries[a]) for a,root,_ in sources}
        edges = ([(a,anchor) for a in names if a!=anchor] if mode=='benchmark'
                 else list(combinations(names,2)))
        report = dict(labels=names,benchmark=anchor,mode=mode,seed=seed,pairs=pairs,
                      temperature=temperature,precision=precision,runs=registry_rows,pools={})
        for pool in pools:
            settings = autoelo._validate(dict(common,eval_pool=pool,
                deck_matrix_pairs=deck_matrix_pairs if pool=='classic6' else 0))
            report['pools'][pool] = _arena(output/'eval'/pool,entries,edges,anchor,settings,force)
        markdown = _markdown(report)
        cp.atomic(output/'report.json',cp.canonical(report))
        cp.atomic(output/'REPORT.md',markdown.encode())
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--runs',nargs='+',required=True,metavar='[ALIAS=]DIR_OR_NPZ')
    parser.add_argument('--benchmark')
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--update',type=int)
    parser.add_argument('--pools',choices=POOLS,nargs='+',default=POOLS)
    parser.add_argument('--mode',choices=('benchmark','round_robin','both'))
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--no-recurrent-cuda-graphs',dest='recurrent_cuda_graphs',action='store_false')
    for k,v in dict(pairs=32,deck_matrix_pairs=1,seed=7301,pool_envs=256,workers=16,precision='bf16_compensated',
                    temperature='standard',bootstrap=1000).items():
        parser.add_argument('--'+k.replace('_','-'),type=type(v),default=v)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        report = run_arena(**vars(args))
    except (ValueError,KeyError,OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(arms=report['labels'],pools=list(report['pools']),
                          report=str(args.out_dir/'REPORT.md'))))


if __name__ == '__main__':
    main()

