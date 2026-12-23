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

from . import autoelo, eval_suite, evaluation, probes
from .config import TrainConfig
from .env.engine import library
from .env.schema import match_protocol
from .models import registry
from .profiles import output_dir
from .provenance import lease
from .publication import publish, split_depth
from .training import checkpoint as cp

DIRECTORIES = ('policies', 'actors', 'history', 'pure_actor')
POOLS = ('classic6', 'core80')


def _read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def _key(value):
    return sha256(cp.canonical(value)).hexdigest()


def _export(root, output, update):
    """Read a verified CR-Clean checkpoint without restoring an optimizer or RNG."""
    if not (root/'checkpoints').is_dir():
        raise ValueError(f'No published actor for update {update} in {root}. Supply a published A1 .npz')
    state, info = cp.load(root/'checkpoints',mapped=True)
    if update is not None and info['update'] != update:
        raise ValueError(f'No published actor at u{update} in {root}, checkpoint is u{info["update"]}')
    cfg = TrainConfig(**info['config'])
    if cfg.observation != registry.A1:
        raise ValueError('Checkpoint export requires A1')
    actor = registry.build(cfg.profile,observation=cfg.observation,aux_mode=cfg.aux_mode)
    if hasattr(actor,'think_loops_eval'):
        actor.think_loops_eval = cfg.think_loops_eval
    hashes = info['hashes']
    if registry.recurrent(actor) and hashes.get('policy_layout') != registry.layout_digest(actor):
        raise ValueError('Checkpoint policy layout mismatch')
    tree = state['learner']['actor']['p']
    if (state['learner']['update'] != info['update'] or set(tree) != set(actor.p)
            or any(v.dtype != np.float32 or tuple(actor.p[k].shape)!=v.shape or not np.isfinite(v).all()
                   for k,v in tree.items())):
        raise ValueError('Invalid checkpoint actor')
    actor.p.load_state_dict({k:torch.from_numpy(v) for k,v in tree.items()})
    return publish(output/'exported'/info['key'],actor,info['update'])


def _resolve(arg, update, output):
    spec,depth = split_depth(arg)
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
    if depth is not None:
        return name if sep else f'{name}#L{depth}',root,f'{path}#L={depth}'
    return name,root,path


def _purity(config):
    # The legacy PPG hand/elixir heads use private supervision too.
    if not config:
        return dict.fromkeys(('Prior','PrivStateAux','OppAct','PrivCritic','ValDistill','aux_mode'))
    def yn(flag):
        return 'Yes' if flag else 'No'
    aux = config.get('aux_mode','legacy')
    # Published runs may predate independent loss weights. Only reports read old switches.
    if 'mana_prior_kl_weight' in config:
        prior = any(config[k] for k in ('wait_bias_init','mana_prior_kl_weight','full_elixir_leak_weight'))
        belief = config['opp_hand_weight'] or config['opp_elixir_weight']
        distill = config['ppo_value_weight'] or config['ppg_value_weight']
    else:
        prior = config.get('use_action_prior',True)
        belief = config.get('legacy_belief_aux',True)
        distill = config.get('actor_value_distill',True)
    private = ((aux == 'legacy' and belief)
               or (aux in ('belief_v2','hybrid') and config.get('belief_v2_weight',1.)))
    return dict(Prior=yn(prior), PrivStateAux=yn(private), OppAct=yn(aux=='spr_both'),
                PrivCritic='Yes' if config.get('critic_ghost_horizon',60) else 'NoGhost',
                ValDistill=yn(distill),aux_mode=aux)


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
                update_learner_sps=last.get('learner_sps'),peak_vram_gib=peak or None,
                faults=faults if available else None,nonfinite=nonfinite if available else None,
                rollbacks_total=rollbacks if available else None,
                ev_a=learn.get('ppo',{}).get('actor_val_ev'),ev_c=learn.get('critic',{}).get('online_ev'),
                normal_score=league.get('normal_score'),arch_gap=league.get('arch_gap'),
                source_sha256=source, gpu=last.get('collector',{}).get('gpu') or gpu,
                training_pool=cfg.get('pool'),critic_ghost_horizon=cfg.get('critic_ghost_horizon',60) if cfg else None,
                purity=_purity(cfg),**_depth(entry))


def _depth(entry):
    return {'think_loops':entry['think_loops']} if 'think_loops' in entry else {}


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
                members=[[k,e['sha256'],e['manifest'],*_depth(e).values()] for k,e in entries.items()])
    result = _cached(folder,spec,force,run)
    return dict(leaderboard=_leaderboard(result,anchor),rules=rules,settings=settings,
                matches=result['matches'],deck_matrix=result['deck_matrix'],archetypes=result['archetypes'],
                performance=result['performance'])


def _probe(folder,entry,options,force):
    options = dict(options,**_depth(entry))
    spec = dict(version=1,engine=cp.digest(library()),sha256=entry['sha256'],manifest=entry['manifest'],
                probe_code=cp.digest(Path(probes.__file__)),options=options)
    def run(target):
        result = probes.run_probes(entry['path'],target,**options)
        if result['policy_sha256']!=entry['sha256']:
            raise ValueError('Probe policy changed during evaluation')
        return result
    return _cached(folder,spec,force,run)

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
             'NoGhost retains privileged Critic inputs with physical lookahead disabled.','']
    def table(columns,rows):
        lines.append('| '+' | '.join(columns)+' |')
        lines.append('|'+'---|'*len(columns))
        for row in rows:
            lines.append('| '+' | '.join('—' if x is None else str(x) for x in row)+' |')
        lines.append('')
    table(['Arm','Profile','Update','Frames','Hours','s/update','Seats/s','Peak GiB','GPU','Source','Policy SHA'],
          ([a,m['profile']+(f" L={m['think_loops']}" if 'think_loops' in m else ''),
            m['update'],m['frames'],_fmt(m['wall_hours']),_fmt(m['sec_per_upd']),
            _fmt(m['learner_sps'],'.1f'),_fmt(m['peak_vram_gib']),m['gpu'],
            (m['source_sha256'] or '—')[:12],m['sha256'][:12]] for a,m in runs.items()))
    tags = ('Prior','PrivStateAux','OppAct','PrivCritic','ValDistill','aux_mode')
    table(['Arm','Training pool',*tags,'Ghost ticks','Faults','Nonfinite','Rollbacks','EV A','EV C','Normal score','Arch gap'],
          ([a,m['training_pool'],*(m['purity'][tag] for tag in tags),m['critic_ghost_horizon'],m['faults'],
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
                      'Deltas use Core80 minus Classic6 on the same roster.','']
        table(['Arm','BT Elo','95% CI','W/D/L','WR','Score','vs benchmark WR','r_stale','Repeat','Δ Elo','Δ WR'],
              ([a,_fmt(r['elo'],'.1f'),' – '.join(_fmt(v,'.1f') for v in r['elo_ci95']),
                f"{r['wins']}/{r['draws']}/{r['losses']}",_pct(r['win_rate']),_pct(r['score']),
                _pct((r['vs_benchmark'] or {}).get('win_rate')),_pct(r['r_stale']),_pct(r['same_slot_repeat_rate']),
                _fmt(r.get('elo_delta'),'+.1f'),_fmt(r.get('wr_delta'),'+.2%')]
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
    if report['probes']:
        lines += ['## 4. Mechanism probe matrix','',
                  'Probes use standard temperature and compensated BF16. Memory columns show card JS / tile JS. '
                  'Duel WR is the intact policy against reset every 16 decisions. Oracle columns show Spearman / Top-1. '
                  'ANCI norm is the mean L2 of the two raw residuals together. Flip rates compare slot and conditional tile argmax.','']
        def memory(m):
            if not m['applicable'] or not m['decisions']:
                return '—'
            return _fmt(m['card_js'],'.3g')+' / '+_fmt(m['tile_js'],'.3g')
        def oracle(o):
            if not o['informative']:
                return '—'
            return (_fmt(o['spearman']) if o['rho_n'] else '—')+' / '+_pct(o['top1'])
        for pool in report['pools']:
            lines += [f'### {pool}','']
            rows,matrices = [],[]
            for a in names:
                p = report['probes'][a]['pools'][pool]
                s,m,o = p['stale'],p['memory'],p['oracle']
                b = p.get('linear_belief',{})
                if 'mem' in m:
                    scores = b.get('mem',{})
                    matrices.append([a,memory(m['mem']),_fmt(m['mem']['wait_abs'],'.3g'),
                                     _pct(m['mem']['duel']['normal_win_rate']),_pct(scores.get('recall_at_8')),
                                     _pct(scores.get('hand_ap')),_fmt(scores.get('elixir',{}).get('mae'))])
                key = 'hidden' if 'hidden' in b else 'planner'
                belief = b.get(key,{})
                anci = p.get('anci_residual',{})
                rows.append([a,*(memory(m[k]) for k in ('macro','micro','echo')),
                             _pct(p['duel']['normal_win_rate']) if any(v['applicable'] for v in m.values()) else '—',
                             *(oracle(o[k]) for k in ('spell','building','unit')),
                             _pct(s['r_stale']) if s['eligible_non_wait_intents'] else '—',
                             _pct(s['same_slot_repeat_rate']) if s['eligible_non_wait_intents'] else '—',
                             key if belief else '—',_pct(belief.get('recall_at_8')),_pct(belief.get('hand_ap')),
                             _fmt(belief.get('elixir',{}).get('mae')),_fmt(anci.get('residual_norm'),'.4g'),
                             _pct(anci.get('flip_rate')),_pct(anci.get('tile_flip_rate'))])
            table(['Arm','GRU JS','Spatial JS','Echo JS','Duel WR','Spell','Building','Unit','r_stale','Repeat',
                   'Readout','Recall@8','Hand AP','Elixir MAE','ANCI norm','Slot flip','Tile flip'],rows)
            if matrices:
                table(['Arm','Matrix JS','WAIT Δ','Matrix duel WR','Matrix Recall@8',
                       'Matrix hand AP','Matrix elixir MAE'],matrices)
    return '\n'.join(lines)+'\n'


def run_arena(runs,out_dir,*,benchmark=None,update=None,pools=POOLS,pairs=32,deck_matrix_pairs=1,
              seed=7301,mode=None,with_probes=False,probe_games=16,probe_seed=7501,probe_steps=1200,
              pool_envs=256,workers=16,precision='bf16_compensated',temperature='standard',
              force=False,bootstrap=1000,recurrent_cuda_graphs=True):
    mode = mode or ('both' if benchmark else 'round_robin')
    if mode not in ('both','benchmark','round_robin') or (mode!='round_robin' and not benchmark):
        raise ValueError('A benchmark schedule requires a benchmark')
    if (not runs or not pools or len(set(pools))!=len(pools) or set(pools)-set(POOLS)
            or probe_games<2 or not 2<=probe_steps<=1600 or bootstrap<1 or deck_matrix_pairs<0
            or (update is not None and update<0)):
        raise ValueError('Invalid arena geometry')
    # Validate every independent seed interval BEFORE opening a policy, cache,
    # checkpoint or device. No final-evaluation override exists in this module.
    eval_suite.check_seeds(seed,max(pairs,30*deck_matrix_pairs if 'classic6' in pools else 0))
    eval_suite.check_seeds(probe_seed,probe_games)
    common = autoelo._validate(dict(autoelo.DEFAULTS,pairs=pairs,seed=seed,bootstrap=bootstrap,
        pool_envs=pool_envs,workers=workers,precision=precision,temperature=temperature,
        recurrent_cuda_graphs=recurrent_cuda_graphs,final_cross=mode!='benchmark'))
    output = output_dir('.',out_dir)
    with lease(output):
        sources = [_resolve(arg,update,output) for arg in runs]
        anchor = None
        if benchmark:
            # Explicit files pin a fixed reference even when its update differs.
            pinned = split_depth(benchmark)[0].split('=',1)[-1].endswith('.npz')
            sources.append(_resolve(benchmark,None if pinned else update,output))
            anchor = sources[-1][0]
        entries = eval_suite._entries([f'{a}={path}' for a,_,path in sources])
        names = list(entries)
        registry_rows = {a:_metadata(root,entries[a]) for a,root,_ in sources}
        edges = ([(a,anchor) for a in names if a!=anchor] if mode=='benchmark'
                 else list(combinations(names,2)))
        report = dict(labels=names,benchmark=anchor,mode=mode,seed=seed,pairs=pairs,
                      temperature=temperature,precision=precision,runs=registry_rows,pools={},probes={})
        for pool in pools:
            settings = autoelo._validate(dict(common,eval_pool=pool,
                deck_matrix_pairs=deck_matrix_pairs if pool=='classic6' else 0))
            report['pools'][pool] = _arena(output/'eval'/pool,entries,edges,anchor,settings,force)
        if len(pools)==2:
            for a in names:
                base,other = (report['pools'][p]['leaderboard'][a] for p in POOLS)
                other.update(elo_delta=other['elo']-base['elo'],wr_delta=other['win_rate']-base['win_rate'])
                if base['vs_benchmark']:
                    other['vs_benchmark_wr_delta'] = other['vs_benchmark']['win_rate']-base['vs_benchmark']['win_rate']
        if with_probes:
            options = dict(pool='both' if len(pools)==2 else pools[0],openings=probe_games,seed=probe_seed,
                           steps=probe_steps,duel_every=16,workers=workers,device='cuda')
            for a,e in entries.items():
                report['probes'][a] = _probe(output/'probes',e,options,force)
        markdown = _markdown(report)
        cp.atomic(output/'report.json',cp.canonical(report))
        cp.atomic(output/'REPORT.md',markdown.encode())
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--runs',nargs='+',required=True,metavar='[ALIAS=]DIR_OR_NPZ[#L=N]')
    parser.add_argument('--benchmark')
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--update',type=int)
    parser.add_argument('--pools',choices=POOLS,nargs='+',default=POOLS)
    parser.add_argument('--mode',choices=('benchmark','round_robin','both'))
    parser.add_argument('--with-probes',action='store_true')
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--no-recurrent-cuda-graphs',dest='recurrent_cuda_graphs',action='store_false')
    for k,v in dict(pairs=32,deck_matrix_pairs=1,seed=7301,probe_games=16,probe_seed=7501,
                    probe_steps=1200,pool_envs=256,workers=16,precision='bf16_compensated',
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

