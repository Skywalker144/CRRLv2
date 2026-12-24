"""Compare cold pooled eager and graph runs, checking every live wire action."""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'python'),str(root)]

from crrlv2 import autoelo, eval_suite, evaluation as ev
from crrlv2.models.registry import PROFILES
from crrlv2.profiles import output_dir
from crrlv2.training import checkpoint as cp


def measure(entries, jobs, settings, enabled):
    cfg = dict(settings,recurrent_cuda_graphs=enabled)
    games, trace = {}, []
    original = ev.InferencePool.act

    def record(self, frame, owners, keys, memory, **kwargs):
        wire = original(self,frame,owners,keys,memory,**kwargs)
        # Bank owners and counters are reused after act returns. The wire is
        # fresh host memory, so tracing adds no device transfers or fences.
        trace.append((owners.copy(),keys.copy(),wire))
        return wire

    def complete(job, result):
        games[job['index']] = result

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with patch.object(ev.InferencePool,'act',record):
        start = perf_counter()
        stats = ev.play_pooled(entries,[dict(j) for j in jobs],cfg,complete)
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
    if len(games)!=len(jobs) or not trace:
        raise RuntimeError('Incomplete evaluation')
    for j in range(0,len(jobs),2):
        if games[j]['state_hash']!=games[j+1]['state_hash']:
            raise RuntimeError('Paired opening drift')
    stats.update(seconds=elapsed,games=len(games),games_per_s=len(games)/elapsed,
                 gpu_forwards_per_s=stats['gpu_forwards']/elapsed)
    return stats,trace,games


def compare(a,b):
    if len(a)!=len(b):
        raise RuntimeError('Trace length changed')
    decisions = diffs = 0
    for (owners,keys,x),(other,counters,y) in zip(a,b):
        if not np.array_equal(owners,other) or not np.array_equal(keys,counters):
            raise RuntimeError('Physical seat, policy or decision identity changed')
        live = owners>=0
        decisions += int(live.sum())
        diffs += int((live & np.any(x!=y,axis=1)).sum())
    return dict(action_differences=diffs,decisions=decisions,diff_rate=diffs/decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('policies',nargs=2,metavar='[ALIAS=]POLICY.npz')
    parser.add_argument('--out-dir',required=True)
    parser.add_argument('--pairs',type=int,default=16)
    for k in ('seed','workers','pool_envs','precision','temperature'):
        default = autoelo.DEFAULTS[k]
        parser.add_argument('--'+k.replace('_','-'),type=type(default),default=default)
    args = vars(parser.parse_args())
    eval_suite.check_seeds(args['seed'],args['pairs'])
    entries = list(eval_suite._entries(args.pop('policies')).values())
    if any(e['architecture'] not in PROFILES for e in entries):
        parser.error('Expected two recurrent A1 policies')
    folder = output_dir('.',args.pop('out_dir'))
    torch.set_num_threads(1)
    report = dict(settings=args,policies=entries,block=ev.RECURRENT_BLOCK,
                  executor=ev.RECURRENT_EXECUTOR,device=torch.cuda.get_device_name(),
                  torch=torch.__version__,pools={})
    for i,pool in enumerate(('classic6','core80')):
        settings = autoelo._validate(dict(autoelo.DEFAULTS,eval_pool=pool,**args))
        decks = autoelo._openings(settings,asdict(autoelo.EvalSpec.resolve(settings)))
        jobs = [dict(index=2*k+s,actors=(s,1-s),seed=args['seed']+k,decks=d)
                for k,d in enumerate(decks) for s in (0,1)]
        # Counterbalance the order of process-wide library initialization.
        runs = {flag:measure(entries,jobs,settings,flag) for flag in (bool(i),not i)}
        eager,graph = runs[False][0],runs[True][0]
        comp = compare(runs[False][1],runs[True][1])
        result = dict(eager=eager,graph=graph,speedup=eager['seconds']/graph['seconds'],
                      games_equal=runs[False][2]==runs[True][2],**comp)
        report['pools'][pool] = result
        cp.atomic(folder/'benchmark.json',cp.canonical(report))
        print(pool,json.dumps(result),flush=True)
        if (not result['games_equal'] or result['action_differences'] or
                result['decisions']!=eager['seat_decisions']):
            raise RuntimeError('Graph parity failure')
        del runs
    totals = {key:sum(p[key]['seconds'] for p in report['pools'].values()) for key in ('graph','eager')}
    report.update(seconds=totals,speedup=totals['eager']/totals['graph'])
    cp.atomic(folder/'benchmark.json',cp.canonical(report))
    print('Overall speedup',report['speedup'])


if __name__ == '__main__':
    main()
