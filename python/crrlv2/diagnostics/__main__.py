"""Run from the repository root with PYTHONPATH=python python -m crrlv2.diagnostics."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from ..env.schema import ACTOR, CONTRACT, ROOT
from .analysis import Scores, bootstrap, divergence
from .collect import collect
from .models import crossfit, load


def fmt(x):
    if x is None:
        return '—'
    ci = x['ci95']
    return f"{x['value']:.5g}" + (f" [{ci[0]:.5g}, {ci[1]:.5g}]" if ci else '')


def report(summary):
    lines = ['# Track 3A', '', f"{summary['games']} 局，{summary['seats']} 席位决策，"
             f"{summary['folds']} 折，{summary['bootstrap']} 次分层开局配对 Bootstrap，双侧 95% 区间。",
             '']
    if summary['truncated']:
        lines.append(f"**限长试跑**，{summary['truncated']} 局提前截断，仅供检查流程。")
    lines.extend(['## Q3a 同局面分歧', '',
                  '仅抽有合法出牌的席位。两组矩阵共用状态库，区域 JS 按双方条件选牌概率均值加权。'])
    for subset in ('full','local'):
        matrix = summary['Q3a'][subset]
        names = matrix['policies']
        for metric,table in matrix.items():
            if metric == 'policies':
                continue
            lines += ['',f'### {subset} · {metric}', '', '| 策略 | '+' | '.join(names)+' |',
                      '|---|'+'---:|'*len(names)]
            for name,row in zip(names,table['value']):
                lines.append(f'| {name} | '+' | '.join(f'{x:.5g}' for x in row)+' |')
    lines += ['', '## 折外预测', '',
              'CE、NLL、BCE 和 JS 使用 bits。Q1 的 card 和 region 仅计实际出牌，joint 从当前拍起算 32 拍，局尾右删失。',
              'S1 保留完整公开历史摘要，非塔实体按阵营池化。Oracle 使用发令席公开手牌和自身圣水。'
              'Q2 的 card 和 region 按队列中的指令计，PR-AUC 使用平均精度，区间用 512 分位桶近似。'
              'Q2_gain 表示 S3 相对该行基线的改善，正值为优。',
              'Q4 的 hp 是两方公开非塔 HP 各自绝对误差的均值，tower 是六塔变化量的平均绝对误差。'
              '部队与非塔 HP 使用全局量化值，建筑只统计可见实体。T2 额外知道当拍双方动作。',
              '回收率为 (W_hist − W_pred_pending) / (W_hist − W_true_pending)。'
              '分母区间下界非正时标记为不稳定。空项表示无有效分母。']
    for name,g in summary['oof'].items():
        lines += ['',f"### {name} · {g['openings']} 个开局，{g['seats']} 决策，{g['plays']} 次出牌",'']
        for task in ('Q1','delta','Q2','Q2_gain','Q4_4','Q4_8'):
            if task not in g:
                continue
            table = g[task]
            keys = list(next(iter(table.values())))
            lines += [f'| {task} | '+' | '.join(keys)+' |','|---|'+'---:|'*len(keys)]
            for mode,x in table.items():
                if mode != 'recovery':
                    lines.append(f'| {mode} | '+' | '.join(fmt(x[k]) for k in keys)+' |')
            lines.append('')
            if task == 'delta':
                lines += ['S1 至 S3 点估计门槛为 0.10 bits/出牌或 joint 相对改善 3%，本组'
                          + ('达到。' if g['passes_point_threshold'] else '未达到。'),'']
            if 'recovery' in table:
                lines += ['| 指标 | 历史收益 | 真实队列收益 | 预测收益 | 相对打乱收益 | 回收率 |',
                          '|---|---:|---:|---:|---:|---:|']
                for k,x in table['recovery'].items():
                    cells = [fmt(x[m]) for m in ('history_gain','oracle_gap','predicted_gain','vs_shuffle','ratio')]
                    if not x['identified']:
                        cells[-1] += '（不稳定）'
                    lines.append(f'| {k} | '+' | '.join(cells)+' |')
                lines.append('')
    return '\n'.join(lines)+'\n'


def analyze(args):
    start = perf_counter()
    meta = json.loads((args.out/'manifest.json').read_text())
    if meta['contract'] != CONTRACT:
        raise ValueError('Schema drift')
    weights = bootstrap(meta,args.bootstrap)
    q3 = divergence(args,meta,weights)
    data,h,records,bounds = load(args,meta)
    scores = Scores(data,records,bounds,meta)
    crossfit(args,data,h,records,bounds,scores)
    summary = dict(Q3a=q3, oof=scores.summarize(weights), games=len(meta['games']),
                   truncated=sum(bool(g.get('truncated')) for g in meta['games']),
                   **{k:meta[k] for k in ('folds','seats','seat_s','policies')},
                   bootstrap=args.bootstrap, width=args.width, batch=args.batch, epochs=args.epochs,
                   seed=args.seed, collection_s=meta['seconds'], analysis_s=perf_counter()-start,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if args.device=='cuda' else 0.)
    (args.out/'summary.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    (args.out/'REPORT.md').write_text(report(summary))
    print(args.out/'REPORT.md',flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('collect','analyze','run'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    folder = ROOT/'data/baseline_v1_classic6/pure_actor'
    p.add_argument('--actors',nargs='+',type=Path,
                   default=[folder/f'actor_u{n:06d}.npz' for n in (100,200,300,400)]+[ACTOR])
    for key,default in dict(seed=33811,openings_per_matchup=2,folds=2,matchups=30,states=10000,
                            max_steps=1600,envs=128,workers=20,width=128,epochs=6,batch=8,bootstrap=2000).items():
        p.add_argument('--'+key.replace('_','-'),type=int,default=default)
    a = p.parse_args(argv)
    if (len(a.actors)<2 or not 2<=a.folds<=a.openings_per_matchup or not 2<=a.matchups<=30
            or not 1<=a.max_steps<=1600 or a.seed<0 or min(a.states,a.workers,a.envs,a.bootstrap,
                                                            a.batch,a.epochs,a.width//2)<1):
        p.error('Invalid geometry, expected at least two actors, matchups and stratified folds')
    if a.command != 'analyze':
        collect(a)
    if a.command != 'collect':
        analyze(a)


if __name__ == '__main__':
    main()
