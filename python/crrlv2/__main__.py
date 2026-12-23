"""CRRLv2 command line."""
import argparse
import json
from pathlib import Path

import torch

from .env.decks import CLASSIC6, POOLS


def main():
    parser = argparse.ArgumentParser(prog='crrlv2')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ("run", "check-config"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, default=Path("configs/baseline"))
        if name == "run":
            sub.add_argument("--run-dir", type=Path)
            sub.add_argument("--updates", type=int)
            sub.add_argument("--max-hours", type=float)
            sub.add_argument("--eval-every", type=int)
            sub.add_argument("--shared-init", type=Path, help=argparse.SUPPRESS)
            sub.add_argument("--publish-history", action="store_true", help=argparse.SUPPRESS)
            init = sub.add_mutually_exclusive_group()
            init.add_argument("--resume", action="store_true")
            init.add_argument("--weights", type=Path)
            sub.add_argument("--inject-exploiter", type=Path, action="append", default=[])
    exp = commands.add_parser('experiment', help='Plan, train or resume experiment arms')
    exp.add_argument('--config', type=Path, required=True)
    exp.add_argument('--work-dir', type=Path)
    exp.add_argument('--dry-run', action='store_true')
    elo = commands.add_parser('autoelo', help='Evaluate published experiment histories')
    elo.add_argument('--work-dir', type=Path)
    elo.add_argument('--run-dir', type=Path, action='append',
                     help='Repeat DIR[#L=N] or [NAME=]POLICY.npz[#L=N] for joint Elo (NPZ defaults to Core80)')
    elo.add_argument('--pool-envs', type=int)
    elo.add_argument('--workers', type=int)
    elo.add_argument('--config', type=Path)
    elo.add_argument('--dry-run', action='store_true')
    plot = commands.add_parser('plot')
    plot.add_argument('run_dir', type=Path)
    commands.add_parser('verify', help='Audit hashes, privacy, Oracle and official CPU/CUDA logits')
    commands.add_parser('benchmark', help='Measure native and RTX BF16 throughput')
    roll = commands.add_parser("rollout", help="Collect a paired two-bank CUDA rollout")
    roll.add_argument("--pool", choices=POOLS, default="classic6")
    roll.add_argument("--deck", choices=CLASSIC6, default="xbow")
    roll.add_argument("--exclude7", action=argparse.BooleanOptionalAction)
    roll.add_argument("--exclude8", action=argparse.BooleanOptionalAction)
    roll.add_argument("--seed", type=int, default=8100)
    roll.add_argument("--envs-per-chip", type=int, default=128)
    roll.add_argument("--ticks", type=int, default=128)
    roll.add_argument("--workers", type=int, default=16)
    roll.add_argument("--oracle-mode", type=int, choices=(1, 3), default=3)
    roll.add_argument("--evaluation", action="store_true")
    web = commands.add_parser('web', help='Serve the human vs Apex arena on loopback')
    web.add_argument('--port', type=int, default=8790, help='0 selects a free port')
    web.add_argument('--policy', dest='policies', action='append', metavar='[NAME=]PATH.npz',
                     help='Selectable published opponent (repeatable)')
    for name, default in [('match', ['standard', 'sharp']), ('tournament', ['standard', 'sharp', 'greedy'])]:
        cmd = commands.add_parser(name, help='Play paired games with entrants swapping seats')
        cmd.add_argument('--entrants', nargs=2 if name=='match' else '+', default=default,
                         help='standard, sharp, greedy or 1,0.5,0.5 with optional @actor.npz')
        cmd.add_argument('--seed', type=int, default=8100)
        cmd.add_argument('--pairs', type=int, default=1)
        cmd.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
        cmd.add_argument('--pool', choices=POOLS, default='classic6')
        cmd.add_argument('--deck', choices=CLASSIC6, default='xbow', help='Deck for --pool fixed')
        cmd.add_argument('--exclude7', action=argparse.BooleanOptionalAction)
        cmd.add_argument('--exclude8', action=argparse.BooleanOptionalAction)
        cmd.add_argument('--output', type=Path, default=Path('data')/name)
    args = vars(parser.parse_args())
    command = args.pop('command')
    torch.set_num_threads(1)
    if command in ("run", "check-config"):
        from dataclasses import asdict, replace
        from .profiles import load_profile, output_dir
        path = args.pop("config")
        if command == 'check-config' and (path.name == 'exp.cfg' or (path/'exp.cfg').is_file()):
            from .experiment import experiment_plan
            print(json.dumps(experiment_plan(path), indent=2))
            return
        if command == 'check-config' and path.name == 'eval.cfg' and not (path.parent/'run.cfg').is_file():
            from .autoelo import load_evaluation
            print(json.dumps(load_evaluation(path), indent=2))
            return
        cfg = load_profile(path)
        if command == "run":
            from .training.trainer import train
            args['run_dir'] = output_dir(path, args['run_dir'])
            interval = args.pop('eval_every')
            if interval is not None:
                cfg = replace(cfg, eval_every=interval)
            result = train(cfg, **args)
        else:
            from .env.decks import sample_pair
            import numpy as np
            sample_pair(cfg.pool, np.random.default_rng(cfg.seed), deck=cfg.deck,
                        exclude7=cfg.exclude7, exclude8=cfg.exclude8)
            if cfg.eval_every and cfg.eval_opponent:
                from .publication import check_opponent
                check_opponent(cfg.eval_opponent, cfg.observation)
            result = dict(config=asdict(cfg), actor_steps=cfg.ticks//cfg.macro_ticks,
                          critic_steps=2*cfg.ticks//cfg.macro_ticks*cfg.critic_epochs,
                          learners=cfg.ticks*cfg.rollout().learners*4)
        print(json.dumps(result, indent=2))
        return
    if command == 'web':
        from web.cr.play_server import serve
        return serve(**args)
    if command == 'experiment':
        from .experiment import experiment_plan, run_experiment
        dry = args.pop('dry_run')
        plan = experiment_plan(**args)
        report = plan if dry else run_experiment(plan)
    elif command == 'autoelo':
        from .autoelo import run_autoelo
        report = run_autoelo(**args)
    elif command == 'plot':
        from .plotting import plot_run
        report = plot_run(**args)
    elif command == 'verify':
        from .verify import verify
        report = verify()
    elif command == "rollout":
        from .training.collector import benchmark
        report = benchmark(**args)
    elif command == 'benchmark':
        from .benchmark import benchmark
        report = benchmark()
    else:
        from .evaluation import evaluate, save
        output = args.pop('output')
        report = evaluate(**args)
        save(report, output)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
