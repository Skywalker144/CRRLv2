"""CRRL command line."""
import argparse
import json
from pathlib import Path

import torch

from .env.decks import CLASSIC6, POOLS


def main():
    parser = argparse.ArgumentParser(prog='crrl')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ("run", "check-config"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, default=Path("configs/baseline"))
        if name == "run":
            sub.add_argument("--run-dir", type=Path)
            sub.add_argument("--updates", type=int)
            sub.add_argument("--device-plan", type=Path,
                             help="Immutable JSON mapping GPU names to microbatch sizes and clock factors")
            sub.add_argument("--equivalent-hours", type=float,
                             help="Stop at this cumulative 5090-equivalent pure training time, including previous legs")
            sub.add_argument("--max-hours", type=float, help="Wall-clock budget for this invocation. "
                             "With --resume, 0 disables the configured time limit.")
            sub.add_argument("--eval-every", type=int)
            sub.add_argument("--shared-init", type=Path, help=argparse.SUPPRESS)
            sub.add_argument("--publish-history", action=argparse.BooleanOptionalAction, default=True, help="Publish policy and enabled analysis heads at each checkpoint")
            init = sub.add_mutually_exclusive_group()
            init.add_argument("--resume", action="store_true")
            init.add_argument("--weights", type=Path)
    exp = commands.add_parser('experiment', help='Plan, train or resume experiment arms')
    exp.add_argument('--config', type=Path, required=True)
    exp.add_argument('--work-dir', type=Path)
    exp.add_argument('--dry-run', action='store_true')
    ladder = commands.add_parser('calibrate-elo', help='Freeze a cross-run ladder from ordered A1 snapshots')
    ladder.add_argument('--config', type=Path, required=True)
    ladder.add_argument('--work-dir', type=Path, required=True)
    ladder.add_argument('--seed', type=int, default=17301)
    ladder.add_argument('--pairs', type=int, default=48)
    ladder.add_argument('--dry-run', action='store_true')
    ladder.add_argument('policies', nargs='+', type=Path)
    elo = commands.add_parser('autoelo', help='Evaluate published experiment histories')
    elo.add_argument('--work-dir', type=Path)
    elo.add_argument('--run-dir', type=Path, action='append',
                     help='Repeat DIR or [NAME=]POLICY.npz for joint Elo (NPZ defaults to Core80)')
    elo.add_argument('--pool-envs', type=int)
    elo.add_argument('--workers', type=int)
    elo.add_argument('--config', type=Path)
    elo.add_argument('--dry-run', action='store_true')
    plot = commands.add_parser('plot')
    plot.add_argument('run_dir', type=Path)
    plot.add_argument('--output-dir', type=Path, help='Write plots/ here without changing the source run')
    plot.add_argument('--joint-fit', type=Path, help='Completed offline joint.json with hashed match plans')
    web = commands.add_parser('web', help='Serve the human vs policy arena on loopback')
    web.add_argument('--port', type=int, default=0, help='0 selects a free port')
    web.add_argument('--policy', dest='policies', action='append', required=True, metavar='[NAME=]PATH.npz',
                     help='Selectable published opponent (repeatable)')
    for name in ('match', 'tournament'):
        cmd = commands.add_parser(name, help='Play paired games with entrants swapping seats')
        cmd.add_argument('--entrants', nargs=2 if name=='match' else '+', required=True,
                         help='standard, sharp, greedy or 1,0.5,0.5 followed by @actor.npz')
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
            args['run_dir'] = output_dir(path, args['run_dir'], resume=args['resume'])
            interval = args.pop('eval_every')
            if interval is not None:
                cfg = replace(cfg, eval_every=interval)
            print(json.dumps(dict(event='run_directory', path=str(args['run_dir']))), flush=True)
            result = train(cfg, **args)
        else:
            from .env.decks import sample_pair
            import numpy as np
            sample_pair(cfg.pool, np.random.default_rng(cfg.seed), deck=cfg.deck,
                        exclude7=cfg.exclude7, exclude8=cfg.exclude8)
            if cfg.eval_every and cfg.eval_opponent:
                from .publication import check_opponent
                check_opponent(cfg.eval_opponent, cfg.observation, cfg.profile)
            if cfg.eval_every and cfg.elo_ladder:
                from .global_elo import load_ladder, joint_fingerprint
                if cfg.elo_ladder == 'joint':
                    joint_fingerprint(cfg)
                else:
                    load_ladder(cfg, verify_all=True)
            rollout = cfg.rollout()
            result = dict(config=asdict(cfg), actor_steps=cfg.ppo_minibatches,
                          critic_steps=cfg.critic_minibatches*cfg.critic_epochs,
                          learners=rollout.ticks*4*(rollout.envs_per_chip + rollout.self_play))
            if cfg.pfsp_adaptive:
                result['initial_learners'] = result.pop('learners')
                result['learner_capacity'] = rollout.ticks*4*rollout.learners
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
    elif command == 'calibrate-elo':
        from .global_elo import calibrate
        from .profiles import load_profile
        report = calibrate(load_profile(args.pop('config')), **args)
    elif command == 'autoelo':
        from .autoelo import run_autoelo
        report = run_autoelo(**args)
    elif command == 'plot':
        from .plotting import plot_run
        report = plot_run(**args)
    else:
        from .evaluation import evaluate, save
        output = args.pop('output')
        report = evaluate(**args)
        save(report, output)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
