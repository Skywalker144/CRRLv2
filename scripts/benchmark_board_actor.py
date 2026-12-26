"""Synthetic board Actor microbenchmark. No simulator, optimizer or rollout.

Run from the project root with PYTHONPATH=python:. and --counts for a CPU inventory.
"""
import argparse
import json
import statistics
import time

import torch

from crrlv2.board_policy import board_distribution
from crrlv2.models._parameters import AUX_DIMS
from crrlv2.models.board_actor import BoardActor
from crrlv2.models.board_input import BoardFrames, Marks

AUX = tuple(AUX_DIMS)


def example_frames(n, device='cpu'):
    """Shape fixture, not a simulation of game dynamics or true feature frequencies."""
    def normal(*size):
        return torch.randn(n, *size, device=device) * .2

    def marks(k, width):
        site = (torch.arange(k, device=device) * 47 + 11) % (65*37*2)
        return Marks(site.expand(n, -1), torch.randint(1, 256, (n, k), device=device),
                     normal(k, width))

    def rows(values):
        return torch.tensor(values, device=device).repeat(n, 1)

    cards = rows([1, 4, 37, 8, 91, 32, 42, 7, 0, 1, 8, 0, 37, 0, 0, 0])
    valid = cards != 0
    valid[:, 8] = True
    located = valid.clone()
    located[:, :9] = False
    cells = torch.arange(576, device=device)
    legal = (cells[None, None, :] < rows([270, 270, 576, 270])[..., None])
    directions = (torch.arange(n, device=device) % 3) - 1
    return BoardFrames(
        marks(32, 40), marks(128, 16), marks(4, 16), normal(65, 37, 5), normal(32, 18, 8),
        cards, torch.zeros_like(cards), normal(16, 64), normal(8, 3, 16), valid,
        torch.rand(n, 16, 2, device=device)*rows([18, 32])[:, None], located,
        rows([0, 2, 1, 5]), torch.full((n,), 7, dtype=torch.long, device=device),
        rows([False, True, False, False]), legal, rows([True, False]), directions,
    )


def counts(kind):
    def size(module):
        return sum(p.numel() for p in module.parameters())

    actor = BoardActor(kind, AUX)
    result = {name: size(child) for name, child in actor.named_children()}
    return dict(modules=result, train=size(actor), policy=size(BoardActor(kind)))


def measure(kind, batch, steps, warmup, repeats, graph):
    torch.manual_seed(23)
    train = steps > 1
    aux = AUX if train else ()
    model = BoardActor(kind, aux).cuda().train(train)
    torch.manual_seed(198)
    frames = example_frames(batch*steps, 'cuda')
    state = model.initial_state(batch, 'cuda')
    reset = torch.zeros(batch, steps, dtype=torch.bool, device='cuda')
    reset[:, 0] = True

    def run():
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out, nxt = model(frames, state, reset, aux)
            pi = board_distribution(out, frames, penalty=train)
        if train:
            # Exercise every head and the policy boundary. No optimizer or PPO.
            score = pi.act.log_softmax(-1)[:, 0] + pi.tile.log_softmax(-1)[:, 0, 0]
            loss = -score.mean() + sum(getattr(pi, key+'_logits').square().mean() for key in aux)
            loss.backward()
        return pi.act, pi.tile, nxt['h'], nxt['c']

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.set_grad_enabled(train):
        for _ in range(warmup):
            reference = run()
        if train:
            assert torch.stack([p.grad.isfinite().all() for p in model.parameters()]).all()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if graph:
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=stream):
                outputs = run()
            capture.replay()
            for a, b in zip(outputs, reference):
                torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)
            invoke = capture.replay
        else:
            invoke = run
        torch.cuda.synchronize()
        elapsed = []
        for _ in range(repeats):
            start = time.perf_counter()
            result = invoke()
            torch.cuda.synchronize()
            elapsed.append((time.perf_counter() - start)*1000)
        peak = torch.cuda.max_memory_allocated()
        assert all(x.isfinite().all() for x in (outputs if graph else result))
    ms = statistics.median(elapsed)
    return dict(kind=kind, players=batch, steps=steps, backward=train, graph=graph,
                ms=round(ms, 3), fps=round(batch*steps*1000/ms), peak_MiB=round(peak/2**20),
                samples_ms=[round(x, 3) for x in elapsed])


@torch.no_grad()
def replay_check(kind, bf16):
    """Frozen weights. Compare acting one step at a time to sequence replay."""
    from dataclasses import fields

    torch.manual_seed(23)
    model = BoardActor(kind).eval().cuda()
    torch.manual_seed(198)
    frames = example_frames(256, 'cuda')
    reset = torch.zeros(2, 128, dtype=torch.bool, device='cuda')
    reset[:, 0] = True
    reset[1, 51] = True
    frames.valid[[0, 128, 179], :8] = False
    frames.direction[:] = 1
    frames.direction[[0, 128, 179]] = 0
    frames.direction[180:] = -1
    state = model.initial_state(2, 'cuda')

    def step(x, index):
        if x is None:
            return None
        if torch.is_tensor(x):
            return x[index]
        return type(x)(**{f.name: step(getattr(x, f.name), index) for f in fields(x)})

    act, tile = [], []
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
        seq, last = model(frames, state, reset)
        pi = board_distribution(seq, frames, penalty=False)
        for t in range(128):
            frame = step(frames, slice(t, None, 128))
            out, state = model(frame, state, reset[:, t:t+1])
            p = board_distribution(out, frame, penalty=False)
            act.append(p.act)
            tile.append(p.tile)

    def diff(new, old):
        return new.log_softmax(-1) - torch.stack(old, 1).flatten(0, 1).log_softmax(-1)

    da, dt = diff(pi.act, act), diff(pi.tile, tile)
    joint = torch.cat((da[:, [0, 5, 6]], (da[:, 1:5, None]+dt).flatten(1)), 1)
    old_act = torch.stack(act, 1).flatten(0, 1).softmax(-1)
    old_tile = torch.stack(tile, 1).flatten(0, 1).softmax(-1)
    weights = torch.cat((old_act[:, [0, 5, 6]], (old_act[:, 1:5, None]*old_tile).flatten(1)), 1)
    joint = joint.double().masked_fill(weights == 0, 0)
    kl = (weights * (joint.expm1() - joint)).sum(-1).mean()
    ratios = joint.exp()
    assert ratios.isfinite().all()
    return dict(kind=kind, bf16=bf16, mean_joint_kl=kl.item(), max_abs_ratio_error=(ratios-1).abs().max().item(),
                max_abs_h_error=(state['h']-last['h']).abs().max().item(),
                max_abs_c_error=(state['c']-last['c']).abs().max().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', action='store_true')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=9)
    parser.add_argument('--graph', action='store_true', help='capture the benchmarks in CUDA graphs')
    parser.add_argument('--kinds', nargs='+', choices=['cnn', 'hybrid', 'tf'], default=['cnn', 'hybrid', 'tf'])
    parser.add_argument("--replay", action="store_true", help="compare step and 128-frame policies")
    parser.add_argument("--sequences", type=int, choices=(1, 2, 4, 8), default=2,
                        help="number of 128-step sequences in the backward benchmark")
    parser.add_argument("--scale", action="store_true", help="disable math SDPA and sweep 2/4/8 sequences")
    args = parser.parse_args()
    report = dict(params={k: counts(k) for k in args.kinds}, torch=torch.__version__)
    if not args.counts:
        report.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                      warmup=args.warmup, repeats=args.repeats, bench=[])
        sizes = [(16, 1), (384, 1), (args.sequences, 128)]
        if args.scale:
            torch.backends.cuda.enable_math_sdp(False)
            sizes = [(384, 1), (2, 128), (4, 128), (8, 128)]
        report["math_sdp"] = torch.backends.cuda.math_sdp_enabled()
        for b, t in sizes:
            for kind in args.kinds:
                torch.cuda.empty_cache()
                report['bench'].append(measure(kind, b, t, args.warmup, args.repeats, args.graph))
        if args.replay:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            report["replay"] = [replay_check(k, bf16) for k in args.kinds for bf16 in (False, True)]
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
