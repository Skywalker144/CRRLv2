"""Reproduce the 128-environment, 20-worker local reference workload."""
import ctypes as C
import subprocess
import sys
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import torch

from .env.decks import fixed
from .env.engine import vector
from .env.schema import ROOT
from .models.apex_deploy import Apex18MActor

N, WORKERS = 128, 20


def setup(env):
    hog = fixed('HogRider Musketeer IceGolemite IceSpirits Skeletons Cannon Fireball Log'.split())
    bait = fixed('GoblinBarrel Knight Princess GoblinGang InfernoTower IceSpirits Rocket Log'.split())
    xbow = fixed()
    for i in range(N):
        pair = ((hog, xbow)[i//2 % 2], bait)
        env.set_env_decks(i, *(pair[::-1] if i%2 else pair))
        env.set_env_next_seed(i, 8100+i//2, swap_player_words=bool(i%2))
    env.reset()
    b = env.pack_v4()
    if b.fault.any():
        raise RuntimeError('Packing fault')
    return b


def native():
    # The timer sits inside C++ around step_v4, excluding random legal play generation.
    warm, steps = 80, 480
    build = ROOT/'sim/build'
    with tempfile.TemporaryDirectory(dir=build) as tmp, vector(N, workers=WORKERS) as env:
        output = tmp+'/measure.so'
        cxx = Path(sys.prefix)/'bin/x86_64-conda-linux-gnu-g++'
        if not cxx.exists():
            cxx = cxx.with_name('g++')
        subprocess.run([str(cxx), '-O3', '-std=c++17', '-shared', '-fPIC', '-march=x86-64-v3',
                        '-I'+str(ROOT/'sim/include'), str(ROOT/'scripts/benchmark.cpp'),
                        '-L'+str(build), '-lcrsim_v2', '-Wl,-rpath,'+str(build), '-o', output], check=True)
        run = C.CDLL(output).run
        run.argtypes = [C.c_void_p]*3 + [C.c_int]*2 + [C.c_void_p]
        b = setup(env)
        stats = np.zeros(4, np.float64)
        b._acquire(stepped=True, include_privileged=False, first_side=None, drop=None, sentinel=None)
        try:
            rc = run(env._vec, C.byref(b._c_meta), C.byref(b.c_out), warm, steps, stats.ctypes.data)
        finally:
            b._lock.release()
        if rc:
            raise RuntimeError(f'Native benchmark error {rc}')
        return dict(warm=warm, steps=steps, seconds=stats[0], seat_s=2*N*steps/stats[0],
                    loop_seat_s=2*N*steps/stats[1], plays=int(stats[2]), done=int(stats[3]),
                    hash0=env.get_env_state_hash(0))


def draw(actor, b, gen):
    # Batched STANDARD sampler, matching the timing baseline's single CPU RNG.
    a, t = map(torch.from_numpy, actor.forward_batch(b.packed, b.oracle))
    opt = a[:, 1:]
    z = opt*2
    z = z-torch.logsumexp(z, 1, keepdim=True)+torch.logsumexp(opt, 1, keepdim=True)
    s = torch.multinomial(torch.cat((a[:, :1], z), 1).softmax(1), 1, generator=gen).flatten()
    idx = torch.where((s >= 1) & (s <= 4))[0]
    tid = torch.zeros_like(s)
    if idx.numel():
        tid[idx] = torch.multinomial((t[idx, s[idx]-1]*2).softmax(1), 1, generator=gen).flatten()
    return s.int().numpy(), tid.int().numpy()


def benchmark():
    cpu = native()
    actor = Apex18MActor(device='cuda', compensated_bf16=True)
    if not actor.low:
        raise RuntimeError('Compensated BF16 required')
    warm, steps = 64, 240
    gen = torch.Generator().manual_seed(8100)
    with vector(N, workers=WORKERS) as env:
        b = setup(env)
        plays = 0
        for k in range(-warm, steps):
            if k == 0:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
            s, t = draw(actor, b, gen)
            env.step_v4(s[:N], t[:N], s[N:], t[N:], out=b)
            if not b.accepted.all() or b.fault.any():
                raise RuntimeError('Rejected action or observation fault')
            if k >= 0:
                plays += np.count_nonzero(s)
        torch.cuda.synchronize()
        seconds = perf_counter()-start
        rate = 2*N*steps/seconds
        allocated = torch.cuda.max_memory_allocated()/2**20
        # Also isolate forward throughput on a live batch, including host transfer.
        start = perf_counter()
        for _ in range(64):
            actor.forward_batch(b.packed, b.oracle)
        torch.cuda.synchronize()
        forward = 2*N*64/(perf_counter()-start)
    return dict(envs=N, workers=WORKERS, ghost_horizon=60, decision_ticks=5, native=cpu,
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, bf16_layers=len(actor.low),
                forward_seat_s=forward, end_to_end=dict(warm=warm, steps=steps, seconds=seconds,
                    seat_s=rate, plays=plays, peak_alloc_mib=allocated, baseline_ratio=rate/8976,
                    passed=rate >= .9*8976))
