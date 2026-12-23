"""D20 reference from b59b8a0, D25 causal boundary and public-only Actor views."""
import ctypes
import os
import shutil
from hashlib import sha256
import json
from dataclasses import asdict, replace
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from crrlv2.env.decks import CLASSIC6, fixed
from crrlv2.env.engine import CrSimVecEnvV2, Engine, vector
from crrlv2.models.apex_deploy import extract_legal_masks
from crrlv2.env.schema import ROOT, Observation
from crrlv2.publication import policy
from crrlv2.provenance import validate_identity
from crrlv2.training import checkpoint as cp
from crrlv2.models import ApexActor, DualLaneCritic
from crrlv2.models.symmetry import sanitize_public_obs
from crrlv2.models.primitives import BF16
from crrlv2.models.export import export_actor
from crrlv2.profiles import load_profile
from crrlv2.experiment import experiment_plan, _initialize, _ensure_policies
from crrlv2.training.learner import load_params, host_params
from crrlv2.training.collector import Collector
from crrlv2.training.replay import TerminalReplay
from crrlv2.training.returns import prepare_targets




@pytest.fixture
def folder():
    (ROOT/"data/tmp").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT/"data/tmp") as path:
        yield Path(path)


def opening(env):
    for i in range(env.num_envs):
        env.set_env_decks(i, fixed(), fixed('hog-cycle'))
        env.set_env_next_seed(i, 818 + i//2)
    env.reset()
    zero = np.zeros(env.num_envs, np.int32)
    for _ in range(72):
        b = env.step_v4(zero, zero, zero, zero, oracle_mode=0)
    return b, zero


def play_first(b):
    slot, tile = np.argwhere(extract_legal_masks(b.packed[0])[1])[0]
    return int(slot+1), int(tile)


def reference(**kwargs):
    digest = sha256()
    with vector(8, workers=2, **kwargs) as env:
        batch, z = opening(env)
        slot, tile = play_first(batch)
        opts = dict(layout=2, n_chip=4, first_side=np.arange(8,dtype=np.uint8)%2)
        for t in range(16):
            h = env.pack_v4(**opts)
            c = env.pack_v4(**opts, oracle_mode=3)
            assert not h.fault.any() and not c.fault.any()
            np.testing.assert_array_equal(h.packed, c.packed)
            np.testing.assert_array_equal(h.oracle, c.expand_h2c())
            for x in (h.packed, h.oracle, c.oracle, c.counts):
                digest.update(x.tobytes())
            digest.update(env.get_env_state_hash(0).to_bytes(8,'little'))
            one = (np.arange(8)==0).astype(np.int32) if not t else z
            env.step_v4(one*slot, one*tile, z, z, oracle_mode=0)
    return digest.hexdigest()


def test_d20_golden():
    assert reference(command_delay_ticks=20) == 'dd852ad4c25756b1bbbac64b1605315ec34247184abd938d44f954578a6bdaad'


def test_d25_fork():
    with vector(2, command_delay_ticks=25) as env:
        b, z = opening(env)
        assert env.get_env_state_hash(0) == env.get_env_state_hash(1)
        slot, tile = play_first(b)
        for i in range(6):
            a = np.array([int(i==0),0], np.int32)
            b = env.step_v4(a*slot, a*tile, z, z)
            assert b.accepted.all() and not b.fault.any()
            if i < 5:
                np.testing.assert_array_equal(b.packed[2], b.packed[3])
                np.testing.assert_array_equal(b.oracle[2], b.oracle[3])
                assert tuple(b.packed[:2,185]) == (1,0)
            else:
                assert not b.packed[:2,185].any()
                assert b.packed[2,24] and not b.packed[3,24]


def test_smoke_resume(folder):
    cfg, run = folder/'smoke.cfg', folder/'run'
    cfg.write_text(f'@include "{ROOT}/configs/smoke/run.cfg"\n[run]\nprofile=apex_10m\n'
                   '[rollout]\ncommand_delay_ticks=25\nuse_oracle=false\n'
                   'use_phys_ghost=false\nuse_observer_ledger=false\n'
                   '[learner]\nactor_micro=12\ncritic_micro=16\nppg_every=2\n[logging]\nauto_plot=false\n')
    cmd = ['bash','scripts/run.sh','run','--config',cfg,'--run-dir',run,'--publish-history','--updates','1']
    for u in (1,2):
        p = subprocess.run(cmd + (['--resume'] if u==2 else []), cwd=ROOT, timeout=180,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert p.returncode == 0, p.stdout
        _, meta = cp.load(run/'checkpoints', verify_only=True)
        assert meta['update'] == u
        snapshot = policy(run/'policies'/f'actor_u{u:06d}.npz','cpu')
        assert snapshot.observation == Observation(25, False, False, False)
        row = json.loads((run/"metrics.jsonl").read_text().splitlines()[-1])
        assert not row["targets"]["engine_faults"] and row["targets"]["need_aux"] == (u == 2)


def queen_position(env):
    d = fixed(['ArcherQueen', *CLASSIC6['xbow'][1:]])
    for i in range(env.num_envs):
        env.set_env_decks(i, d, fixed())
        env.set_env_next_seed(i, 2)
    env.reset()
    z = np.zeros(env.num_envs,np.int32)
    for _ in range(72):
        b = env.step_v4(z,z,z,z,oracle_mode=0)
    assert b.packed[0,1] & 65535 == d.card_ids[0]
    tile = np.flatnonzero(extract_legal_masks(b.packed[0])[1][0])[0]
    for i in range(60):
        b = env.step_v4(z+int(i==0), z+int(tile) if not i else z, z, z, oracle_mode=0)
        assert b.accepted.all() and not b.fault.any()
        if b.packed[0,176] & 48:
            return
    pytest.fail('expected legal champion ability')


def words(a):
    return torch.from_numpy(a.view(np.int32))


def test_native_h0_and_drop():
    with vector(2, command_delay_ticks=25) as env:
        queen_position(env)
        opts = dict(layout=2,first_side=np.zeros(2,np.uint8),oracle_mode=0)
        h = env.pack_v4(**opts,drop=np.array([[0,0],[1,1]],np.uint8))
        assert h.oracle is None and not h.fault.any()
        assert h.packed[0,46] and h.packed[0,9] and h.packed[1,176] & (1<<18)
        env.set_ghost_options(0, god=False, ability=False, idle_mode=1)
        native = env.pack_v4(**opts)
        actual = sanitize_public_obs(words(h.packed),use_phys_ghost=False).numpy()
        for a,b in ((0,88),(104,366),(384,3200)):
            np.testing.assert_array_equal(actual[:,a:b],native.packed[:,a:b].view(np.int32))


@torch.no_grad()
def test_actor_views_and_mixed_seats():
    with vector(1, command_delay_ticks=25) as env:
        queen_position(env)
        full = env.pack_v4()
        env.set_ghost_options(0, god=False, ability=False, idle_mode=1)
        bare = env.pack_v4(oracle_mode=0)
    u, o = words(full.packed).cuda(), words(full.oracle).cuda()
    original = u.clone()
    bad = u.clone()
    bad[:,15:23] = 0x1ffff
    bad[:,24:40] = 0x1ffff
    bad[:,342:366] = 1234
    f = bad[:,384:3200].view(torch.bfloat16).reshape(-1,88,64)
    f[:,15:23] = f[:,24:40] = f[:,0,7:12] = 7
    f[:,0,57] = f[:,23,19:24:2] = f[:,46:,57] = 7
    a0 = ApexActor('apex_10m',command_delay_ticks=25).eval().cuda()
    a3 = ApexActor('apex_10m',**asdict(Observation(25,False,False,False))).eval().cuda()
    for exact in (False,True):
        ref = a0(u[:1], o[:1],exact_z2=exact)
        y = a3(u[1:],o[1:],exact_z2=exact)
        for x,h in [(bad[1:],~o[1:]),(words(bare.packed[1:]).cuda(),o.new_empty(1,0))]:
            alt = a3(x,h,exact_z2=exact)
            assert torch.equal(y.act,alt.act) and torch.equal(y.tile,alt.tile)
        same = a0(u[:1],o[:1],exact_z2=exact)
        assert torch.equal(ref.act,same.act) and torch.equal(ref.tile,same.tile)
    assert torch.equal(original,u)
    # Same parameters as A0, with all oracle projections bypassed.
    a1 = ApexActor('apex_10m',command_delay_ticks=25,use_oracle=False).eval().cuda()
    ref = a0(u,torch.zeros_like(o))
    alt = a1(u,o)
    assert torch.equal(ref.act,alt.act) and torch.equal(ref.tile,alt.tile)
    masked = sanitize_public_obs(bad, use_phys_ghost=False, use_observer_ledger=False)
    assert not masked[:,15:23].any() and not masked[:,24:40].any()
    assert (masked[:,342:366] == -1).all()
    assert torch.equal(masked,sanitize_public_obs(u,use_phys_ghost=False,use_observer_ledger=False))


def test_launch_rng(folder):
    # Test-only DSO. Replay a sanitized WAIT branch independently. Own Arrows
    # fires at +21 here, making RNG(+20) observably different from RNG(+25).
    source = folder/'check.cpp'
    source.write_text("""
#define CRSIM_V4_PROBE_HELPER
#define CRSIM_PROBE_ENGINE_HASH test
#include "sim_capi_v2.cpp"
extern "C" int check(CrSimV2VecEnv* vec) {
    auto& ws = vec->workspaces[0];
    auto& eng = *ws.engine;
    auto& st = vec->envs[0].state;
    auto& state = *ws.ghost_scratch[0];
    BoardV4 board(eng,st);
    WorldPhysGhostRollout roll;
    run_phys_ghost_rollout(*vec->tables,eng,st,state,board.tw,0,false,false,roll,false,60,2,false,ws.trace.get());
    sanitize_for_public_ghost(st,state,0,false);
    const int root = state.rng.state;
    int earlier = 0;
    for (int t=1; t<=25; ++t) {
        if (!safe_engine_step(eng,state,"check")) return -1;
        if (t==20) earlier = state.rng.state;
    }
    if (roll.fault || roll.rng_at_launch != state.rng.state) return -2;
    return earlier != state.rng.state && root != state.rng.state;
}
""")
    lib = folder/'check.so'
    cxx = next(shutil.which(name) for name in ('x86_64-conda-linux-gnu-g++','g++','g++-15')
               if shutil.which(name))
    build = ROOT/'sim/build'
    objects = [build/f'{p.stem}.o' for p in sorted((ROOT/'sim/src').glob('*.cpp')) if p.stem != 'sim_capi_v2']
    subprocess.run([cxx,'-std=c++17','-O0','-march=x86-64-v3','-flto=4','-ffp-contract=off',
                    '-Wno-subobject-linkage','-fPIC','-pthread','-Isim/include','-Isim/src','-shared',
                    *objects, source,'-Wl,-z,defs','-o',lib], cwd=ROOT, check=True, env=dict(os.environ,TMPDIR=str(folder)))
    d = fixed(['Arrows','Graveyard',*CLASSIC6['xbow'][2:]])
    with CrSimVecEnvV2(1,num_threads=1,command_delay_ticks=25,lib_path=lib,auto_reset=False) as env:
        env.lib.check.argtypes = [ctypes.c_void_p]
        env.set_env_decks(0,d,d)
        env.set_env_next_seed(0,3)
        env.reset()
        for _ in range(72):
            env.step_v4([0],[0],[0],[0],oracle_mode=0)
        b = env.step_v4([4],[399],[0],[0])
        assert b.accepted.all() and not b.fault.any()
        assert env.lib.check(env._vec) == 1


def test_delay_and_clone():
    with pytest.raises(ValueError):
        vector(1,command_delay_ticks=24)
    with Engine() as engine, CrSimVecEnvV2(1,tables_handle=engine) as old, \
            CrSimVecEnvV2(1,tables_handle=engine,command_delay_ticks=25) as new:
        for env in (old,new):
            env.set_env_decks(0,fixed(),fixed())
            env.set_env_next_seed(0,37)
            env.reset()
        assert old.get_env_state_hash(0) != new.get_env_state_hash(0)
        with pytest.raises(RuntimeError,match='differ'):
            old.clone_rows_to(new,[0],[0])


def configs():
    base = load_profile(ROOT/'configs/smoke')
    return [replace(base, profile='apex_10m', command_delay_ticks=25,
                    use_oracle=i==0, use_phys_ghost=i<2, use_observer_ledger=i<3)
            for i in range(4)]


def test_joint_budget_override(folder):
    profile = folder/'exp.cfg'
    profile.write_text(f'@include "{ROOT}/configs/exp_smoke/exp.cfg"\n[experiment]\nupdates=500\n')
    plan = experiment_plan(profile, folder/'override')
    assert list(plan['groups']) == ['apex_6m'] and plan['updates'] == 500


def test_shared_publication_and_repair(folder):
    group = dict(profile='apex_10m',seed=642)
    path = folder/'initialization'/group['profile']
    receipt = _initialize(path,group)
    initial, _ = cp.load(path, mapped=True)
    for i,cfg in enumerate(configs()):
        assert cfg.observation == Observation(25,i==0,i<2,i<3)
        a, c = ApexActor(cfg.profile,**asdict(cfg.observation)), DualLaneCritic(seed=1)
        for model, key in ((a,'actor'),(c,'critic')):
            load_params(model, initial[key])
            for name,v in host_params(model).items():
                np.testing.assert_array_equal(v,initial[key][name])
        arm = folder/'runs'/str(i)
        _ensure_policies(arm, cfg, receipt, {}, 0, host_params(a))
        snap = arm/'policies/actor_u000000.npz'
        loaded = policy(snap,'cpu',mode=BF16)
        assert loaded.observation == loaded.model.observation == cfg.observation
        assert loaded.model.mode == BF16
        with pytest.raises(ValueError,match='default observation'):
            export_actor(folder/'deploy.npz',a)
        doc = loaded.manifest
        doc['use_oracle'] = 1
        snap.with_suffix('.json').write_bytes(cp.canonical(doc))
        with pytest.raises(ValueError,match='boolean'):
            policy(snap,'cpu')
        _ensure_policies(arm,cfg,receipt,{},0,host_params(a))
        assert policy(snap,'cpu').observation == cfg.observation
    for key in (*asdict(Observation()),'engine_semantics_version','observation_view_version'):
        del doc[key]
    doc['format']='crrlv2_research_policy_v1'
    snap.with_suffix('.json').write_bytes(cp.canonical(doc))
    assert policy(snap,'cpu').observation == Observation()


def test_same_rollout_critic_ppg(monkeypatch):
    from crrlv2.training import collector
    # Replay the same sampled actions through all four real collectors.
    recorded = []
    critic = DualLaneCritic(seed=7).cuda()
    sample = collector.sample
    for i, cfg in enumerate(configs()):
        def replay(*args):
            action, lp = sample(*args)
            if not i:
                recorded.append(action)
            return next(actions) if i else action, lp
        actions = iter(recorded)
        monkeypatch.setattr(collector,'sample',replay)
        actor = ApexActor(cfg.profile,**asdict(cfg.observation)).cuda()
        opts = replace(cfg.rollout(),envs_per_chip=4,ticks=48,workers=2)
        with Collector(actor,critic,opts) as env:
            b = env.collect()
            assert b.valid.all() and b.free.any()
            if i:
                assert b.oracle.shape == (4,48,6,0) and not env.verified_caps
                assert all(bank.current.oracle is None for bank in env.banks)
        labels, values, _ = prepare_targets(b,TerminalReplay(seed=5), seed=5)
        data = dict(v=b.v,vs=b.vs,tail=b.tail_packed,tail_v=b.tail_v,tail_vs=b.tail_vs,
                    **{k:v for k,v in labels.items() if k not in ('old_logp','oracle')},
                    **{'critic_'+k:v for k,v in values.items()})
        if not i:
            expected = data
        else:
            for k,x in data.items():
                assert torch.equal(x,expected[k]), k


def test_legacy_identity_and_guards(folder):
    cfg = load_profile(ROOT/'configs/smoke')
    old = asdict(cfg)
    for k in asdict(Observation()):
        old.pop(k)
    doc = dict(config=old, hashes={}, origin={})
    doc['run_id'] = sha256(cp.canonical(doc)).hexdigest()
    path = folder/'config.json'
    path.write_bytes(cp.canonical(doc))
    with pytest.raises(ValueError, match='identity'):
        validate_identity(path,cfg,{})
    doc = dict(config=asdict(cfg), hashes={}, origin={})
    doc['run_id'] = sha256(cp.canonical(doc)).hexdigest()
    path.write_bytes(cp.canonical(doc))
    assert validate_identity(path,cfg,{}) == doc
    for change in (dict(command_delay_ticks=25),dict(use_oracle=False)):
        with pytest.raises(ValueError,match='identity'):
            validate_identity(path,replace(cfg,**change),{})
    for change in (dict(command_delay_ticks=21), dict(use_phys_ghost=False), dict(use_observer_ledger=False),
                   dict(profile='apex_18m',command_delay_ticks=25,export_every=1)):
        with pytest.raises(ValueError):
            replace(cfg,**change)
