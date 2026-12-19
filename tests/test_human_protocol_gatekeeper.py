"""A1 gates. Test-only state injection is linked outside both shipping DSOs."""
import ctypes
from dataclasses import asdict, replace
import json
import os
import shutil
import subprocess
from time import perf_counter

import numpy as np
import pytest
import torch

from crrlv2 import autoelo, evaluation
from crrlv2.env.decks import fixed
from crrlv2.env.engine import CrSimVecEnvV2, vector
from crrlv2.env.reaction import Reaction, legal_intents, stale_rejections
from crrlv2.env.schema import Observation, ROOT
from crrlv2.models import ApexActor, DualLaneCritic
from crrlv2.models.symmetry import canonical, even_hands, mirror_public, mirror_tiles
from crrlv2.profiles import load_profile
from crrlv2.publication import observation_from_manifest
from crrlv2.training import Collector, checkpoint, ppo
from crrlv2.training.replay import TerminalReplay
from crrlv2.training.returns import compute_returns, host_rollout, prepare_targets

VIEW = Observation(20, False, False, False, 5, True)
STRICT = dict(strict_human_obs=True, oracle_mode=0, include_privileged=False)
PROFILE = ROOT/'configs/human_s0_smoke'
DECK = fixed('GoblinBarrel Fireball Tesla Poison Ghost Knight Archer Skeletons'.split())


@pytest.fixture(scope='module')
def actor():
    torch.set_num_threads(1)
    return ApexActor('apex_6m', **asdict(VIEW)).eval().cuda()


@pytest.fixture(scope='module')
def probe(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('gate')
    source = tmp/'gate.cpp'
    source.write_text(r"""
#include "sim_capi_v2.cpp"
extern "C" int perturb(CrSimV2VecEnv* vec, int mode) {
    auto& a = vec->envs[0].state;
    auto& b = vec->envs[1].state;
    auto& engine = *vec->workspaces[0].engine;
    if (!mode) return a.match.start_cooldown_ticks;
    if (mode == 1) {
        auto& side = b.match.sides[1];
        std::swap(side.hand.slots[0], side.hand.slots[3]);
        std::swap(side.hand.queue[0], side.hand.queue[side.hand.queue_size-1]);
        side.elixir = 99999;
        b.rng.state ^= 0x521337;
        return engine.submit_tracked_play(b, 1, 0, 4, 6, 11).given();
    }
    if (mode == 2) {
        // Both shots were really launched. Match only the currently visible
        // position and height, leaving the engine destinations untouched.
        auto& p = a.projectiles[0].state;
        auto& q = b.projectiles[0].state;
        if (p.aim_x == q.aim_x || p.aim_y == q.aim_y || p.row_index != q.row_index) return 0;
        q.x = p.x; q.y = p.y; q.z = p.z;
        return 1;
    }
    if (mode == 3) {
        // Force a full visible selection, then add 12 high-priority enemy
        // waiting buildings on the observer's half in just one world.
        for (auto* st : {&a, &b}) {
            auto& h = st->holder;
            const auto base = h.live[h.live_count-1];
            const auto& src = st->characters[base.slot];
            if (base.kind != KIND_CHARACTER || src.is_tower || !src.building || src.side != 1) return 0;
            for (int k = 0; k < (st == &a ? 41 : 53); ++k) {
                auto& r = h.live[h.live_count++];
                r = base;
                r.id = h.allocate_id(KIND_CHARACTER);
                r.slot = 12+k;
                auto& c = st->characters[r.slot];
                c = src;
                c.id = r.id;
                c.x = 2000 + 1000*(k % 12);
                c.y = 22000;
                if (k >= 41) {
                    c.state = GridEntityState::WAITING_TO_DEPLOY;
                    c.hp.hit_points = 5000;
                    c.y = 7000;
                }
            }
        }
        return 1;
    }
    if (mode == 4) {
        // A visible change in the last five ticks, including newly legal cards.
        b.match.sides[0].elixir = 0;
        b.characters[b.king_slot[1]].hp.hit_points -= 800;
        return 1;
    }
    if (mode == 6) {
        // Same visible arrow-like pair. Only b has a later second impact.
        for (auto* st : {&a, &b}) {
            auto& h = st->holder;
            auto r = h.live[0];
            if (r.kind != KIND_PROJECTILE || r.slot != 0) return 0;
            auto& p = st->projectiles[0].state;
            st->proj_chains[0].active = true;
            p.chain_pool_idx = 0;
            r.slot = 1;
            r.id = h.allocate_id(KIND_PROJECTILE);
            std::move_backward(h.live+1, h.live+h.live_count, h.live+h.live_count+1);
            h.live[1] = r;
            ++h.live_count;
            st->projectiles[1] = st->projectiles[0];
            auto& q = st->projectiles[1].state;
            q.id = r.id;
            q.delay_ms += st == &b ? 500 : 0;
        }
        return 1;
    }
    if (mode == 5) {
        auto& c = b.characters[b.king_slot[1]];
        c.reference_id = b.characters[b.king_slot[0]].id;
        c.targeting.attack_timer_ms = 173;
        c.targeting.load_timer_ms = 101;
        c.attack_count += 8;
        return 1;
    }
    return 0;
}
""")
    lib = tmp/'gate.so'
    compiler = next(shutil.which(c) for c in ('x86_64-conda-linux-gnu-g++','g++','g++-15') if shutil.which(c))
    objects = [ROOT/'sim/build'/f'{p.stem}.o' for p in sorted((ROOT/'sim/src').glob('*.cpp'))
               if p.stem != 'sim_capi_v2']
    subprocess.run([compiler, '-std=c++17', '-O0', '-march=x86-64-v3', '-flto=4', '-ffp-contract=off',
                    '-Wno-subobject-linkage', '-fPIC', '-pthread', '-Isim/include', '-Isim/src',
                    '-shared', *objects, source, '-Wl,-z,defs', '-o', lib],
                   cwd=ROOT, check=True, env=dict(os.environ, TMPDIR=str(tmp)))
    with CrSimVecEnvV2(2, num_threads=1, lib_path=lib, auto_reset=False) as env:
        # Synthetic holder entries are for read-only packing. Never simulate
        # them in a Ghost rollout or continue the game after injection.
        env.set_ghost_options(0, god=False, ability=False, idle_mode=1)
        env.lib.perturb.argtypes = [ctypes.c_void_p, ctypes.c_int]
        yield env


def ready(env, seed=3):
    for i in range(2):
        env.set_env_decks(i, DECK, DECK)
        env.set_env_next_seed(i, seed)
    env.reset()
    z = np.zeros(2, np.int32)
    for _ in range(18):
        b = env.step_v4(z, z, z, z, **STRICT)
        assert b.accepted.all() and not b.fault.any()
    assert b.packed[0, 177] == 90 and b.packed[0, 176] & 15
    return z


def launch(env, slot, tiles, seed=3, card=None):
    z = ready(env, seed)
    if card:
        index = ['GoblinBarrel', 'Fireball'].index(card)
        assert env.pack_v4(**STRICT).packed[2,slot] & 65535 == DECK.card_ids[index]
    for i in range(5):
        b = env.step_v4(z, z, z if i else z+slot, z if i else tiles, **STRICT)
        assert b.accepted.all() and not b.fault.any()
        assert b.packed[0, 177] == 95 + i*5
        assert bool(b.packed[0, 46]) == (i == 4)  # tick 110 executes in [110,115)
    return b


def cuda(w):
    return torch.from_numpy(w.view(np.int32)).cuda()


def features(w):
    return cuda(w)[:, 384:3200].view(torch.bfloat16).reshape(-1, 88, 64)


@torch.no_grad()
def invariant(actor, w):
    np.testing.assert_array_equal(w[0], w[1])
    u = cuda(w[:2])
    out = actor(u, u[:, :0])
    for x in (out.act, out.tile):
        assert torch.equal(x[0], x[1]) and torch.isfinite(x).all()


@pytest.mark.parametrize('mode', [1, 3, 5])
def test_hidden_selection_and_private_state(probe, actor, mode):
    if mode == 3:
        launch(probe, 1, [165, 165], seed=1)  # Tesla
    else:
        ready(probe)
    assert probe.lib.perturb(probe._vec, 0) == 90
    assert probe.lib.perturb(probe._vec, mode) == 1
    raw = probe.pack_v4(oracle_mode=0)
    assert not np.array_equal(raw.packed[0], raw.packed[1])
    if mode == 1:
        assert raw.packed[1, 96] and not raw.packed[0, 96]
    if mode == 3:
        assert raw.stats[6] > 0 and (raw.packed[0, 46:88] != 0).all()
    b = probe.pack_v4(**STRICT)
    assert not b.fault.any() and not b.stats[6]
    invariant(actor, b.packed)
    if mode == 3:
        assert (b.packed[0, 46:88] != 0).all()
        assert (features(b.packed)[0, 46:, 16] == 1).all()


@pytest.mark.parametrize('slot,card', [(2, 'GoblinBarrel'), (3, 'Fireball')])
def test_projectile_destinations(probe, actor, slot, card):
    launch(probe, slot, [199, 483], card=card)
    assert probe.lib.perturb(probe._vec, 2) == 1
    raw = probe.pack_v4(oracle_mode=0, include_privileged=False)
    f = features(raw.packed)
    assert f[0, 46, 10] and f[0, 46, 60] != f[1, 46, 60] and f[0, 46, 4] != f[1, 46, 4]
    b = probe.pack_v4(**STRICT)
    invariant(actor, b.packed)
    f = features(b.packed)
    assert f[0, 46, 10] and f[0, 46, 52]
    assert not f[:, 46, [3,4,24,28,36,37,56,58,59,60,61,62]].any()
    assert not (b.packed[:, 46] >> 19).any()


def test_hidden_wave_partition(probe, actor):
    launch(probe, 3, [199, 199])
    assert probe.lib.perturb(probe._vec, 6) == 1
    raw = probe.pack_v4(oracle_mode=0, include_privileged=False)
    assert not raw.packed[0, 47] and raw.packed[1, 47]
    b = probe.pack_v4(**STRICT)
    assert b.packed[0, 47] and not b.fault.any()
    invariant(actor, b.packed)


def test_visible_stealth():
    with vector(2) as env:
        z = ready(env, 1)
        for t in range(13):  # Tesla underground and Royal Ghost invisible
            b = env.step_v4(z, z, z if t else [1, 3], z if t else [165, 165], **STRICT)
            assert b.accepted.all() and not b.fault.any()
        assert (b.packed[:2, 198] != 0xffffffff).all()
        assert features(b.packed)[:2, 46, 22].eq(1).all()


@torch.no_grad()
def test_area_fields_and_exact_z2(probe, actor):
    b = launch(probe, 1, [199, 483])
    f = features(b.packed)
    assert f[0, 46, 11] and f[0, 46, 32]
    assert not f[:, 46, [33,58,60]].any()
    assert not f[:, 40:, [3,4,24,26,27,28,36,37,53,56,60,62]].any()
    assert not f[:, 0, [40,58,59,60,61,62,63]].any() and not f[:, 23, 19:32].any()
    assert not b.packed[:, 88:104].any() and not b.packed[:, 3200:].any()
    u = cuda(b.packed)
    o = u[:, :0]
    v, _ = mirror_public(u, o)
    assert torch.equal(u, mirror_public(v, o)[0])
    assert torch.equal(canonical(u, o)[0], canonical(v, o)[0])
    a, m = (actor(w, o, exact_z2=True, auxiliary=True) for w in (u, v))
    assert torch.equal(a.act, m.act)
    assert torch.equal(a.tile, mirror_tiles(m.tile, even_hands(u)))
    assert torch.equal(a.aux_spatial, m.aux_spatial.unflatten(1, (16,9)).flip(2).flatten(1,2))


def test_reaction_causality(probe, actor):
    z = ready(probe)
    delay = Reaction()
    b = probe.pack_v4(**STRICT)
    initial = b.packed.copy()
    assert not delay.push(b.packed, None).packed[:, 104:177].any()
    probe.step_v4(z, z, [0, 2], [0, 199], out=b, **STRICT)
    assert probe.lib.perturb(probe._vec, 4) == 1
    probe.pack_v4(out=b, **STRICT)
    assert (b.packed[0, 176] & 15) and not (b.packed[1, 176] & 15)
    old = delay.push(b.packed, None)
    np.testing.assert_array_equal(old.packed, initial)
    invariant(actor, old.packed)
    # Only reset rows lose their history.
    reset = initial.copy()
    reset[1, 177] = 0
    next_frame = delay.push(reset, None)
    assert not next_frame.packed[1, 104:177].any()
    np.testing.assert_array_equal(next_frame.packed[0], b.packed[0])


def test_stale_is_native_wait():
    with vector(2) as env:
        z = ready(env)
        b = env.pack_v4(**STRICT)
        assert not b.packed[:, 185].any()
        env.step_v4(z, z, z, z, **STRICT)  # react to tick 90 only at 95
        slot, tile = z+4, z+199
        assert legal_intents(b.packed[:2], slot, tile).all()
        b = env.step_v4(slot, tile, z, z, **STRICT)
        assert b.accepted.all() and not (b.packed[0, 176] & 8)
        assert b.packed[0, 185] == 1 and not b.packed[2, 46]
        b = env.step_v4([4, 0], [199, 0], z, z, **STRICT)
        assert not b.fault.any() and b.accepted.tolist() == [[0,1],[1,1]]
        assert env.get_env_state_hash(0) == env.get_env_state_hash(1)
        eligible = np.array([[True, False], [False, False]])
        assert stale_rejections(eligible, b.accepted, b.fault).sum() == 1
        assert not stale_rejections(eligible, b.accepted, b.fault+1).any()
        assert not stale_rejections(None, b.accepted, b.fault).any()
        for tick in (110, 115, 120):
            b = env.step_v4(z, z, z, z, **STRICT)
            assert b.packed[0, 177] == tick
            assert bool(b.packed[2, 46]) == (tick > 115)


@torch.no_grad()
def test_bank_links_stale_and_losses(actor):
    cfg = load_profile(PROFILE).rollout()
    critic = DualLaneCritic(seed=7).cuda()
    with Collector(actor, critic, cfg) as c:
        b = c.collect()
        assert c.metrics['stale_rejected'] == int(b.stale_rejected.sum()) > 0
        assert not c.metrics['faults'] and not c.metrics['refused']
        assert b.valid.all() and b.transition_mask.all() and not b.faults.any()
        assert torch.equal(~b.accepted, b.stale_rejected)
        assert not b.packed[:, :2, :, 104:177].any()
        assert not b.free[:, :38].any() and b.free[:, 38].all()
        assert torch.equal(b.packed[:, 2:, :, 177]+5, b.critic_packed[:, 2:, :, 177])
        assert not b.packed[..., 88:104].any() and b.critic_packed[..., 100].all()
        assert b.tail_packed[..., 177].eq(120).all()
        r = host_rollout(b)
        ret = compute_returns(r)
        assert ret.valid.all()
        # A stale rejection must pass through the same-bank GAE recursion.
        chip, t, row, _ = b.stale_rejected.nonzero()[0].tolist()
        r['v'][:] = 0
        r['tail_v'][:] = 1
        assert compute_returns(r).adv[chip, t, row] > 0
        labels, values, metrics = prepare_targets(b, TerminalReplay(seed=5), seed=5)
        assert not metrics['engine_faults'] and metrics['stale_rejected'] > 0
        assert torch.equal(labels['packed'], b.packed[:, :, :6])
        assert torch.equal(values['u'], b.critic_packed.unflatten(2, (2,4)).transpose(2,3))
        assert torch.equal(labels['adv'][:, :, :2], -labels['adv'][:, :, 4:])
        assert torch.equal(critic(values['u'][:,t].flatten(0,1)).value.view(4,4), b.v[:,t])
        for t in b.stale_rejected.any((0,2,3)).nonzero().flatten().tolist():
            u = labels['packed'][:,t].flatten(0,1)
            out = actor(u, u[:,:0])
            lp = ppo.selected(ppo.logps(out, *ppo.legal_masks(u)), b.actions[:,t].flatten(0,1))
            torch.testing.assert_close(lp, b.old_logp[:,t].flatten(0,1), atol=1.e-5, rtol=1.e-5)
        following = c.collect()
        assert following.packed[:,:2,:,177].eq(115).all()
        assert following.critic_packed[:,:2,:,177].eq(120).all()


@torch.no_grad()
def test_reaction_only_h2():
    cfg = replace(load_profile(PROFILE), strict_human_obs=False, use_phys_ghost=True,
                  use_observer_ledger=True, use_oracle=True)
    actor = ApexActor(cfg.profile, **asdict(cfg.observation)).cuda()
    with Collector(actor, DualLaneCritic().cuda(), cfg.rollout()) as c:
        b = c.collect()
        assert b.valid.all() and c.verified_caps
        assert b.oracle[:, 38:].any() and not b.oracle[:, :38].any()
        assert torch.equal(b.packed[:, 2:, :, 104:187], b.critic_packed[:, :-2, :, 104:187])
        assert not b.packed[..., 88:104].any()


def test_contracts_and_prior_manifests():
    with pytest.raises(ValueError):
        replace(VIEW, command_delay_ticks=25)
    with pytest.raises(ValueError):
        replace(VIEW, reaction_delay_ticks=1)
    for key in ('use_oracle','use_phys_ghost','use_observer_ledger'):
        with pytest.raises(ValueError):
            replace(VIEW, **{key: True})
    for key in ('reaction_delay_ticks', 'strict_human_obs'):
        changed = replace(VIEW, **{key: getattr(Observation(), key)})
        with pytest.raises(ValueError, match=key):
            evaluation.play_pooled([dict(observation=asdict(v)) for v in (VIEW, changed)], [], {}, None)
    from crrlv2.env.schema import ENGINE_VERSION, VIEW_VERSION
    doc = dict(format='crrlv2_research_policy_v2', command_delay_ticks=25,
               use_oracle=False, use_phys_ghost=False, use_observer_ledger=False,
               observation_view_version=VIEW_VERSION, engine_semantics_version=ENGINE_VERSION)
    assert observation_from_manifest(doc) == Observation(25,False,False,False)
    doc['format'] = 'crrlv2_research_policy_v3'
    with pytest.raises(ValueError):
        observation_from_manifest(doc)


def test_train_pair_and_pooled(tmp_path):
    torch.set_num_threads(1)
    run = tmp_path/'human'
    cmd = ['bash','scripts/run.sh','run','--config',PROFILE,'--run-dir',run,
           '--publish-history','--updates','2']
    p = subprocess.run(cmd, cwd=ROOT, timeout=240, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert not p.returncode, p.stdout
    rows = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
    assert len(rows) == 2 and rows[-1]['targets']['need_aux']
    for r in rows:
        assert not r['targets']['engine_faults'] and not r['collector']['nonfinite']
        assert not any(r['learn']['rollback'].values())
        assert r['targets']['stale_rejected'] > 0 and r['targets']['valid_seats'] == 1152
        print('A1 train', r['update'], r['targets'], r['learner_sps'], r['peak_reserved_gib'])
    with pytest.raises(ValueError):
        checkpoint.load(run/'checkpoints', config=asdict(replace(load_profile(PROFILE), reaction_delay_ticks=0)),
                        verify_only=True)
    paths = [run/'policies'/f'actor_u{u:06d}.npz' for u in (0,2)]
    entries = []
    for path in paths:
        file = path.with_suffix('.json')
        doc = json.loads(file.read_bytes())
        assert observation_from_manifest(doc) == VIEW
        entries.append(dict(path=str(path), manifest=checkpoint.digest(file),
                            sha256=checkpoint.digest(path), observation=asdict(VIEW)))
    args = dict(pairs=1, seed=123, pool='classic6', deck='xbow', exclude7=False, exclude8=False, device='cuda')
    entrants = [f'standard@{path}' for path in paths]
    with pytest.raises(ValueError, match='reaction_delay_ticks'):
        evaluation.evaluate([entrants[0], 'standard'], **args)
    start = perf_counter()
    report = evaluation.evaluate(entrants, **args)
    assert not report['rejections'] and report['stale_rejected'] > 0
    assert len(report['results']) == 2 and report['strict_human_obs']
    print('A1 paired', perf_counter()-start, report['results'])
    jobs = [dict(actors=(i%2,1-i%2),seed=234+i//2,decks=(DECK,DECK)) for i in range(4)]
    results = []
    stats = evaluation.play_pooled(entries,jobs,dict(autoelo.DEFAULTS, workers=1, pool_envs=1),
                                   lambda j,r:results.append(r))
    assert len(results)==4 and sum(r['stale_rejected'] for r in results)>0
    assert results[0]['state_hash']==results[1]['state_hash'] != results[2]['state_hash']
    print('A1 pooled', stats)
