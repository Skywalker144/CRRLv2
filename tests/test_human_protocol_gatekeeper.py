"""A1 gates. Test-only state injection is linked outside both shipping DSOs."""
import ctypes
from dataclasses import asdict, replace
from itertools import permutations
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
from crrlv2.env.engine import CrSimVecEnvV2, Engine, OpeningReaction, vector
from crrlv2.env.reaction import Reaction, legal_intents, stale_rejections
from crrlv2.env.schema import Observation, OPENING_TICKS, ROOT
from crrlv2.models import DualLaneCritic, registry
from crrlv2.models.apex_deploy import extract_legal_masks
from crrlv2.models.symmetry import even_hands, mirror_public, mirror_tiles, sanitize_public_obs
from crrlv2.profiles import load_profile
from crrlv2.publication import observation_from_manifest
from crrlv2.training import Collector, checkpoint
from crrlv2.training.auxiliary import AUX_TASKS, BeliefDelay, belief_labels
from crrlv2.training.rng import first_sides
from crrlv2.training.replay import TerminalReplay
from crrlv2.training.returns import compute_returns, host_rollout, prepare_targets

VIEW = Observation()
STRICT = dict(strict_human_obs=True, include_privileged=False)
PROFILE = ROOT/'configs/smoke'
DECK = fixed('GoblinBarrel Fireball Tesla Poison Ghost Knight Archer Skeletons'.split())


@pytest.fixture(scope='module')
def actor():
    torch.set_num_threads(1)
    return registry.build('rs_3m_gru', enabled_aux=AUX_TASKS).eval().cuda()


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
    with CrSimVecEnvV2(2, num_threads=1, lib_path=lib, auto_reset=False,
                       opening_ticks=0, include_privileged=True) as env:
        # Synthetic holder entries are for read-only packing after injection.
        env.lib.perturb.argtypes = [ctypes.c_void_p, ctypes.c_int]
        yield env


def ready(env, seed=3):
    for i in range(2):
        env.set_env_decks(i, DECK, DECK)
        env.set_env_next_seed(i, seed)
    env.reset()
    z = np.zeros(2, np.int32)
    for _ in range((90 - env.opening_ticks)//5):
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
    out, state = registry.step(actor, u, enabled_aux=AUX_TASKS)
    for x in (out.act, out.tile, out.value_logits, out.opp_deck_logits, out.opp_cycle_logits,
              out.opp_elixir_logits, out.self_cycle_logits, *state.values()):
        assert torch.equal(x[0], x[1]) and torch.isfinite(x).all()


@pytest.mark.parametrize('mode', [1, 3, 5])
def test_hidden_selection_and_private_state(probe, actor, mode):
    if mode == 3:
        launch(probe, 1, [165, 165], seed=1)  # Tesla
    else:
        ready(probe)
    assert probe.lib.perturb(probe._vec, 0) == 90
    assert probe.lib.perturb(probe._vec, mode) == 1
    raw = probe.pack_v4(include_privileged=True)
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
    raw = probe.pack_v4(include_privileged=True)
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
    raw = probe.pack_v4(include_privileged=True)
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
    v = mirror_public(u)
    assert torch.equal(u, mirror_public(v))
    a, m = (registry.step(actor, w, enabled_aux=AUX_TASKS)[0] for w in (u, v))
    assert torch.equal(a.act, m.act)
    assert torch.equal(a.tile, mirror_tiles(m.tile, even_hands(u)))
    for head in AUX_TASKS:
        attr = head + "_logits"
        assert torch.equal(getattr(a, attr), getattr(m, attr))


def test_native_view_guard(probe):
    ready(probe)
    raw = probe.pack_v4(include_privileged=True).packed
    assert (raw[:, 100] & 65536).all() and not (raw[:, 178] & (1 << 20)).any()
    # Invalid public markers must fail before transfer to a device. Deliberately
    # firing a device-side assertion would poison every subsequent CUDA test.
    with pytest.raises(RuntimeError, match='Player View'):
        sanitize_public_obs(torch.from_numpy(raw.view(np.int32)))
    with pytest.raises(ValueError):
        probe.pack_v4(strict_human_obs=False)
    with pytest.raises(ValueError):
        probe.pack_v4(strict_human_obs=True, include_privileged=True)
    with pytest.raises(ValueError):
        vector(2, command_delay_ticks=25)
    with vector(2) as public:
        with pytest.raises(ValueError):
            public.pack_v4(include_privileged=True)


def test_fast_opening_matches_raw_engine_and_partial_reset():
    """Retain the raw tick-zero reference. Compare both views, clocks and reset isolation."""
    assert OPENING_TICKS == 80
    wait = np.zeros(4, np.int32)
    with vector(4, workers=2, include_privileged=True) as fast, \
            vector(4, workers=2, include_privileged=True, opening_ticks=0) as raw:
        for env in fast, raw:
            for i in range(4):
                env.set_env_decks(i, DECK, fixed('hog-cycle'))
                env.set_env_next_seed(i, 980+i, swap_player_words=bool(i%2))
            _, _, meta = env.reset()
            assert (meta['tick'] == env.opening_ticks).all()
            assert (meta['next_tick'] == env.opening_ticks).all()
        assert raw.opening_ticks == 0
        for _ in range(16):
            ref = raw.step_v4(wait, wait, wait, wait)
            assert not ref.fault.any() and not (ref.packed[:, 176] & 63).any()
        for i in range(4):
            assert fast.get_env_state_hash(i) == raw.get_env_state_hash(i)
        for private in False, True:
            a, b = [env.pack_v4(include_privileged=private).packed for env in (raw, fast)]
            np.testing.assert_array_equal(a, b)
        delay = OpeningReaction()
        for tick in (80, 85, 90, 95):
            public = fast.pack_v4().packed
            frame = delay.push(public).packed
            assert (public[:, 177] == tick).all()
            assert (frame[:, 177] == (0 if tick == 80 else tick-5)).all()
            assert ((frame[:, 176] & 15 != 0) == (tick == 95)).all()
            fast.step_v4(wait, wait, wait, wait)
        fast.reset(env_mask=[False, True, False, False])
        pending = fast.pack_v4().packed
        old = delay.push(pending).packed
        np.testing.assert_array_equal(old[[1, 5]], Reaction().push(pending[[1, 5]], None).packed)
        np.testing.assert_array_equal(old[[0, 2, 3, 4, 6, 7]], public[[0, 2, 3, 4, 6, 7]])
        assert (pending[[1, 5], 177] == 80).all() and pending[0, 177] == 100
        # The blank decision did not overwrite the saved physical observation.
        after = fast.step_v4(wait, wait, wait, wait)
        np.testing.assert_array_equal(delay.push(after.packed).packed, pending)

        # Three matches will finish together. The fourth started later.
        for i in range(4):
            fast.set_env_next_seed(i, 1300+i)
            raw.set_env_next_seed(i, 1300+i)
        raw.reset()
        for _ in range(16):
            raw.step_v4(wait, wait, wait, wait)
        for _ in range(1220):
            fast.step_v4(wait, wait, wait, wait, out=after)
            if after.meta['done'].any():
                break
            delay.push(after.packed)
        assert after.meta['done'].tolist() == [True, False, True, True]
        assert after.meta['next_tick'][[0, 2, 3]].tolist() == [80]*3
        previous = delay.previous.packed.copy()
        new = delay.push(after.packed).packed
        np.testing.assert_array_equal(new[[1, 5]], previous[[1, 5]])
        assert not new[[0, 2, 3, 4, 6, 7], :178].any()
        for i in (0, 2, 3):
            assert fast.get_env_state_hash(i) == raw.get_env_state_hash(i)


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
        assert b.critic_packed[:, :2, :, 177].eq(OPENING_TICKS).all()
        assert b.packed[:, 2:4, :, 177].eq(OPENING_TICKS).all()
        assert not b.free[:, :6].any() and b.free[:, 6:8].all()
        assert b.critic_packed[:, 6:8, :, 177].eq(95).all()
        assert torch.equal(b.packed[:, 2:, :, 177]+5, b.critic_packed[:, 2:, :, 177])
        assert not b.packed[..., 88:104].any() and b.critic_packed[..., 100].all()
        next_tick = OPENING_TICKS + (cfg.ticks//2)*5
        assert b.tail_packed[..., 177].eq(next_tick).all()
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
        # Replay each bank from the same public inputs and intents, including
        # server refusals. The collected log likelihood must remain reproducible.
        for bank in range(2):
            state = registry.initial_state(actor, 4*cfg.learners)
            for tick in range(bank, cfg.ticks, 2):
                u = labels['packed'][:, tick].flatten(0, 1)
                out, state = registry.step(actor, u, state)
                acts = b.actions[:, tick].flatten(0, 1)
                state = registry.record_action(state, u, acts)
                slot, tile = acts.long().unbind(-1)
                ix = torch.arange(len(acts), device=u.device)
                a = out.act.log_softmax(-1)[ix, slot]
                t = out.tile.log_softmax(-1)[ix, (slot-1).clamp(0, 3), tile]
                lp = torch.stack((a, torch.where((slot > 0) & (slot <= 4), t, 0.)), -1)
                torch.testing.assert_close(lp, b.old_logp[:, tick].flatten(0, 1), atol=1.e-5, rtol=1.e-5)
        assert not labels['belief_valid'][:, :2].any() and labels['belief_valid'][:, 2:].all()
        assert not b.obs_belief[:, :2].any()
        assert ((b.critic_packed[..., 178] & (1 << 20)) == 0).all()
        assert ((b.packed[..., 178] & (1 << 20)) != 0).all()
        assert not (b.critic_packed[..., 178] & ((1 << 2) | (1 << 3))).any()
        following = c.collect()
        assert following.packed[:, :2, :, 177].eq(next_tick-5).all()
        assert following.critic_packed[:, :2, :, 177].eq(next_tick).all()
        labels2, _, _ = prepare_targets(following, TerminalReplay(), seed=77)
        assert labels2['belief_valid'][:, :2].all()
        # Private t-5 labels must stay connected across a rollout boundary.
        prior = torch.cat((b.critic_packed[:, -2:], following.critic_packed[:, :-2]), 1)
        expected = prior[:, :, :cfg.learners, 384 + 32*100].contiguous().view(torch.bfloat16)[..., ::2]
        assert torch.equal(labels2['opp_elixir'], expected.float() * 10)
        assert not (labels2['opp_cycle'][~labels2['opp_deck'].bool()] != -1).any()


def test_fixed_contract_and_rejected_old_manifests():
    for changes in (dict(command_delay_ticks=25), dict(reaction_delay_ticks=1),
                    dict(reaction_delay_ticks=0), dict(strict_human_obs=False)):
        with pytest.raises(ValueError):
            replace(VIEW, **changes)
    for old in (1, 2, 3):
        with pytest.raises(ValueError):
            observation_from_manifest(dict(format=f'crrlv2_research_policy_v{old}', **asdict(VIEW)))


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
        print('A1 train', r['update'], r['targets'], r['training_frames_per_second'], r['peak_reserved_gib'])
    _, header = checkpoint.load(run/'checkpoints', verify_only=True)
    with pytest.raises(ValueError, match='training configuration changed'):
        checkpoint.load(run/'checkpoints', config=dict(header['config'], reaction_delay_ticks=0),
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
    with pytest.raises(ValueError):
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


def test_belief_delay_against_independent_engine_state():
    """Check both roles against step()'s separate state export, not the label decoder."""
    decks = (fixed('hog-cycle'), fixed('Mirror Fireball Archer Knight Skeletons Xbow Tesla Log'.split()))
    sides = first_sides(4)
    delay = BeliefDelay(6)
    solo = BeliefDelay(6, {'self_cycle'})
    previous_queue, draws, own_truth = {}, {}, []
    seen, truth = [], []
    with Engine() as tables, CrSimVecEnvV2(16, tables_handle=tables, include_privileged=True,
                                          num_threads=1, auto_reset=False) as env:
        for i in range(16):
            env.set_env_decks(i, *decks)
            env.set_env_next_seed(i, 642+i)
        blue, red, _ = env.reset()
        for tick in range(46):
            packet = env.pack_v4(layout=2, n_chip=4, first_side=sides, include_privileged=True)
            old = np.empty_like(delay.previous)
            delay.push(packet.packed, old)
            other = np.empty_like(old)
            solo.push(packet.packed, other)
            np.testing.assert_array_equal(old[..., 18], other[..., 18])
            seen.append(old)
            states = []
            orders = []
            for chip in range(4):
                for row in range(6):
                    i = chip*4 + row % 4
                    side = int(sides[i]) ^ int(row >= 4)
                    obs = (blue, red)[side]
                    cycle = np.full(124, -1, np.int8)
                    for label, fields in enumerate(('opp_hand', 'opp_queue')):
                        cards, forms = obs[fields+'_ids'][i], obs[fields+'_forms'][i]
                        for j, (cid, form) in enumerate(zip(cards, forms)):
                            if cid:
                                card = 123 if form == 3 else tables.schema.v2_card_to_base[cid]
                                cycle[card-1] = (j+1) if label else 0
                    states.append((decks[1-side].card_ids, cycle, obs['priv_global'][i, 0]))
                    # Independent V2 export. Read our own order from the other
                    # perspective and count actual queue rotations, not clicks.
                    reverse = (red, blue)[side]
                    q = tuple(123 if f == 3 else int(tables.schema.v2_card_to_base[c])
                              for c,f in zip(reverse['opp_queue_ids'][i],reverse['opp_queue_forms'][i]))
                    key = (i,side)
                    filled = all(reverse['opp_hand_ids'][i]) and all(q)
                    if filled:
                        draws[key] = draws.get(key,0) + (q != previous_queue.get(key,q))
                        previous_queue[key] = q
                    orders.append(list(permutations(sorted(q[1:]))).index(q[1:])
                                  if filled and draws.get(key,0) >= 2 else -1)
            truth.append(states)
            own_truth.append(orders)
            move = np.zeros((2, 2, 16), np.int32)
            if tick == 3:  # tick 95
                # Force a visible cycle and a copied Mirror ID in the private queue.
                public = env.pack_v4().packed
                for seat in range(2):
                    legal, tiles = extract_legal_masks(public[seat*16])
                    slot = np.flatnonzero(legal[:4])[0]
                    move[seat, :, 0] = (slot+1, np.flatnonzero(tiles[slot])[0])
            if tick in (12, 21, 30, 39):
                public = env.pack_v4().packed
                for k, words in enumerate(public):
                    legal, tiles = extract_legal_masks(words)
                    choices = np.flatnonzero(legal[:4])
                    if len(choices):
                        slot = choices[-1]
                        move[k//16, :, k%16] = (slot+1, np.flatnonzero(tiles[slot])[0])
            blue, red, _ = env.step(*move.reshape(4, 16))
            assert env.last_accepted().all()

    buf = torch.from_numpy(np.stack(seen)).cuda()
    valid = torch.ones(buf.shape[:-1], dtype=torch.bool, device=buf.device)
    out = {k: t.cpu().numpy() for k, t in belief_labels(buf, valid, AUX_TASKS).items()}
    assert not out['belief_valid'][0].any() and out['belief_valid'][1:].all()
    expected = np.array(own_truth[:-1]).reshape(len(seen)-1,4,6)
    assert (out['self_cycle'][0] == -1).all()
    np.testing.assert_array_equal(out['self_cycle'][1:],expected)
    assert (expected[..., 2:4] >= 0).any() and (expected[..., 4:] >= 0).any()
    assert len(np.unique(expected[expected >= 0])) == 6
    assert not np.array_equal(out['opp_cycle'][8], out['opp_cycle'][9])
    assert out['opp_cycle'][9, 0, 0, 122] == 2
    for tick, states in enumerate(truth[:-1], 1):
        for seat, (deck, cycle, elixir) in enumerate(states):
            idx = (tick, *divmod(seat, 6))
            assert set(np.flatnonzero(out['opp_deck'][idx])+1) == set(deck)
            np.testing.assert_array_equal(out['opp_cycle'][idx], cycle)
            # One BF16 rounding of normalized 0..1 elixir at the native boundary.
            assert abs(out['opp_elixir'][idx] - 10*elixir) <= .02

    # Row-selective reset clears both self-play roles, never adjacent matches.
    reset = np.zeros((4, 4), bool)
    reset[0, 1] = True
    delay.reset(reset)
    assert not delay.previous[0, [1, 5]].any()
    assert delay.previous[0, [0, 2, 3, 4], 17].all()


def test_belief_masks_and_head_selection():
    # Missing card during draw, duplicated position, invalid deck, invalid frame.
    buf = torch.zeros((4, BeliefDelay.WIDTH), device='cuda')
    buf[:, :8] = buf[:, 8:16] = torch.arange(1, 9, device=buf.device)
    buf[:, 16:18] = buf.new_tensor([8.25, 1.])
    buf[0, 8] = 0
    buf[1, 12] = 2
    buf[2, 2] = 1
    valid = torch.tensor([True, True, True, False], device=buf.device)
    out = belief_labels(buf, valid, {'opp_cycle'})
    assert set(out) == {'opp_cycle', 'belief_valid'}
    assert out['belief_valid'].tolist() == [True, True, False, False]
    assert out['opp_cycle'][0, :8].tolist() == [-1, 0, 0, 0, 1, 2, 3, 4]
    assert out['opp_cycle'][1, :8].tolist() == [0, -1, 0, 0, -1, 2, 3, 4]
    assert (out['opp_cycle'][2:] == -1).all()
    elixir = belief_labels(buf, valid, {'opp_elixir'})
    assert set(elixir) == {'opp_elixir', 'belief_valid'}
    assert elixir['opp_elixir'].tolist() == [8.25, 8.25, 8.25, 0.]


def test_self_cycle_only_after_two_deployments_with_a_complete_deck():
    from crrlv2.training.auxiliary import _self_cycle
    deck = np.tile(np.arange(1,9), (12,1))
    cards = deck.copy()
    cards[:6,5:] = list(permutations((6,7,8)))
    plays = np.full(12,2)
    plays[6:8] = [0,1]
    cards[8,0] = 0
    cards[9,6] = cards[9,5]
    cards[10,7] = 9
    deck[11,1] = cards[11,1] = 1
    codes = _self_cycle(deck,cards,plays)
    np.testing.assert_array_equal(codes, [1,2,3,4,5,6,0,0,0,0,0,0])
    buf = torch.zeros(12,BeliefDelay.WIDTH)
    buf[:,18] = torch.from_numpy(codes)
    valid = torch.arange(12) != 2
    result = belief_labels(buf,valid,{'self_cycle'})
    assert result['self_cycle'].tolist() == [0,1,-1,3,4,5,-1,-1,-1,-1,-1,-1]
