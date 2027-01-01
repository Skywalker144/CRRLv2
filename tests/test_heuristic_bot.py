"""Real strict packets, physical seats, public timing and the complete card vocabulary."""
import numpy as np
import pytest

from crrl import heuristic_bot as bot
from crrl.env.decks import fixed, load_decks, MODERN, STANDARD, sample_pair
from crrl.env.engine import OpeningReaction, vector
from crrl.env.schema import OPENING_TICKS
from crrl.env.reaction import legal_intents



def _wait(env, steps=60):
    zero = np.zeros(env.num_envs, np.int32)
    batch = env.pack_v4()
    for _ in range(steps):
        env.step_v4(zero, zero, zero, zero, out=batch)
    return batch.packed.copy()


def _legal(packed, moves):
    assert moves.dtype == np.int32
    assert (legal_intents(packed, *moves.T) | (moves == 0).all(1)).all()


def test_all_training_cards_and_masks():
    # For each base card, take a real hand from a deck containing it. Check
    # behaviour with only that slot enabled (including odd/even footprints).
    decks = load_decks()
    specs = [next(d for d in decks if c in d.card_ids).spec(STANDARD) for c in range(1, 125)]
    with vector(len(specs), workers=6) as env:
        for i, deck in enumerate(specs):
            env.set_env_decks(i, deck, deck)
        missing = set(range(1, 125))
        env.reset(seed=5400)
        # Mirror and Collector cannot start in hand. Cycle real commands,
        # checking the printed base ID (a live Mirror takes its target's ID).
        for _ in range(6):
            w = _wait(env, 110)
            base = np.rint(bot._feature(w, 1, 5, 22)*256).astype(int)
            i, j = np.nonzero((w[:, 176:177] >> np.arange(4)) & 1)
            missing.difference_update(base[i, j])
            hands = w[i].copy()
            hands[:, 176] &= np.uint32(0xffffffc0) | (np.uint32(1) << j.astype(np.uint32))
            moves = bot.act(hands)
            _legal(hands, moves)
            assert np.array_equal(moves[:, 0], j+1)
            if not missing:
                break
            cycle = bot.act(w)
            assert not env.step_v4(*cycle[:len(specs)].T, *cycle[len(specs):].T).fault.any()
        assert not missing


@pytest.mark.parametrize('pool', ['classic6', 'core80', 'mixed900', 'modern'])
def test_stream_independent_of_row_order_batch_and_forbidden_words(pool):
    rng = np.random.default_rng(6017)
    n = 8
    with vector(n, workers=2, seed=7151) as env:
        modern = iter(d.spec(MODERN) for d in load_decks() if d.modern_eligible)
        for i in range(n):
            decks = (next(modern), next(modern)) if pool == 'modern' else sample_pair(pool, rng)
            env.set_env_decks(i, *decks)
        env.reset()
        batch = env.pack_v4()
        delay = OpeningReaction()
        rows = np.arange(2*n)
        direct, permuted = bot.DelayedLane(2*n), bot.DelayedLane(2*n)
        single = bot.DelayedLane(1)
        # Change both physical seat numbers and iteration order.
        ids = rng.permutation(rows)
        plays = 0
        for t in range(150):
            w = delay.push(batch.packed).packed
            original = w.copy()
            moves = direct.step(w, rows)
            assert np.array_equal(w, original)
            _legal(w, moves)
            bad = w.copy()
            # Perturb excluded token slots, nonpublic features and targeting words.
            for start, end in ((24, 40), (88, 104)):
                bad[:, start:end] = 0xffffffff
                bad[:, 384+32*start:384+32*end] = 0xffffffff
            bad[:, 240:384] = 0xffffffff
            features = bad[:, 384:].view(np.uint16).reshape(2*n, 104, 64)
            features[:, 40:88, [3, 4, 24, *range(38, 50)]] = 0x3f80
            order = rows[::-1] if t % 2 else rng.permutation(rows)
            assert np.array_equal(permuted.step(bad[order], ids[order]), moves[order])
            assert np.array_equal(single.step(w[:1], np.array([0])), moves[:1])
            if t <= 2:
                assert not moves.any()
            if t:
                assert not ((moves[:, 0] > 0) & (previous > 0)).any()
            previous = moves[:, 0]
            plays += np.count_nonzero(previous)
            env.step_v4(*moves[:n].T, *moves[n:].T, out=batch)
            assert not batch.fault.any()
        assert plays > 2*n


def test_explicit_reset_and_strict_marker():
    with vector(2, workers=1) as env:
        for i in range(2):
            env.set_env_decks(i, fixed('xbow'), fixed('log-bait'))
        env.reset()
        normal = env.pack_v4()
        normal.packed[:,178] &= np.uint32(0xffffffff ^ (1<<20))
        with pytest.raises(ValueError, match='Heuristic requires native Player View'):
            bot.act(normal.packed)
        w = _wait(env, 80)
    lane = bot.DelayedLane(4)
    moves = lane.step(w, np.arange(4))
    assert moves[:, 0].all()
    lane.kind.fill(1)
    lane.pos.fill(42)
    rows = np.array([3, 0])
    lane.reset(rows)
    assert not any(a[rows].any() for a in vars(lane).values())
    assert all(a[1:3].all() for a in vars(lane).values())
    # A decision counter reset may not be inferred from the delayed packet's tick.
    w[:, 177] = 0
    expected = moves.copy()
    expected[1:3] = 0
    assert np.array_equal(lane.step(w, np.arange(4)), expected)
    w[:, 185] = 1
    assert not bot.act(w).any()


def _set(w, slot, column, value):
    # The native wire stores two bfloat16 features in one little-endian word.
    w.view(np.uint16)[:, 768+64*slot+column] = np.float32(value).view(np.uint32) >> 16


def test_untargetable_units_are_absent_even_from_motion_history():
    with vector(1, workers=1) as env:
        env.set_env_decks(0, fixed('hog-cycle'), fixed('xbow'))
        env.reset()
        w = _wait(env, 80)
    z = w.copy()
    z[:, 46] = 65536+464
    z[:, 198] = 3200 + (9400 << 16)
    for col, val in [(9, 1), (6, .85), (29, .8), (22, 1), (35, 1)]:
        _set(z, 46, col, val)
    lane = bot.DelayedLane(2)
    assert np.array_equal(lane.step(z, np.arange(2)), bot.act(w))
    assert not lane.kind.any() and not lane.pos.any()
    _set(z, 46, 22, 0)
    lane.step(z, np.arange(2))
    assert (lane.kind[:, 0] == 464).all()
    # Reordering enemy slots must not create a fictitious displacement.
    kind = np.roll(lane.kind, 5, axis=1)
    xy = np.roll(lane.pos, 5, axis=1)
    xy[:, 5] -= 250 << 16
    dx, dy = bot._motion(kind, kind != 0, xy, lane.kind, lane.pos)
    assert not dx.any() and (dy[:, 5] == -.25).all()


def test_spell_leads_visible_cluster_but_ignores_single_unit():
    with vector(1, workers=1) as env:
        env.set_env_decks(0, fixed('log-bait'), fixed('hog-cycle'))
        env.set_env_next_seed(0, 6206)
        env.reset()
        w = _wait(env, 25)[1:]
    assert (w[0, 3] & 65535) == 98
    w[:, 176] &= 0xfffffff4  # only the Fireball
    for i in range(5):
        w[:, 46+i] = 65536+464
        w[:, 198+i] = 3000 + i*250 + (14000 << 16)
        for col, value in ((9, 1), (6, .6), (29, .58)):
            _set(w, 46+i, col, value)
        if i == 0:
            assert not bot.act(w).any()
    lane = bot.DelayedLane(1)
    prior = w.copy()
    prior[:, 176] = 0  # update motion even on forced WAIT
    prior[:, 198:203] += 250 << 16
    assert not lane.step(prior, np.array([0])).any()
    lead = lane.step(w, np.array([0]))
    stationary = bot.act(w)
    _legal(w, lead)
    assert lead[0, 0] == stationary[0, 0] == 3
    assert lead[0, 1] // 18 < stationary[0, 1] // 18


def test_live_barrel_intercept_and_tower_finish():
    # Two identical openings. Answer the first barrel on one board and let
    # it land on the other. The bot only sees the delayed projectile point.
    with vector(2, workers=1) as env:
        for i in range(2):
            env.set_env_decks(i, fixed('log-bait'), fixed('hog-cycle'))
            env.set_env_next_seed(i, 6206)
        env.reset()
        batch = env.pack_v4()
        delay = OpeningReaction()
        lane = bot.DelayedLane(1)
        intercepted = []
        for t in range(OPENING_TICKS//5, 75):
            w = delay.push(batch.packed).packed
            actions = np.zeros((4, 2), np.int32)
            if t == 19:
                assert (w[0, 2] & 65535) == 100  # Goblin Barrel
                actions[:2] = [2, 453]
                # A low tower on the other lane is lethal to Fireball.
                near = w[2:3].copy()
                near[:, 183] = 100
                finisher = bot.act(near)
                _legal(near, finisher)
                assert (near[0, finisher[0, 0]] & 65535) == 98
                assert finisher[0, 1] == 25*18+14
            # Hold other plays fixed to isolate the landing.
            if 26 <= t <= 34:
                actions[2] = lane.step(w[2:3], np.array([0]))[0]
                if actions[2, 0]:
                    intercepted.append((t, int(w[2, actions[2, 0]] & 65535)))
            _legal(w, actions)
            env.step_v4(*actions[:2].T, *actions[2:].T, out=batch)
            assert not batch.fault.any()
        assert intercepted == [(30, 105)]  # The Log
        assert batch.packed[2, 180] == 3052 > batch.packed[3, 180]


def test_bank_reuse_and_opposite_game_order():
    from crrl.evaluation import _advance, _bank

    rng = np.random.default_rng(4523)
    games = [dict(actors=(0, 1), decks=sample_pair('classic6', rng), seed=4811+i)
             for i in range(4)]

    def run(n, jobs):
        result = {}
        traces = {job['seed']: [] for job in jobs}
        def complete(job, record):
            result[job['seed']] = record
        with vector(n, workers=2) as env:
            bank = _bank(env, jobs, complete)
            agent = bot.DelayedLane(2*n)
            state = next(bank)
            while state is not None:
                frame, owners, keys, _ = state
                live = np.flatnonzero(owners >= 0)
                fresh = live[keys[live, 2] == 0]
                assert not frame.packed[fresh, :178].any()
                assert (frame.packed[live[keys[live, 2] == 1], 177] == OPENING_TICKS).all()
                agent.reset(fresh)
                moves = np.zeros((2*n, 2), np.int32)
                moves[live] = agent.step(frame.packed[live], live)
                for row in np.flatnonzero(owners[:n] >= 0):
                    traces[keys[row, 0]].append(moves[row::n].tobytes())
                state = _advance(bank, moves)
        assert len(result) == len(jobs)
        return result, traces

    assert run(4, games) == run(2, games[::-1])
