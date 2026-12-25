"""Paired games, PFSP statistics and frozen policies."""
import numpy as np
import pytest

from crrlv2.models import registry, DualLaneCritic
from crrlv2.training import Collector, RolloutConfig
from crrlv2.training.league import League
from crrlv2.training.learner import host_params


def _weights(i):
    return {'w': np.array([i], dtype=np.float32)}


def test_pairing_and_decayed_statistics():
    league = League(642, 4, deck_pool='classic6')
    assert len(league.decks) == 6
    oid = league.register(_weights(0))
    a, b, c, d = (league.matchmaker(0, row) for row in range(4))
    assert a.sp and b.sp and not c.sp and not d.sp
    assert (a.seed, a.pair_id, a.blue, a.red) == (b.seed, b.pair_id, b.red, b.blue)
    assert not a.swap_player_words and b.swap_player_words
    assert (c.seed, c.pair_id, c.blue, c.red) == (d.seed, d.pair_id, d.blue, d.red)
    assert (c.p, d.p) == (0, 1) and c.oid == d.oid == oid
    assert not c.swap_player_words and not d.swap_player_words
    league._close(0, 1, b, -1)
    league._close(0, 3, d, -1)
    assert league.metrics()['clean_pairs'] == 0
    league._close(0, 0, a, 1)
    league._close(0, 2, c, 1)
    assert league.metrics()['sp_pairs'] == league.metrics()['pfsp_pairs'] == 1
    np.testing.assert_array_equal(league._stat[oid], [1, 1])
    n = 1.995 if d.arch_a == d.arch_b else 1.
    np.testing.assert_allclose(league._arch_stat[d.arch_b, d.arch_a], [n, n])
    for row, win in [(2, -1), (3, 1)]:
        league._close(0, row, league.matchmaker(0, row), win)
    np.testing.assert_allclose(league._stat[oid], [1.99, .99])
    assert not league._pins()
    assert league._wr(oid) == pytest.approx(((.99+4)/(1.99+8), 1.99))


@pytest.mark.cuda
def test_league_native_and_fault():
    league = League(642, 4, deck_pool='classic6')
    a, c = registry.build('rs_3m_gru', enabled_aux=()).cuda(), DualLaneCritic().cuda()
    oid = league.register(host_params(a))
    rollout = RolloutConfig(4, 4, workers=2, bptt_steps=2, enabled_aux=frozenset())
    with Collector(a, c, rollout, league=league) as col:
        batch = col.collect()
        assert batch.valid.all()
        assert sum(s.sp for s in league.active[0]) == league.n//2
        env = col.banks[0].env
        # Inject a fault before either leg ends, plus a rejected action in another pair.
        done, winner, fault = np.zeros((3, league.n), np.int32)
        accepted = np.ones((league.n, 2), np.int32)
        fault[2], accepted[6, 1] = 1, 0
        league.advance(0, env, done, winner, fault, accepted)
        fault[2], accepted[6, 1] = 0, 1
        done[[2, 7, 10]] = 1
        league.advance(0, env, done, winner, fault, accepted)
        assert league.metrics()['fault_pairs'] == league.metrics()['clean_pairs'] == 0
        done[:] = 0
        done[[3, 6, 11]] = 1
        league.advance(0, env, done, winner, fault, accepted)
        assert league.metrics()['fault_pairs'] == 2
        assert league.metrics()['pfsp_pairs'] == 1
        np.testing.assert_array_equal(league._stat[oid], [1., .5])
        saved = league.state_dict()
        fresh = League(642, 4, deck_pool='classic6')
        fresh.load_state_dict(saved)
        assert fresh.metrics() == league.metrics()
        assert fresh.next_pair_id == league.next_pair_id and fresh._in_use == league._in_use
        assert fresh.active == league.active and fresh.next == league.next
        assert fresh._pairs == league._pairs and fresh.fifo == league.fifo
        assert fresh.matchmaker(1, 0) == league.matchmaker(1, 0)


def test_pool_limits_and_pinning():
    league = League(42, 4)
    x = _weights(0)
    oid = league.register(x)
    x['w'][:] = -1
    assert not league.weights(oid)['w'].flags.writeable
    assert league.register(_weights(0)) == oid
    league.commit(_weights(1), 49, 1)
    assert league.pool == [oid]
    league.commit(_weights(1), 50, 2)
    assert len(league.pool) == 2
    for i in range(2, 11):
        league.commit(_weights(i), i*600, i)
    assert league.metrics()['milestone_count'] == 9
    for i in range(11, 40):
        league.register(_weights(i), 6600+i)
    league._in_use[1][0][5] = 1
    # Only unpinned milestones count toward upstream's eviction threshold.
    league.register(_weights(40), 6700)
    assert league.metrics()['milestone_count'] == 9 and 5 in league.pool
    league._in_use[1][0].clear()
    league.register(_weights(41), 6800)
    assert league.metrics()['milestone_count'] == 8 and len(league.pool) == 40
    league._in_use[0][1].update(league.pool)
    assert league.register(_weights(110)) == -1


def test_balanced_quota_hard_and_uniform():
    league = League(16, 4, pfsp_reuse_pairs=1)
    hard, easy, previous, latest = [league.register(_weights(i), i) for i in range(4)]
    league._stat[easy][:] = [1000, 999]
    league._stat[hard][:] = [1000, 1]
    rounds = np.array([league._balanced_draw() for _ in range(8000)]).reshape(-1, 4)
    assert (rounds[:, :2] == [latest, previous]).all()
    assert set(rounds[:, 2:].ravel()) == {hard, easy}
    assert (rounds[:, 2] == hard).mean() > .98
    assert (rounds[:, 3] == hard).mean() == pytest.approx(.50, abs=.04)


def test_balanced_resume_two_independent_clocks():
    league = League(16, 4)
    for i in range(7):
        league.register(_weights(i), i)
    for _ in range(17):
        league._balanced_draw()
        league._sample_decks()
    saved = league.state_dict()
    resumed = League(16, 4)
    resumed.load_state_dict(saved)
    assert [resumed._sample_decks() for _ in range(100)] == [league._sample_decks() for _ in range(100)]
    for _ in range(25):
        league._sample_decks()
    assert [resumed._balanced_draw() for _ in range(500)] == [league._balanced_draw() for _ in range(500)]
    with pytest.raises(ValueError, match='Incompatible'):
        resumed.load_state_dict(dict(saved, schema=2))


def test_classic6_independent_sampling_with_mirrors():
    league = League(123, 4, deck_pool='classic6')
    league._arch_stat[:, :, :] = [1e7, 1e7]
    league._arch_stat[0, :, 1] = 0
    league._counts['pfsp_pairs'] = 1000
    counts = np.zeros((6, 6), dtype=int)
    for _ in range(36_000):
        a, b = league._sample_decks()
        counts[a.archetype_id, b.archetype_id] += 1
    assert counts.trace() / counts.sum() == pytest.approx(1/6, abs=.01)
    np.testing.assert_allclose(counts, 1000, rtol=.16)
    a, b = League(9, 4, deck_pool='fixed')._sample_decks()
    assert a == b


def test_bounded_fifo_and_age_preserve_live_pins():
    league = League(123,4,deck_pool='classic6',max_pending_pairs_per_queue=8,max_pair_age_updates=4)
    oid = league.register(_weights(1))
    for i in range(500):
        for row in ([2,3] if i%5 else [2]):
            s = league.matchmaker(0,row)
            league._close(0,row,s,1)
            assert league.metrics()['max_fifo_len'] <= 8
            assert league._in_use[0][0][oid] == len(league.fifo[0][3])
    stats = league.metrics()
    print('500 vs 400',stats)
    assert stats['pfsp_pairs']==400 and 0 < stats['pending_pairs'] <= 8
    assert stats['expired_pairs']+stats['pending_pairs']==100
    assert stats['expired_overflow_pairs'] == stats['expired_pfsp_pairs'] == stats['expired_pairs']
    assert stats['expired_age_pairs'] == stats['expired_sp_pairs'] == 0
    league.commit(None,3,0)
    assert league.metrics()['oldest_pair_age']==3
    live = league.matchmaker(0,2)
    league.commit(None,4,0)
    assert league.metrics()['pending_pairs']==1 and league._in_use[0][0][oid]==2
    league.commit(None,7,0)
    assert league.metrics()['pending_pairs']==0 and league._in_use[0][0][oid]==1
    league._close(0,2,live,-1)
    assert not league._pins() and not league._pairs and not league._in_use[0][0]
    assert league.metrics()['pfsp_pairs']==400 and league.metrics()['expired_pairs']==101
    stats = league.metrics()
    assert stats['expired_pfsp_pairs'] == stats['expired_age_pairs'] + stats['expired_overflow_pairs'] == 101


def test_shared_queues_swap_on_different_rows_and_resume():
    league = League(642, 16, deck_pool='classic6')
    for i in range(5):
        league.register(_weights(i), i)
    first = league.matchmaker(0, 8)
    second = league.matchmaker(0, 10)
    # Neither another bank, another chip nor a self-play row can steal leg 1.
    other = [league.matchmaker(bank, row) for bank, row in [(1,9), (0,25), (0,1)]]
    assert len({s.pair_id for s in [first, second, *other]}) == 5
    saved = league.state_dict()
    restored = League(642, 16, deck_pool='classic6')
    restored.load_state_dict(saved)
    for sched in (league, restored):
        for row, orig, dest in [(8,first,15), (10,second,13)]:
            swapped = sched.matchmaker(0, dest)
            assert (swapped.leg, swapped.p, swapped.oid) == (1,1,orig.oid)
            assert (swapped.pair_id, swapped.seed, swapped.blue, swapped.red) == (
                orig.pair_id, orig.seed, orig.blue, orig.red)
            sched._close(0, dest, swapped, -1)
            sched._close(0, row, orig, 1)
        assert not sched._in_use[0][0]
        assert sched.metrics()['pfsp_pairs'] == 2
        sp = sched.matchmaker(0, 6)
        assert sp.sp and sp.pair_id == other[2].pair_id and not sp.swap_player_words
        assert sp.blue == other[2].red and sp.red == other[2].blue
        sched.commit(None, 64, 0)
        assert sched.metrics()['expired_sp_pairs'] == 1
        assert sched.metrics()['expired_pfsp_pairs'] == 2
        assert sched.metrics()['expired_age_pairs'] == 3
        for bank, row, s in [(1,9,other[0]),(0,25,other[1])]:
            sched._close(bank, row, s, 1)
        assert not sched._pins()
    assert restored.metrics() == league.metrics()
    with pytest.raises(ValueError, match='Incompatible'):
        restored.load_state_dict(dict(saved, schema=4))
