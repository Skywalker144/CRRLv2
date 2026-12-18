"""Paired games, PFSP statistics and frozen policies."""
import numpy as np
import pytest

from crrlv2.models import ApexActor, DualLaneCritic
from crrlv2.training import Collector, RolloutConfig, collector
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
    np.testing.assert_array_equal(league._arch_stat[d.arch_b, d.arch_a], [1, 1])
    for row, win in [(2, -1), (3, 1)]:
        league._close(0, row, league.matchmaker(0, row), win)
    np.testing.assert_allclose(league._stat[oid], [1.99, .99])
    assert not league._pins()
    league._sharp_stat[oid][:] = [4, 1]
    assert league._wr(oid) == pytest.approx(((1.99+4)/(5.99+8), 5.99))
    other = league.register(_weights(2))
    league._stat[other][:] = [20, 19]
    n, s = np.array([5.99, 20]), np.array([1.99, 19])
    m = (1-(s+4)/(n+8))**2.5+.08/np.sqrt(n+1)
    np.testing.assert_allclose(league.probabilities(league.pool), .9*m/m.sum()+.05, rtol=1.e-14)


def test_league_native_sharp_and_fault(monkeypatch):
    league = League(642, 4, deck_pool='classic6', sharp_frac=1.)
    a, c = ApexActor('apex_6m').cuda(), DualLaneCritic().cuda()
    oid = league.register(host_params(a))
    temperatures = []
    original = collector.sharpen

    def observe(act, tile, temperature):
        temperatures.append(temperature)
        return original(act, tile, temperature)

    monkeypatch.setattr(collector, 'sharpen', observe)
    with Collector(a, c, RolloutConfig(4, 4, workers=2), league=league) as col:
        batch = col.collect()
        assert batch.valid.all() and set(temperatures) == {.5}
        assert sum(s.sp for s in league.active[0]) == league.n//2
        assert all(s.sharp != s.sp for s in league.active[0])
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
        np.testing.assert_array_equal(league._sharp_stat[oid], [1., .5])
        assert not league._stat[oid].any()
        saved = league.state_dict()
        fresh = League(642, 4, deck_pool='classic6', sharp_frac=1.)
        fresh.load_state_dict(saved)
        # New-games recovery intentionally discards all in-flight legs.
        assert fresh.metrics() == dict(league.metrics(), max_fifo_len=0, pending_pairs=0, oldest_pair_age=0)
        assert fresh.next_pair_id == league.next_pair_id and not fresh._pins()
        assert fresh.active == [[], []] and not fresh._pairs
        assert fresh.matchmaker(1, 0).pair_id == saved['next_pair_id']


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
    exploiters = [league.register(_weights(100+i), i, kind='exploiter') for i in range(8)]
    league._stat[exploiters[4]][:] = [100, 99]
    league.register(_weights(108), kind='exploiter')
    assert exploiters[4] not in league.pool and len(league.pool) == 48
    assert league.metrics()['exploiter_count'] == 8
    league._in_use[0][1].update(league.pool)
    assert league.register(_weights(109), kind='exploiter') == -1
    assert league.register(_weights(110)) == -1


def test_hard_and_sharp_branches(monkeypatch):
    league = League(16, 4, sharp_frac=.35)
    hist = league.register(_weights(0), 5000)
    hard = league.register(_weights(1), kind='exploiter')
    easy = league.register(_weights(2), kind='exploiter')
    league._stat[easy][:] = [100, 99]
    candidates = []
    pick = league._pick_from

    def observe(ids):
        candidates.append(tuple(ids))
        return pick(ids)

    monkeypatch.setattr(league, '_pick_from', observe)
    sharp = 0
    for _ in range(4000):
        league._shards.clear()
        sharp += league._pick_opponent(0, 0)[1]
    assert set(candidates) == {(hard,), (hist, hard, easy)}
    assert abs(candidates.count((hard,))/4000-.25) < .03
    assert abs(sharp/4000-.35) < .03
    league.exploiter_mode = True
    candidates.clear()
    for _ in range(100):
        league._shards.clear()
        league._pick_opponent(1, 0)
    assert set(candidates) == {tuple(league.pool)}


def test_adaptive_threshold_and_weak_archetype(monkeypatch):
    league = League(123, 4, adaptive_decks=True)
    calls = []
    pick = league._pick_deck_from_arch

    def observe(groups, arch, **kwargs):
        calls.append(arch)
        return pick(groups, arch, **kwargs)

    monkeypatch.setattr(league, '_pick_deck_from_arch', observe)
    league._counts['pfsp_pairs'] = 199
    for _ in range(100):
        league._sample_decks()
    assert not calls
    league._counts['pfsp_pairs'] = 200
    league._arch_stat[:, :, :] = [500., 500.]
    league._arch_stat[3, :, 1] = 0.
    first = []
    for _ in range(3000):
        before = len(calls)
        league._sample_decks()
        if len(calls) != before:
            first.append(calls[before])
    assert abs(len(first)/3000-.5) < .04
    assert first.count(3) > len(first)*.55


def test_classic6_adaptive_sampling(monkeypatch):
    league = League(123, 4, deck_pool='classic6', adaptive_decks=True)
    league._arch_stat[:,:,:] = [1e7,1e7]
    league._arch_stat[0,:,1] = 0
    league._arch_stat[:,6:,1] = 0
    calls = []
    pick = league._pick_deck_from_arch

    def observe(groups, arch, **kwargs):
        assert groups[arch] and 0 <= arch < 6
        calls.append(arch)
        return pick(groups,arch,**kwargs)

    monkeypatch.setattr(league,'_pick_deck_from_arch',observe)
    league._counts['pfsp_pairs'] = 199
    for _ in range(100):
        a,b = league._sample_decks()
        assert a.card_ids != b.card_ids
    assert not calls
    league._counts['pfsp_pairs'] = 200
    seen = set()
    for _ in range(10000):
        a,b = league._sample_decks()
        assert a.card_ids != b.card_ids
        seen.add((a.archetype_id,b.archetype_id))
    assert len(seen) == 30 and set(calls) == set(range(6))
    print('Classic6 samples 10000, adaptive',len(calls)//2,'ordered combinations',len(seen))
    fixed = League(9,4,deck_pool='fixed',adaptive_decks=True)
    fixed._counts['pfsp_pairs'] = 201
    a,b = fixed._sample_decks()
    assert a == b


def test_bounded_fifo_and_age_preserve_live_pins():
    league = League(123,4,deck_pool='classic6',max_pending_pairs_per_slot=8,max_pair_age_updates=4)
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
