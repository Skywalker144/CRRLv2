from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations_with_replacement

import numpy as np
import pytest

from crrl.env.schema import ROOT
from crrl.profiles import load_profile
from crrl.provenance import manifest_config
from crrl.training.pfsp import AdaptiveHistory, Classic6Sampler
from crrl.training.schedules import training_schedule


BASE = ROOT / 'configs/baseline_202612312137'


def weights(i):
    return {'w': np.array([i], dtype=np.float32)}


def test_adaptive_profile_is_opt_in():
    original = load_profile(BASE)
    cfg = load_profile(BASE/'adaptive.cfg')
    assert cfg == replace(original, pfsp_adaptive=True, actor_microbatch_size=1024)
    assert cfg.rollout().learners == 256 and cfg.make_league().adaptive.fraction == .25
    assert not {'pfsp_min_frac', 'pfsp_max_frac', 'pfsp_adaptive'} & manifest_config(original).keys()
    assert manifest_config(cfg)['pfsp_max_frac'] == .5
    assert replace(cfg, pfsp_max_frac=.7).make_league().adaptive.high == .7
    for change in (dict(pfsp_min_frac=.26), dict(pfsp_max_frac=.2), dict(pfsp_max_frac=1.)):
        with pytest.raises(ValueError):
            replace(cfg, **change)
    with pytest.raises(ValueError):
        replace(load_profile(ROOT/'configs/baseline'), pfsp_adaptive=True)


@pytest.mark.parametrize(('score', 'target'), [(0., .5), (.4, .5), (.5, .4), (.65, .25), (.85, .1)])
def test_adaptive_history_window_and_rate_limit(score, target):
    control = AdaptiveHistory(.25, .10, .50)
    for update in range(1, 401):
        control.record('hard', score)
        control.commit(update)
        if update < 100:
            assert control.fraction == .25
        if update == 100:
            assert control.fraction == pytest.approx(np.clip(target, .20, .30))
        if update == 149:
            assert control.fraction == pytest.approx(np.clip(target, .20, .30))
    assert control.fraction == pytest.approx(target)
    for update in range(401, 501):
        control.commit(update)
    assert control.metrics()['score'] is None and control.fraction == pytest.approx(target)


def test_adaptive_closed_pair_weights_and_recovery():
    cfg = load_profile(BASE/'adaptive.cfg')
    league = cfg.make_league()
    league.register(weights(0))
    for _ in range(100):
        x, y = (league.matchmaker(0, j) for j in (96, 127))
        mode = league._pairs[x.pair_id].mode
        for s in (x, y):
            league._close(0, 96, s, (1-2*s.p) * (-1 if mode == 'hard' else 1))
    x, y = (league.matchmaker(0, j) for j in (96, 127))
    league._pairs[x.pair_id].invalid = True
    for s in (x, y):
        league._close(0, 96, s, 1-2*s.p)
    pending = league.matchmaker(0, 96)
    league._close(0, 96, pending, 1-2*pending.p)
    league.commit(None, 99, 1000)
    stats = league.metrics()['adaptive_pfsp']
    assert stats['fraction'] == .25 and stats['pairs'] == 100 and stats['score'] == .4
    assert stats['modes']['hard'] == dict(pairs=60, score=0)
    assert stats['expected_hard_score'] == pytest.approx(league._wr(0)[0])
    clone = cfg.make_league()
    clone.load_state_dict(league.state_dict())
    for current in (league, clone):
        current.commit(None, 100, 1200)
        assert current.adaptive.fraction == pytest.approx(.30)
        second = current.matchmaker(0, 127)
        assert second.pair_id == pending.pair_id and second.leg == 1
        current._close(0, 127, second, 2*second.p-1)
        current.commit(None, 150, 1500)
        assert current.adaptive.metrics()['score'] == pytest.approx(40.5/101)
        current.commit(None, 200, 1700)
        assert current.adaptive.metrics()['pairs'] == 1
        assert current.adaptive.fraction == pytest.approx(.35)
    assert league.metrics() == clone.metrics()
    with pytest.raises(ValueError):
        load_profile(BASE).make_league().load_state_dict(clone.state_dict())


def test_adaptive_slots_and_optional_upper_bound():
    cfg = replace(load_profile(BASE/'adaptive.cfg'), pfsp_max_frac=.7)
    league = cfg.make_league()
    league.register(weights(0))
    for u in range(1, 501):
        league.adaptive.record('uniform', 0.)
        league.commit(None, u, u*1000)
    assert league.adaptive.fraction == pytest.approx(.7)
    specs = [league.matchmaker(bank, i) for bank in (0, 1) for i in range(league.n)]
    assert sum(not s.sp for s in specs) == 716
    league.adaptive.fraction = .1
    assert league.adaptive.slots(1024) == 103


def test_profile_and_identity():
    cfg = load_profile(BASE)
    assert cfg.profile == 'memento_v2' and cfg.pfsp_mode == 'classic6_v2'
    assert cfg.pfsp_weights == (1, 6, 3)
    assert cfg.rollout().self_play == 96 and cfg.rollout().learners == 224
    assert cfg.lr_floor == cfg.lr_peak == .0001 and cfg.warmup_updates == 50
    assert cfg.actor_value_weight == .05 and not cfg.predict_dynamics
    assert not any((cfg.self_cycle_weight, cfg.wait_entropy_weight, cfg.tile_entropy_weight,
                    cfg.card_entropy_weight, cfg.card_uniform_kl_weight))
    assert cfg.learner()['slow_emagnet_weight'] == .001
    assert manifest_config(cfg)['slow_emagnet_decay'] == .9995
    for update in (0, 49, 500, 5000):
        sch = training_schedule(update, update*114688, cfg.total_frames, **cfg.learner()['schedule_options'])
        assert sch['lr'] == pytest.approx(.0001*min((update+1)/50, 1.))
        assert not sch['beta_prior'] and not sch['beta_tile']
    legacy = load_profile(ROOT/'configs/actor_compare/memento_v2')
    assert not any(k.startswith('slow_emagnet') or k in ('pfsp_mode', 'pfsp_half_life_updates')
                   for k in manifest_config(legacy))
    assert legacy.make_league().sampler is None
    for invalid in (dict(pool='fixed'), dict(pfsp_half_life_updates=0), dict(pair_by_slot=True),
                    dict(pfsp_reuse_pairs=32), dict(pfsp_hard_weight=-1), dict(max_pair_age_updates=64),
                    dict(pfsp_uniform_weight=0, pfsp_hard_weight=0, pfsp_balanced_weight=0)):
        with pytest.raises(ValueError):
            replace(cfg, **invalid)


def test_uniform_cycles_and_priorities():
    sampler = Classic6Sampler((10, 60, 30), 100)
    rng = np.random.default_rng(123)
    pool = [4, 10, 17]
    scores = {4: .1, 10: .5, 17: .9}
    draws = [sampler.opponent(rng, pool, lambda i: (scores[i], 100)) for _ in range(12000)]
    for i in range(0, len(draws), 10):
        assert Counter(m for oid, m in draws[i:i+10]) == dict(uniform=1, hard=6, balanced=3)
    uniform = [v for v, m in draws if m == 'uniform']
    assert all(sorted(uniform[i:i+3]) == pool for i in range(0, len(uniform), 3))
    for mode, expected in [('hard', [.81, .25, .01]), ('balanced', [.09, .25, .09])]:
        counts = Counter(i for i, m in draws if m == mode)
        np.testing.assert_allclose([counts[i]/sum(counts.values()) for i in pool],
                                   np.array(expected)/sum(expected), atol=.025)


def test_independent_deck_cycles_and_swapped_ownership():
    league = replace(load_profile(BASE), pfsp_hard_weight=0, pfsp_balanced_weight=0).make_league()
    for i in range(3):
        league.register(weights(i), i)
    combos = list(combinations_with_replacement(range(6), 2))
    seen = defaultdict(list)
    colors = set()
    for i in range(63):
        x = league.matchmaker(0, 96)
        sp = league.matchmaker(0, 0)
        y = league.matchmaker(0, 113)
        assert sp.sp and sp.oid == -1 and sp.pair_id != x.pair_id
        assert (x.pair_id, x.seed, x.oid) == (y.pair_id, y.seed, y.oid)
        assert (x.leg, y.leg) == (0, 1)
        for s in (x, y):
            assert s.swap_player_words == bool(s.p ^ s.leg)
            assert (s.blue, s.red)[s.p].archetype_id == (x.arch_a, x.arch_b)[s.leg]
        colors.add((x.p, y.p))
        for s in (sp, x):
            seen[s.oid].append(tuple(sorted((s.arch_a, s.arch_b))))
        league._close(0, 113, y, 2*y.p-1)
        league._close(0, 0, sp, 1)
        league._close(0, 96, x, 1-2*x.p)
    assert colors == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert set(seen) == {-1, *league.pool}
    for oid, games in seen.items():
        for i in range(0, len(games), 21):
            assert sorted(games[i:i+21]) == combos
        if oid != -1:
            assert league._wr(oid)[0] == pytest.approx(.5)
            assert np.all(league.sampler.matchups[oid][:, :, 0] >= 1.)
    assert league.metrics()['sp_games'] == league.metrics()['pfsp_pairs'] == 63
    assert not league._pairs and not league._pins()


def test_score_age_direction_and_resume():
    cfg = load_profile(BASE)
    league = cfg.make_league()
    oid = league.register(weights(0))
    for _ in range(2):
        x, y = (league.matchmaker(0, i) for i in (96, 101))
        league._close(0, 96, x, 1-2*x.p)
        league._close(0, 101, y, 1-2*y.p)
    np.testing.assert_allclose(league._stat[oid], [1.99, 1.99])
    x = league.matchmaker(0, 96)
    league._close(0, 96, x, 1-2*x.p)
    league.commit(None, 100, 1000)
    assert league._wr(oid) == pytest.approx(((.995+4)/(.995+8), .995))
    assert league.metrics()['pfsp_opponents']['0']['age'] == 100
    clone = cfg.make_league()
    clone.load_state_dict(league.state_dict())
    for sched in (league, clone):
        y = sched.matchmaker(0, 99)
        assert x.pair_id == y.pair_id
        sched._close(0, 99, y, 2*y.p-1)
        np.testing.assert_allclose(sched._stat[oid], [.995*.99+1, .995*.99+.5])
        assert sched.metrics()['expired_pairs'] == 0
        if x.arch_a != x.arch_b:
            z = sched.sampler.matchups[oid]
            assert z[x.arch_a, x.arch_b, 1] == 1. and z[x.arch_b, x.arch_a, 1] == 0.
        for i in range(1, 5):
            sched.register(weights(i), i)
    for i in range(180):
        row = i*17 % 128
        assert league.matchmaker(1, row) == clone.matchmaker(1, row)
    assert clone.metrics() == league.metrics()


def test_faults_do_not_feed_back_into_sampling():
    league = load_profile(BASE).make_league()
    oid = league.register(weights(0))
    sp, x, y = (league.matchmaker(0, i) for i in (0, 96, 97))
    league.active[0] = [sp, x, y]
    league.advance(0, None, [0]*3, [0]*3, [1, 0, 0], [[1, 1], [1, 0], [1, 1]])
    for i, s in zip((0, 96, 97), (sp, x, y)):
        league._close(0, i, s, 1-2*s.p)
    metrics = league.metrics()
    assert metrics['fault_sp_games'] == metrics['fault_pairs'] == 1
    assert metrics['sp_games'] == metrics['pfsp_pairs'] == 0
    assert league._wr(oid) == (.5, 0)
    assert not league.sampler.matchups[oid].any()
    assert not league._pins()


def test_retire_busy_opponent_and_finish_games_after_resume():
    cfg = replace(load_profile(BASE), history_limit=3, milestone_limit=0,
                  pfsp_hard_weight=0, pfsp_balanced_weight=0)
    league = cfg.make_league()
    for i in range(3):
        league.register(weights(i), i)
    live = [league.matchmaker(0, 96) for _ in range(6)]
    assert league._pins() == {0, 1, 2}
    assert league.register(weights(3), 3) == 3
    retired, = league._pins() - set(league.pool)
    assert league.weights(retired)['w'][0] == retired
    clone = cfg.make_league()
    clone.load_state_dict(league.state_dict())
    for s in live:
        clone._close(0, 96, s, 0)
    assert clone.metrics()['pfsp_pairs'] == 3
    assert not clone._pins() and retired not in clone.snapshots
    assert set(clone.pool) == set(clone.sampler.matchups) == set(clone.snapshots)
    assert {clone.matchmaker(0, 96).oid for _ in range(6)} == set(clone.pool)
