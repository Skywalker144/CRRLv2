import numpy as np
import pytest
import torch

from crrlv2.evaluation import evaluate, summarize
from crrlv2.models import registry
from crrlv2.publication import policy, publish
from crrlv2.solvers import (bradley_terry_elo, solve_projected_replicator_dynamics,
                             solve_symmetric_nash)


def test_zero_sum():
    rates = np.array([[.5, 1, 0], [0, .5, 1], [1, 0, .5]])
    for solve in [solve_symmetric_nash, solve_projected_replicator_dynamics]:
        result = solve(rates)
        np.testing.assert_allclose(result.weights, np.full(3, 1/3))
        assert result.duality_gap < 1e-8
        with pytest.raises(ValueError):
            solve(rates+.01)
    games = np.array([[0, 2], [2, 0]])
    wins = np.array([[0, 2], [0, 0]])
    elo = bradley_terry_elo(wins, games)
    np.testing.assert_allclose(elo, bradley_terry_elo(wins.T, games)[::-1])
    assert elo[0] > 1000 > elo[1]
    assert summarize([dict(blue=0, red=1, winner=0)], 2)['win_rates'] == [[.5]*2]*2


def test_paired_reproducibility(tmp_path):
    torch.set_num_threads(1)
    path = publish(tmp_path, registry.build('rs_3m_gru'), 0)
    args = dict(entrants=[f'standard@{path}']*2, pairs=1, seed=123,
                pool='classic6', deck='xbow', exclude7=None, exclude8=None, device='cuda')
    report = evaluate(**args)
    assert report['opening_ticks'] == 80
    assert report['engine_semantics_version'] == registry.A1.versions['engine_semantics_version']
    a, b = report['results']
    assert a['blue'] == b['red'] and a['red'] == b['blue']
    for key in ('winner', 'tick', 'seed', 'decks', 'plays'):
        assert a[key] == b[key]
    assert report['elo'] == [1000, 1000]
    assert evaluate(**args) == report


def test_distinct_weights(tmp_path):
    import json

    torch.set_num_threads(1)
    left = publish(tmp_path, registry.build('rs_3m_gru'), 0)
    right = publish(tmp_path, registry.build('rs_3m_gru', wait_bias_init=.125), 1)
    meta = right.with_suffix('.json')
    doc = json.loads(meta.read_bytes())
    for overlay, error in [({'format':'v4'},'Expected'), ({'strict_human_obs': False}, 'contract'),
                           ({'engine_semantics_version':'crsim-d20-reaction5-v1'},'contract'),
                           ({'command_delay_ticks':25},'contract'), ({'reaction_delay_ticks':0},'contract'),
                           ({'npz_sha256':'0'*64},'SHA-256 mismatch')]:
        meta.write_text(json.dumps(doc | overlay))
        with pytest.raises(ValueError, match=error):
            policy(right, 'cpu')
    meta.write_text(json.dumps(doc))
    result = evaluate([f'standard@{left}', f'1,0.7,0.8@{right}'], pairs=1, seed=8100,
                      pool='fixed', deck='xbow', exclude7=False, exclude8=True, device='cuda')
    assert len(set(p['npz_sha256'] for p in result['policies'])) == 2
    assert len(result['results']) == 2 and not result['rejections']


def test_cohort_policy_limit_and_pair_integrity():
    from crrlv2.evaluation import _clusters, COHORT_MAX_POLICIES, MODEL_CACHE_SIZE
    jobs = [dict(actors=(a,b),index=k) for k,(a,b) in enumerate(
        (pair for i in range(65) for pair in ((i,(i+1)%65),((i+1)%65,i))))]
    np.random.default_rng(8).shuffle(jobs)
    chunks = list(_clusters(jobs))
    assert MODEL_CACHE_SIZE>=65 and COHORT_MAX_POLICIES<=8
    assert sorted(j['index'] for c in chunks for j in c)==list(range(len(jobs)))
    for c in chunks:
        assert len({p for j in c for p in j['actors']})<=COHORT_MAX_POLICIES
        ids = {j['index'] for j in c}
        assert all((i^1) in ids for i in ids)
