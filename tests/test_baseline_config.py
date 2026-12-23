"""Configuration boundaries for the single-GPU research baseline."""
from dataclasses import asdict, replace

import numpy as np
import pytest

from crrlv2.arena_report import _purity
from crrlv2.env.schema import ROOT
from crrlv2.models.registry import A1
from crrlv2.profiles import load_profile
from crrlv2.training.returns import short_reward
from crrlv2.training.schedules import training_schedule

BASE = ROOT / 'configs/baseline'


def test_baseline_and_size_override():
    cfg = load_profile(BASE)
    assert cfg == load_profile(BASE / 'run.cfg') == load_profile(ROOT / 'configs/exp_scale_xbow_10m')
    assert cfg.observation == A1 and (cfg.pool, cfg.deck) == ('fixed', 'xbow')
    assert cfg.opponent_sampling == 'balanced' and cfg.rollout().self_play_frac == .5
    assert not (cfg.br_mode or cfg.exploiter_frac or cfg.opponent_manifest or cfg.sharp_frac)
    assert replace(cfg, profile='rs_3m_gru', updates=375, eval_every=25) == load_profile(
        ROOT / 'configs/exp_scale_xbow_3m')


def test_independent_weights_and_report(tmp_path):
    cfg = load_profile(BASE)
    path = tmp_path / 'run.cfg'
    path.write_text(f'@include "{BASE}/run.cfg"\n[learner]\nopp_hand_weight=0\nppo_value_weight=0\n')
    changed = load_profile(path)
    assert changed == replace(cfg, opp_hand_weight=0., ppo_value_weight=0.)
    assert changed.targets()['belief_targets'] == ('opp_elx',)
    assert changed.learner()['ppo_options']['ppo_value_weight'] == 0.
    assert changed.learner()['ppg_options']['ppg_value_weight'] == 1.
    assert _purity(asdict(changed))['PrivStateAux'] == 'Yes'
    off = replace(changed, opp_elixir_weight=0., ppg_value_weight=0., wait_bias_init=0.,
                  mana_prior_kl_weight=0., full_elixir_leak_weight=0.)
    assert off.rollout().belief_label_clock == 'off' and not off.targets()['belief_targets']
    info = _purity(asdict(off))
    assert all(info[k] == 'No' for k in ('Prior', 'PrivStateAux', 'ValDistill'))
    assert info['PrivCritic'] == 'Yes'
    assert _purity(asdict(replace(off, full_elixir_leak_weight=.06)))['Prior'] == 'Yes'


@pytest.mark.parametrize('name', ['use_action_prior', 'actor_value_distill', 'legacy_belief_aux', 'leak_weight'])
def test_removed_switches_fail_loudly(tmp_path, name):
    path = tmp_path / 'run.cfg'
    path.write_text(f'[learner]\n{name}=0\n')
    with pytest.raises(ValueError, match=f'Unknown setting learner.{name}'):
        load_profile(path)


def test_single_cosine_and_independent_tile():
    cfg = load_profile(BASE)

    def at(frames, recipe=cfg):
        return training_schedule(202, frames, recipe.total_frames, **recipe.learner()['schedule_options'])

    for f, expected in [(0, .04), (15_000_000, .04), (52_500_000, .02), (90_000_000, 0.), (95_000_000, 0.)]:
        assert at(f)['beta_prior'] == pytest.approx(expected)
    assert at(202 * 98_304)['beta_prior'] == pytest.approx(.03958744)
    custom = replace(cfg, mana_prior_kl_weight=.08, mana_prior_kl_floor=.01)
    assert at(52_500_000, custom)['beta_prior'] == pytest.approx(.045)
    for f in (0, 15_000_000, 30_625_000, 90_000_000):
        assert at(f)['beta_tile'] == at(f, custom)['beta_tile']
        assert not at(f, replace(cfg, mana_prior_kl_weight=0.))['beta_prior']
        assert not at(f, replace(cfg, tile_entropy_weight=0.))['beta_tile']


def test_short_reward_uses_collector_weights():
    cfg = replace(load_profile(BASE), short_hp_weight=.5, short_hp_scale=1000.,
                  short_crown_weight=.1, short_leak_weight=0.)
    weights = cfg.rollout().short_reward
    hp = np.array([500, 0, 0, 0, 0, 0])
    crowns = np.array([0, 1])
    direct = short_reward(hp*0, hp, crowns*0, crowns, [0, 100], 1., weights=weights)
    assert direct == weights(500, -1, 100) == pytest.approx(.15)


@pytest.mark.parametrize('kwargs', [
    dict(opp_hand_weight=-.1), dict(opp_elixir_weight=float('nan')), dict(ppg_value_weight=float('inf')),
    dict(mana_prior_kl_floor=.05), dict(mana_play_prob_10=1.01), dict(wait_bias_init=float('inf')),
    dict(ppo_tile_kl_limit=-1), dict(gamma=1.01), dict(delta_hp_scale=0), dict(short_hp_scale=0),
    dict(spatial_near_steps=8), dict(tile_knot_fraction=1.), dict(lr_hold_fraction=1.),
])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        replace(load_profile(BASE), **kwargs)
