"""Configuration boundaries for the single-GPU research baseline."""
from dataclasses import asdict, fields, replace

import pytest

from crrlv2.arena_report import _purity
from crrlv2.env.schema import ROOT, Observation
from crrlv2.models import registry
from crrlv2.profiles import SECTIONS, load_profile
from crrlv2.training.schedules import training_schedule

BASE = ROOT / 'configs/baseline'


def test_baseline_and_size_override():
    cfg = load_profile(BASE)
    assert cfg == load_profile(BASE / 'run.cfg') and cfg.profile == 'rs_3m_gru'
    keys = [k for names in SECTIONS.values() for k in names.split()]
    assert sorted(keys) == sorted(f.name for f in fields(cfg))
    assert replace(cfg, profile='rs_10m_gru').enabled_aux == cfg.enabled_aux
    assert cfg.updates == 0 and cfg.max_hours == 9
    assert cfg.rollout().frozen_graph_budget_rows == 256
    assert cfg.observation == Observation() and cfg.pool == 'full900'
    assert cfg.exclude7 and cfg.exclude8
    assert cfg.rollout().self_play_frac == .5
    assert cfg.ppg_every == 0
    assert cfg.learner()['aux_grad_every'] == cfg.aux_grad_every == 25
    assert cfg.learner()['emagnet_weight'] == cfg.emagnet_weight == .01
    assert cfg.learner()['emagnet_decay'] == .995
    assert cfg.elixir_prior_kl_weight == cfg.wait_bias_init == cfg.full_elixir_leak_weight == 0.
    assert (cfg.gamma, cfg.gae_lambda_policy, cfg.gae_lambda_value) == (.9998, .99, 1.)
    assert (cfg.critic_main_weight, cfg.critic_win_loss_weight, cfg.critic_win_loss_floor) == (1., .3, .025)
    assert cfg.critic_win_loss_self_play_only and cfg.targets()['critic_win_loss_self_play_only']
    assert (cfg.replay_mix_frac, cfg.replay_stride, cfg.replay_capacity, cfg.replay_ramp_samples
            ) == (.05, 48, 12288, 4096)
    assert (cfg.actor_value_weight, cfg.opp_deck_weight, cfg.opp_cycle_weight, cfg.opp_elixir_weight
            ) == (.02, .02, .03, .02)
    assert cfg.ppg_actor_value_weight == 1. and cfg.ppg_opp_elixir_weight == .03
    assert cfg.self_cycle_weight == cfg.ppg_self_cycle_weight == .01
    assert (cfg.opp_deck_pos_weight, cfg.opp_elixir_sigma) == (1., .35)
    assert (cfg.wait_entropy_weight, cfg.card_entropy_weight, cfg.card_uniform_kl_weight,
            cfg.ppo_z_weight) == (0., 0., .002, .001)
    assert cfg.max_pending_pairs_per_queue == cfg.max_pair_age_updates == 64
    assert cfg.learner()['ppo_limits'] == (.025, .025, .09)
    classic = load_profile(ROOT / 'configs/baseline_classic6')
    assert classic == replace(cfg, pool='classic6', exclude7=False, exclude8=False)
    assert load_profile(ROOT / 'configs/baseline_xbow') == replace(classic, pool='fixed', deck='xbow')
    assert (cfg.elo_ladder, cfg.elo_reference, cfg.elo_reference_every) == ('joint', '', 4)
    assert (cfg.elo_pairs, cfg.elo_skip_pairs, cfg.equivalent_5090_factor) == (24, 12, 0.)
    assert (cfg.probe_games, cfg.probe_seed) == (8, 37301)
    smoke = load_profile(ROOT / 'configs/smoke')
    assert smoke.pool == 'classic6' and not smoke.exclude7 and not smoke.exclude8
    assert not smoke.elo_ladder and not smoke.eval_every and not smoke.probe_games
    assert smoke.emagnet_weight == 0
    assert load_profile(ROOT / 'configs/exp_smoke/magnet.cfg') == replace(smoke, emagnet_weight=.01)


def test_independent_minibatches_and_rollout_clock():
    cfg = load_profile(BASE)
    assert (cfg.rollout_steps_per_env, cfg.ppo_minibatches, cfg.critic_minibatches) == (64, 8, 16)
    rollout, opts = cfg.rollout(), cfg.learner()
    assert (rollout.ticks, rollout.workers, rollout.value_micro) == (128, 16, 256)
    assert 4 * rollout.learners * rollout.ticks == 98_304
    assert (opts['macro_ticks'], opts['critic_minibatches']) == (16, 16)
    assert (opts['actor_micro'], opts['critic_micro']) == (256, 256)
    assert opts['ppo_options']['wait_entropy_weight'] == 0.
    assert opts['ppo_options']['card_entropy_weight'] == 0.
    assert opts['ppo_options']['card_uniform_kl_weight'] == .002
    assert replace(cfg, critic_minibatches=4).learner() == dict(opts, critic_minibatches=4)
    assert replace(cfg, ppo_minibatches=4).learner() == dict(opts, macro_ticks=32)
    scaled = replace(cfg, rollout_steps_per_env=32, critic_inference_batch_size=64, env_workers_per_bank=6)
    assert scaled.rollout() == replace(rollout, ticks=64, value_micro=64, workers=6)
    assert scaled.learner() == dict(opts, macro_ticks=8)


def test_dynamic_evaluation_seeds_and_reference(tmp_path):
    path = tmp_path / 'run.cfg'
    path.write_text(f'@include "{BASE}/run.cfg"\n[evaluation]\nelo_reference="data/example"\n'
                    '[logging]\nequivalent_5090_factor=.75\n')
    cfg = load_profile(path)
    assert cfg.elo_reference == 'data/example' and cfg.equivalent_5090_factor == .75
    with pytest.raises(ValueError, match='elo_reference'):
        replace(cfg, elo_ladder='')
    end = cfg.elo_seed + cfg.elo_pairs + 2 * cfg.elo_skip_pairs
    assert replace(cfg, probe_seed=end).probe_seed == end
    for key in ('eval_seed', 'probe_seed'):
        with pytest.raises(ValueError, match='Overlapping'):
            replace(cfg, **{key: end-1})
    with pytest.raises(ValueError, match='Overlapping'):
        replace(cfg, probe_seed=cfg.eval_seed-1)
    with pytest.raises(ValueError, match='holdout'):
        replace(cfg, elo_seed=97301-(end-cfg.elo_seed)+1)
    with pytest.raises(ValueError, match='holdout'):
        replace(cfg, probe_seed=98300)


def test_independent_weights_and_report(tmp_path):
    cfg = load_profile(BASE)
    path = tmp_path / 'run.cfg'
    path.write_text(f'@include "{BASE}/run.cfg"\n[learner]\nopp_deck_weight=0\nactor_value_weight=0\n')
    changed = load_profile(path)
    assert changed == replace(cfg, opp_deck_weight=0., actor_value_weight=0.)
    assert changed.targets()['enabled_aux'] == {'opp_cycle', 'opp_elixir', 'self_cycle'}
    assert changed.learner()['ppo_options']['actor_value_weight'] == 0.
    assert changed.learner()['ppg_options']['ppg_actor_value_weight'] == 1.
    assert _purity(asdict(changed))['PrivStateAux'] == 'Yes'
    own = replace(changed, opp_elixir_weight=0., opp_cycle_weight=0.)
    assert own.enabled_aux == {'self_cycle'} and _purity(asdict(own))['PrivStateAux'] == 'Yes'
    off = replace(own, self_cycle_weight=0.)
    assert not off.rollout().enabled_aux and not off.targets()['enabled_aux']
    info = _purity(asdict(off))
    assert all(info[k] == 'No' for k in ('Prior', 'PrivStateAux', 'ValueAux', 'PPG'))
    assert info['PrivCritic'] == 'Yes'
    assert _purity(asdict(replace(off, full_elixir_leak_weight=.06)))['Prior'] == 'Yes'


@pytest.mark.parametrize('head', ['value', 'opp_deck', 'opp_cycle', 'opp_elixir', 'self_cycle'])
def test_inactive_heads_absent_and_ppg_independent(head):
    cfg = load_profile(BASE)
    assert cfg.enabled_aux == {'value', 'opp_deck', 'opp_cycle', 'opp_elixir', 'self_cycle'}
    key = 'actor_value_weight' if head == 'value' else f'{head}_weight'
    off = replace(cfg, **{key: 0.})
    assert off.enabled_aux == cfg.enabled_aux - {head}
    model = registry.build(off.profile, seed=off.seed, enabled_aux=off.enabled_aux)
    assert set(model.p) - registry.public_parameter_keys(model) == {'aux/'+k for k in off.enabled_aux}
    on = replace(off, ppg_every=2)
    assert on.enabled_aux == cfg.enabled_aux
    assert replace(on, **{f'ppg_{key}': 0.}).enabled_aux == off.enabled_aux


def test_actor_value_weight_routing():
    from crrlv2.models import DualLaneCritic
    from crrlv2.training import Learner
    cfg = replace(load_profile(BASE), cuda_graphs=False, ppg_every=2,
                  actor_value_weight=.07, ppg_actor_value_weight=.8, ppg_opp_elixir_weight=0.)
    actor = registry.build(cfg.profile, enabled_aux=cfg.enabled_aux)
    learner = Learner(actor, DualLaneCritic(), **cfg.learner())
    assert learner.weights['ppo'] == dict(value=.07, opp_deck=.02, opp_cycle=.03, opp_elixir=.02, self_cycle=.01)
    assert learner.weights['ppg'] == dict(value=.8, opp_deck=.03, opp_cycle=.03, self_cycle=.01)
    assert 'actor_value_weight' not in learner.loss_options
    assert 'ppg_actor_value_weight' not in learner.ppg_options


def test_archived_value_keys_are_only_read_by_reports():
    from crrlv2.arena_report import _recorded_config
    saved = dict(ppo_value_weight=0., ppg_value_weight=1., ppg_every=0,
                 max_pending_pairs_per_slot=8, card_entropy_weight=.006)
    archive = _recorded_config(saved)
    assert not archive.self_cycle_weight and not archive.ppg_self_cycle_weight
    assert archive.card_uniform_kl_weight == 0. and archive.card_entropy_weight == .006
    assert _purity(saved)['ValueAux'] == 'No'
    assert _purity(dict(saved, ppg_every=2))['ValueAux'] == 'Yes'
    assert 'actor_value_weight' not in saved
    with pytest.raises(ValueError, match='Ambiguous'):
        _purity(dict(saved, actor_value_weight=1.))


@pytest.mark.parametrize('section, name', [
    ('learner', 'ppo_value_weight'), ('learner', 'ppg_value_weight'),
    ('learner', 'replay_per_episode'), ('learner', 'use_action_prior'), ('learner', 'actor_value_distill'), ('learner', 'opp_hand_weight'),
    ('learner', 'spr_weight'), ('learner', 'short_hp_scale'), ('learner', 'spatial_weight'),
    ('learner', 'aux_mode'), ('learner', 'prior_decay_start'), ('learner', 'option_entropy_weight'),
    ('learner', 'gate_entropy_weight'), ('learner', 'chain_card_entropy_weight'),
    ('learner', 'macro_ticks'), ('learner', 'actor_micro'), ('learner', 'critic_micro'),
    ('rollout', 'ticks'), ('rollout', 'workers'), ('rollout', 'value_micro'),
    ('rollout', 'use_oracle'), ('rollout', 'use_phys_ghost'), ('rollout', 'use_observer_ledger'),
    ('rollout', 'critic_ghost_horizon'), ('league', 'exploiter_frac'),
])
def test_removed_switches_fail_loudly(tmp_path, section, name):
    path = tmp_path / 'run.cfg'
    path.write_text(f'[{section}]\n{name}=0\n')
    with pytest.raises(ValueError, match=f'Unknown setting {section}.{name}'):
        load_profile(path)


def test_baseline_plateau_across_old_schedule_boundaries():
    cfg = load_profile(BASE)
    assert cfg.warmup_updates == 50
    for update,frames in [(0,0), (48,48*98304), (49,49*98304), (50,50*98304), (200,15_000_000),
                          (400,30_625_000), (920,90_000_000), (1221,120_000_000), (61000,6_000_000_000)]:
        s = training_schedule(update, frames, cfg.total_frames, **cfg.learner()['schedule_options'])
        assert s['lr'] == 1.5e-4*min(1., (update+1)/50)
        assert s['lr'] * cfg.critic_lr_mult == 3e-4*min(1., (update+1)/50)
        assert s['beta_tile'] == .002


def test_single_cosine_and_independent_tile():
    cfg = replace(load_profile(BASE), elixir_prior_kl_weight=.04)

    def at(frames, recipe=cfg):
        return training_schedule(202, frames, recipe.total_frames, **recipe.learner()['schedule_options'])

    for f, expected in [(0, .04), (15_000_000, .04), (52_500_000, .02), (90_000_000, 0.), (95_000_000, 0.)]:
        assert at(f)['beta_prior'] == pytest.approx(expected)
    assert at(202 * 98_304)['beta_prior'] == pytest.approx(.03958744)
    custom = replace(cfg, elixir_prior_kl_weight=.08, elixir_prior_kl_floor=.01)
    assert at(52_500_000, custom)['beta_prior'] == pytest.approx(.045)
    for f in (0, 15_000_000, 30_625_000, 90_000_000):
        assert at(f)['beta_tile'] == at(f, custom)['beta_tile']
        assert not at(f, replace(cfg, elixir_prior_kl_weight=0.))['beta_prior']
        assert not at(f, replace(cfg, tile_entropy_weight=0.))['beta_tile']


@pytest.mark.parametrize('kwargs', [
    dict(opp_cycle_weight=-.1), dict(opp_elixir_weight=float('nan')), dict(ppg_actor_value_weight=float('inf')),
    dict(self_cycle_weight=-.1), dict(ppg_self_cycle_weight=float('nan')),
    dict(actor_value_weight=-.1),
    dict(card_uniform_kl_weight=-.1), dict(max_pending_pairs_per_queue=0),
    dict(elixir_prior_kl_floor=.05), dict(elixir_play_prob_10=1.01), dict(wait_bias_init=float('inf')),
    dict(ppo_tile_kl_limit=-1), dict(gamma=1.01), dict(opp_elixir_sigma=0), dict(critic_win_loss_floor=1.01),
    dict(aux_grad_every=-1), dict(ppg_every=-1), dict(tile_knot_fraction=1.), dict(lr_hold_fraction=1.),
    dict(max_grad_norm=0), dict(adam_beta1=1.), dict(adam_beta2=-1.), dict(replay_ramp_samples=0),
    dict(pfsp_prior_pairs=0), dict(elo_neighbors=0), dict(replay_stride=0), dict(replay_capacity=0), dict(self_play_frac=.8),
    dict(frozen_graph_budget_rows=-1), dict(frozen_graph_budget_rows=1025),
    dict(command_delay_ticks=25), dict(reaction_delay_ticks=0), dict(strict_human_obs=False),
    dict(equivalent_5090_factor=-1.), dict(elo_skip_pairs=0), dict(elo_reference_every=0),
    dict(probe_games=3), dict(probe_games=36), dict(probe_games=-4),
    dict(ppo_minibatches=0), dict(ppo_minibatches=3), dict(critic_minibatches=0),
    dict(critic_minibatches=3), dict(rollout_steps_per_env=0), dict(actor_microbatch_size=31),
    dict(critic_microbatch_size=0), dict(critic_inference_batch_size=-1), dict(env_workers_per_bank=0),
    dict(profile='apex_6m'),
])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        replace(load_profile(BASE), **kwargs)
