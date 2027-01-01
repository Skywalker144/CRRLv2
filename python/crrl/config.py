"""One explicit set of knobs for joint PPO, optional PPG and balanced PFSP."""
from dataclasses import dataclass, fields
import math

from .env.decks import POOLS, CLASSIC6
from .env.schema import Observation
from .models.registry import ACTION_FORECAST, profile_name
from .training.auxiliary import AUX_WEIGHT_KEYS
from .training.rollout import RolloutConfig

KL_KEYS = ('ppo_kl_target ppo_kl_tolerance ppo_kl_interval ppo_kl_beta_init '
           'ppo_kl_beta_min ppo_kl_beta_max ppo_kl_factor')


@dataclass(frozen=True)
class TrainConfig:
    profile: str = 'rs_3m_gru'
    seed: int = 642
    updates: int = 0
    max_hours: float = 0.
    total_frames: int = 6_000_000_000
    checkpoint_every: int = 25
    auto_plot: bool = False
    equivalent_5090_factor: float = 0.

    # These describe the protocol. Observation rejects any differing values.
    command_delay_ticks: int = 20
    reaction_delay_ticks: int = 5
    strict_human_obs: bool = True
    pool: str = 'full900'
    deck: str = 'xbow'
    exclude7: bool = True
    exclude8: bool = True

    envs_per_chip: int = 128
    rollout_steps_per_env: int = 64
    env_workers_per_bank: int = 16
    ppo_minibatches: int = 8
    critic_minibatches: int = 16
    bptt_steps: int = 32
    actor_microbatch_size: int = 256
    critic_microbatch_size: int = 256
    critic_inference_batch_size: int = 256
    prepack: bool = True
    frozen_graph_rows: int = 64
    frozen_graph_budget_rows: int = 256
    compile: bool = False
    fast_data: bool = True
    cuda_graphs: bool = True
    fast_embedding: bool = True

    warmup_updates: int = 50
    lr_schedule_frames: int = 120_000_000
    lr_peak: float = 1.5e-4
    lr_floor: float = 1.5e-4
    lr_hold_fraction: float = .2
    lr_scale: float = 1.
    critic_lr_mult: float = 2.
    max_grad_norm: float = 2.
    adam_beta1: float = .9
    adam_beta2: float = .99
    adam_epsilon: float = 1.e-7
    adam_weight_decay: float = 1.e-4

    wait_bias_init: float = 0.
    elixir_prior_kl_weight: float = 0.
    elixir_prior_kl_floor: float = 0.
    prior_decay_start_frames: int = 15_000_000
    prior_decay_end_frames: int = 90_000_000
    full_elixir_leak_weight: float = 0.
    full_elixir_threshold: float = 9.5
    elixir_play_prob_5: float = .025
    elixir_play_prob_7: float = .04
    elixir_play_prob_9: float = .08
    elixir_play_prob_9_65: float = .25
    elixir_play_prob_10: float = .65
    wait_entropy_weight: float = 0.
    card_entropy_weight: float = 0.
    card_uniform_kl_weight: float = .002
    tile_entropy_weight: float = .002
    tile_decay_start_frames: int = 15_000_000
    tile_decay_end_frames: int = 90_000_000
    tile_entropy_mid_ratio: float = 1.
    tile_entropy_end_ratio: float = 1.
    tile_knot_fraction: float = 5/24

    clip_ratio: float = .2
    ppo_log_ratio_limit: float = 15.
    ppo_joint_kl_limit: float = .025
    ppo_action_kl_limit: float = .025
    ppo_tile_kl_limit: float = .090
    ppo_kl_target: float = 0.
    ppo_kl_tolerance: float = .2
    ppo_kl_interval: int = 10
    ppo_kl_beta_init: float = .25
    ppo_kl_beta_min: float = .01
    ppo_kl_beta_max: float = 2.
    ppo_kl_factor: float = 1.25
    ppo_z_weight: float = .001
    actor_value_weight: float = .02
    self_cycle_weight: float = .01
    idm_weight: float = 0.
    dynamics_weight: float = 0.
    opp_deck_weight: float = .02
    opp_cycle_weight: float = .03
    opp_elixir_weight: float = .02
    opp_deck_pos_weight: float = 1.
    opp_elixir_sigma: float = .35
    emagnet_weight: float = .01
    emagnet_decay: float = .995
    slow_emagnet_weight: float = 0.
    slow_emagnet_decay: float = .9995
    aux_grad_every: int = 25

    ppg_every: int = 0
    ppg_window: int = 1
    ppg_dynamics_weight: float = 0.
    ppg_action_kl_limit: float = .020
    ppg_tile_kl_limit: float = .050
    ppg_action_kl_weight: float = 1.
    ppg_tile_kl_weight: float = .5
    ppg_z_weight: float = .001
    ppg_actor_value_weight: float = 1.
    ppg_self_cycle_weight: float = .01
    ppg_opp_deck_weight: float = .03
    ppg_opp_cycle_weight: float = .03
    ppg_opp_elixir_weight: float = .03

    gamma: float = .9998
    gae_lambda_policy: float = .99
    gae_lambda_value: float = 1.
    critic_epochs: int = 1
    critic_main_weight: float = 1.
    critic_win_loss_weight: float = .3
    critic_win_loss_self_play_only: bool = True
    critic_win_loss_floor: float = .025
    replay_mix_frac: float = .05
    replay_capacity: int = 12288
    replay_stride: int = 48
    replay_ramp_samples: int = 4096

    self_play_frac: float = .5
    pfsp_mode: str = 'legacy'
    pfsp_adaptive: bool = False
    pfsp_min_frac: float = .1
    pfsp_max_frac: float = .5
    pfsp_uniform_weight: int = 0
    pfsp_hard_weight: int = 0
    pfsp_balanced_weight: int = 0
    pfsp_half_life_updates: int = 0
    pfsp_prior_pairs: float = 8.
    pfsp_score_decay: float = .99
    pfsp_matchup_decay: float = .995
    pfsp_reuse_pairs: int = 32
    history_limit: int = 40
    milestone_limit: int = 8
    milestone_every_updates: int = 600
    snapshot_every: int = 50
    max_pending_pairs_per_queue: int = 64
    pair_by_slot: bool = False
    max_pair_age_updates: int = 64

    eval_every: int = 0
    eval_pairs: int = 24
    eval_opponent: str = ''
    eval_temperature: str = 'standard'
    eval_seed: int = 7301
    eval_heuristic: bool = True
    probe_games: int = 0
    probe_seed: int = 37301
    elo_ladder: str = 'joint'
    elo_reference: str = ''
    elo_reference_every: int = 4
    elo_skip_pairs: int = 12
    elo_seed: int = 27301
    elo_pairs: int = 24
    elo_neighbors: int = 2
    elo_bootstrap: int = 1000
    elo_pool_envs: int = 288
    elo_workers: int = 16

    def __post_init__(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if f.type is float:
                if type(v) not in (float, int) or not math.isfinite(v):
                    raise ValueError(f'{f.name} must be finite')
            elif type(v) is not f.type:
                raise ValueError(f'Invalid type for {f.name}')
            if f.name.endswith(('_weight', '_kl_limit')) and v < 0:
                raise ValueError(f'{f.name} must be nonnegative')
        object.__setattr__(self, 'profile', profile_name(self.profile))
        if self.pool not in POOLS or self.deck not in CLASSIC6:
            raise ValueError('Unknown deck or pool')
        self.observation  # Validate the three immutable protocol fields.
        if (min(self.updates, self.max_hours, self.seed, self.warmup_updates, self.lr_schedule_frames,
                self.ppg_every, self.aux_grad_every, self.equivalent_5090_factor) < 0
                or min(self.checkpoint_every, self.total_frames, self.actor_microbatch_size,
                       self.critic_microbatch_size, self.critic_epochs, self.bptt_steps,
                       self.ppo_minibatches, self.critic_minibatches, self.rollout_steps_per_env) < 1):
            raise ValueError('Invalid budget or training geometry')
        if self.cuda_graphs and self.compile:
            raise ValueError('CUDA graph training requires an eager actor')
        if self.ppg_dynamics_weight and not self.ppg_every:
            raise ValueError('PPG dynamics requires a PPG phase')
        if self.predict_dynamics:
            if self.profile in ACTION_FORECAST and self.ppg_dynamics_weight:
                raise ValueError('Action-conditioned Dynamics requires sampled PPO actions')
            minimum = 16 if self.profile in ACTION_FORECAST else {'legacy_v2': 8}.get(self.profile)
            if (minimum is None or self.bptt_steps < minimum or
                    self.rollout_steps_per_env % self.bptt_steps or self.compile):
                raise ValueError('Dynamics requires eager or CUDA graphs and complete BPTT chunks '
                                 'of at least 8 (legacy_v2) or 16 (legacy_v3 and Memento) steps')
        if self.idm_weight and (self.profile != 'board_tf' or self.bptt_steps < 25
                                or self.rollout_steps_per_env % self.bptt_steps or self.compile):
            raise ValueError('IDM requires board_tf, eager or CUDA graphs and complete BPTT chunks of at least 25 steps')
        rollout = self.rollout()
        if rollout.ticks % self.critic_minibatches:
            raise ValueError('critic_minibatches must divide 2 * rollout_steps_per_env')
        if rollout.ticks % self.ppo_minibatches:
            raise ValueError('ppo_minibatches must divide 2 * rollout_steps_per_env')
        macro = rollout.ticks // self.ppo_minibatches
        if self.ppg_window != 1:
            frames = 4 * macro * rollout.learners
            if (self.ppg_window < 2 or self.ppg_every != self.ppg_window
                    or self.rollout_steps_per_env % self.bptt_steps
                    or frames % (self.ppg_window * self.bptt_steps)):
                raise ValueError('PPG window must cover one phase with equal counts of whole sequences per minibatch')
        if self.bptt_steps > macro:
            from .training.sequences import check_shards
            check_shards(rollout, macro, self.actor_microbatch_size)
        elif macro % self.bptt_steps or self.actor_microbatch_size % self.bptt_steps:
            raise ValueError('PPO minibatches and actor_microbatch_size must contain whole BPTT sequences')
        if (not 0 <= self.lr_floor <= self.lr_peak or not 0 <= self.lr_hold_fraction < 1
                or min(self.lr_scale, self.critic_lr_mult, self.max_grad_norm, self.adam_epsilon) <= 0
                or not 0 <= self.adam_beta1 < 1 or not 0 <= self.adam_beta2 < 1
                or self.adam_weight_decay < 0 or not 0 < self.ppo_log_ratio_limit < 88):
            raise ValueError('Invalid schedule or optimizer options')
        if (not 0 < self.clip_ratio < 1 or not 0 <= self.emagnet_decay < 1
                or not 0 <= self.slow_emagnet_decay < 1
                or min(self.opp_elixir_sigma, self.opp_deck_pos_weight) <= 0):
            raise ValueError('Invalid PPO or auxiliary settings')
        if (self.ppo_kl_target < 0 or not 0 <= self.ppo_kl_tolerance < 1
                or self.ppo_kl_interval < 1 or self.ppo_kl_factor <= 1
                or not 0 < self.ppo_kl_beta_min <= self.ppo_kl_beta_init <= self.ppo_kl_beta_max
                or (self.ppo_kl_target and
                    self.ppo_kl_target * (1 + self.ppo_kl_tolerance) >= self.ppo_joint_kl_limit)):
            raise ValueError('Invalid adaptive PPO KL target, interval or penalty bounds')
        if (not all(0 <= p <= 1 for p in self.elixir_play_probs)
                or not 0 <= self.full_elixir_threshold <= 10
                or not 0 <= self.elixir_prior_kl_floor <= self.elixir_prior_kl_weight
                or not 0 <= self.prior_decay_start_frames < self.prior_decay_end_frames
                or not 0 <= self.tile_decay_start_frames < self.tile_decay_end_frames
                or not 0 < self.tile_entropy_end_ratio <= self.tile_entropy_mid_ratio <= 1
                or not 0 < self.tile_knot_fraction < 1):
            raise ValueError('Invalid elixir prior or entropy schedule')
        for key in ('gamma', 'gae_lambda_policy', 'gae_lambda_value', 'critic_win_loss_floor',
                    'pfsp_score_decay', 'pfsp_matchup_decay'):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f'{key} must be in [0, 1]')
        if (not 0 <= self.replay_mix_frac <= .5
                or min(self.replay_ramp_samples, self.replay_stride, self.replay_capacity) < 1):
            raise ValueError('Invalid replay settings')
        if (self.history_limit < 3
                or not 0 <= self.milestone_limit <= self.history_limit or self.pfsp_prior_pairs <= 0
                or min(self.snapshot_every, self.milestone_every_updates, self.pfsp_reuse_pairs,
                       self.max_pending_pairs_per_queue) < 1):
            raise ValueError('Invalid balanced PFSP settings')
        if not 0 < self.pfsp_min_frac <= self.pfsp_max_frac < 1:
            raise ValueError('Invalid PFSP fraction limits')
        if self.pfsp_adaptive and (self.pfsp_mode != 'classic6_v2'
                                   or not self.pfsp_min_frac <= 1-self.self_play_frac <= self.pfsp_max_frac):
            raise ValueError('Adaptive PFSP requires Classic6 v2 and an initial fraction inside the limits')
        if self.pfsp_mode == 'legacy':
            if (self.self_play_frac != .5 or self.max_pair_age_updates < 1 or self.pfsp_half_life_updates
                    or any(self.pfsp_weights)):
                raise ValueError('Invalid legacy PFSP settings')
        elif self.pfsp_mode == 'classic6_v2':
            if (self.pool != 'classic6' or self.exclude7 or self.exclude8 or self.pair_by_slot
                    or self.pfsp_reuse_pairs != 1 or self.max_pair_age_updates != 0
                    or self.pfsp_half_life_updates < 1 or not sum(self.pfsp_weights)
                    or rollout.self_play != self.envs_per_chip * self.self_play_frac):
                raise ValueError('Invalid Classic6 v2 PFSP settings')
        else:
            raise ValueError('Unknown PFSP mode')
        from .models.apex_deploy import temperatures
        temperatures(self.eval_temperature)
        if (self.eval_every < 0 or self.eval_pairs < 1 or self.eval_seed < 0
                or self.eval_seed+self.eval_pairs > 2**64 or not (self.eval_opponent or self.eval_heuristic)
                or not 1 <= self.elo_workers <= 128 or self.elo_pool_envs < 1 or self.elo_neighbors < 1
                or self.elo_bootstrap < 1 or self.elo_pairs < 1 or self.elo_skip_pairs < 1
                or self.elo_reference_every < 1):
            raise ValueError('Invalid evaluation or sparse Elo settings')
        if self.probe_games % 4 or not 0 <= self.probe_games <= 32:
            raise ValueError('probe_games must be 0 or a multiple of 4 up to 32')
        if self.elo_reference and self.elo_ladder != 'joint':
            raise ValueError("elo_reference requires elo_ladder = joint")
        from .eval_suite import check_seeds
        spans = [('evaluation', self.eval_seed, self.eval_pairs)]
        if self.elo_ladder:
            extra = 2 * self.elo_skip_pairs if self.elo_ladder == 'joint' else 0
            spans.append(('Elo', self.elo_seed, self.elo_pairs + extra))
        if self.probe_games:
            spans.append(('probe', self.probe_seed, self.probe_games))
        for i, (name, begin, count) in enumerate(spans):
            check_seeds(begin, count)
            for other, start, size in spans[:i]:
                if max(begin, start) < min(begin + count, start + size):
                    raise ValueError(f'Overlapping {name} and {other} seed ranges')

    @property
    def observation(self):
        return Observation(self.command_delay_ticks, self.reaction_delay_ticks, self.strict_human_obs)

    @property
    def elixir_play_probs(self):
        return (self.elixir_play_prob_5, self.elixir_play_prob_7, self.elixir_play_prob_9,
                self.elixir_play_prob_9_65, self.elixir_play_prob_10)

    @property
    def enabled_aux(self):
        return frozenset(head for head, key in AUX_WEIGHT_KEYS.items()
                         if getattr(self, key) or (self.ppg_every and getattr(self, 'ppg_' + key)))

    @property
    def predict_dynamics(self):
        return bool(self.dynamics_weight or self.ppg_dynamics_weight)

    def targets(self):
        return self._options('profile enabled_aux idm_weight dynamics_weight ppg_dynamics_weight fast_data replay_mix_frac replay_ramp_samples critic_win_loss_self_play_only '
                             'gae_lambda_policy gae_lambda_value gamma')

    @property
    def pfsp_weights(self):
        return self.pfsp_uniform_weight, self.pfsp_hard_weight, self.pfsp_balanced_weight

    def make_league(self):
        from .training.league import League
        from .training.pfsp import Classic6Sampler
        sampler = (Classic6Sampler(self.pfsp_weights, self.pfsp_half_life_updates)
                   if self.pfsp_mode == 'classic6_v2' else None)
        return League(self.seed, self.envs_per_chip, deck_pool=self.pool, history_every=self.snapshot_every,
                      sampler=sampler, **self._options(
                          'deck exclude7 exclude8 self_play_frac pfsp_adaptive pfsp_min_frac pfsp_max_frac '
                          'pfsp_prior_pairs pfsp_score_decay '
                          'pfsp_matchup_decay pfsp_reuse_pairs history_limit milestone_limit '
                          'milestone_every_updates max_pending_pairs_per_queue pair_by_slot max_pair_age_updates'))

    def rollout(self):
        # Two interleaved banks share one storage axis. Configuration uses the clock of a single game.
        return RolloutConfig(
            ticks=2 * self.rollout_steps_per_env, workers=self.env_workers_per_bank,
            value_micro=self.critic_inference_batch_size,
            **self._options('envs_per_chip seed pool deck exclude7 exclude8 command_delay_ticks '
                            'reaction_delay_ticks strict_human_obs bptt_steps prepack frozen_graph_rows '
                            'frozen_graph_budget_rows self_play_frac pfsp_adaptive enabled_aux cuda_graphs'))

    def learner(self):
        return dict(
            macro_ticks=2 * self.rollout_steps_per_env // self.ppo_minibatches,
            actor_micro=self.actor_microbatch_size, critic_micro=self.critic_microbatch_size,
            kl_options=self._options(KL_KEYS) if self.ppo_kl_target else None,
            **self._options('seed bptt_steps total_frames lr_scale critic_epochs critic_minibatches ppg_every ppg_window ppg_dynamics_weight '
                            'critic_lr_mult emagnet_weight emagnet_decay slow_emagnet_weight slow_emagnet_decay '
                            'aux_grad_every opp_elixir_sigma idm_weight dynamics_weight '
                            'opp_deck_pos_weight compile cuda_graphs fast_embedding'),
            schedule_options=self._options(
                'warmup_updates lr_schedule_frames lr_peak lr_floor lr_hold_fraction '
                'prior_decay_start_frames prior_decay_end_frames elixir_prior_kl_weight elixir_prior_kl_floor '
                'tile_decay_start_frames tile_decay_end_frames tile_entropy_weight tile_entropy_mid_ratio '
                'tile_entropy_end_ratio tile_knot_fraction'),
            ppo_options=self._options(
                'elixir_play_probs clip_ratio ppo_log_ratio_limit full_elixir_leak_weight full_elixir_threshold '
                'ppo_z_weight actor_value_weight self_cycle_weight opp_deck_weight opp_cycle_weight opp_elixir_weight '
                'wait_entropy_weight card_entropy_weight card_uniform_kl_weight'),
            ppg_options=self._options(
                'ppg_action_kl_weight ppg_tile_kl_weight ppg_actor_value_weight ppg_z_weight '
                'ppg_self_cycle_weight ppg_opp_deck_weight ppg_opp_cycle_weight ppg_opp_elixir_weight'),
            critic_options=self._options('critic_main_weight critic_win_loss_weight critic_win_loss_floor'),
            ppo_limits=(self.ppo_joint_kl_limit, self.ppo_action_kl_limit, self.ppo_tile_kl_limit),
            ppg_limits=(self.ppg_action_kl_limit, self.ppg_tile_kl_limit),
            optimizer_options=self._options('max_grad_norm adam_beta1 adam_beta2 adam_epsilon adam_weight_decay'))

    def _options(self, names):
        return {name: getattr(self, name) for name in names.split()}
