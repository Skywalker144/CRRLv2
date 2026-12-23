"""Strict, immutable effective training configuration."""
from dataclasses import dataclass
import math

from .env.decks import POOLS, CLASSIC6
from .models.registry import A1, LOOP_DEPTHS, PROFILES, profile_name
from .env.schema import Observation
from .training.rollout import RolloutConfig


@dataclass(frozen=True)
class TrainConfig:
    profile: str = 'apex_18m'
    seed: int = 642
    envs_per_chip: int = 128
    ticks: int = 128
    workers: int = 16
    pool: str = 'classic6'
    deck: str = 'xbow'
    exclude7: bool = False
    exclude8: bool = False
    macro_ticks: int = 16
    actor_micro: int = 384
    critic_micro: int = 512
    critic_epochs: int = 1
    ppg_every: int = 0
    total_frames: int = 6_000_000_000
    lr_scale: float = 1.
    snapshot_every: int = 50
    sharp_frac: float = .35
    adaptive_decks: bool = True
    checkpoint_every: int = 100
    export_every: int = 0
    max_pure_actors: int = 0
    export_milestone_every: int = 0
    max_pending_pairs_per_slot: int = 8
    max_pair_age_updates: int = 64
    mode: str = 'none'
    alpha: float = .01
    decay: float = .99
    compile: bool = False
    auto_plot: bool = False
    eval_every: int = 0
    eval_pairs: int = 24
    eval_opponent: str = 'data/official_weights/actor_u008100.npz'
    eval_temperature: str = 'standard'
    eval_seed: int = 7301
    updates: int = 0
    max_hours: float = 0.

    command_delay_ticks: int = 20
    use_oracle: bool = True
    use_phys_ghost: bool = True
    use_observer_ledger: bool = True
    reaction_delay_ticks: int = 0
    strict_human_obs: bool = False

    warmup_updates: int = 150
    schedule_frames: int = 0
    prior_decay_start: int = 60_000_000
    prior_decay_end: int = 3_000_000_000
    tile_decay_start: int = 100_000_000
    tile_decay_end: int = 2_500_000_000
    use_action_prior: bool = True
    leak_weight: float = .06
    gate_entropy_beta: float = 0.
    opt_entropy_beta: float = 0.
    sharp_start_frames: int = 800_000_000
    adaptive_start_frames: int = 800_000_000
    adaptive_min_pairs: int = 200
    seq_len: int = 16
    aux_mode: str = 'legacy'
    aux_phase: str = 'ppg'
    actor_value_distill: bool = True
    spr_ema_decay: float = .99
    spr_weight: float = .25
    pub_spatial_weight: float = .20
    pub_hp_weight: float = .10
    belief_v2_weight: float = 1.
    fast_data: bool = False
    cuda_graphs: bool = False
    fast_embedding: bool = False
    value_micro: int = 0
    prepack: bool = False
    frozen_graph_rows: int = 0
    refresh_updates: int = 50
    replay_mix_frac: float = .05
    gae_lambda_policy: float = .99
    gae_lambda_value: float = .99
    critic_ghost_horizon: int = 60
    anci_lr_mult: float = 1.
    think_loops_mode: str = 'fixed'
    think_loops_max: int | None = None
    think_loops_eval: int | None = None
    anci_diagnostics: bool = False
    matchup_curriculum: str = 'legacy'
    matchup_uniform_frac: float = .40
    matchup_max_share: float = .15
    br_mode: bool = False
    br_target_frac: float = .70
    br_history_frac: float = .20
    br_self_frac: float = .10
    opponent_manifest: str = ''
    exploiter_frac: float = .15
    opt_entropy_floor: float = 0.
    opt_entropy_decay_start: int = 0
    opt_entropy_decay_end: int = 0
    legacy_belief_aux: bool = True
    eval_heuristic: bool = False
    belief_label_clock: str = 'submit'
    opt_entropy_mode: str = 'legacy'
    opponent_sampling: str = 'legacy'

    @property
    def observation(self):
        return Observation(self.command_delay_ticks, self.use_oracle, self.use_phys_ghost,
                           self.use_observer_ledger, self.reaction_delay_ticks, self.strict_human_obs)

    def __post_init__(self):
        profile_name(self.profile)
        if self.belief_label_clock not in ('submit','obs') or self.opt_entropy_mode not in ('legacy','chain_card'):
            raise ValueError('Invalid belief clock or option entropy mode')
        if self.belief_label_clock=='obs' and self.aux_mode in ('belief_v2','hybrid'):
            raise ValueError('obs aligns legacy hand and elixir labels only')
        if self.opponent_sampling not in ('legacy','balanced') or (self.br_mode and self.opponent_sampling=='balanced'):
            raise ValueError('Balanced sampling requires ordinary 50% self-play')
        # Resolve omitted depths identically for Python callers and .cfg recipes.
        # The Wave 8 curriculum always needs four static slots.
        default = LOOP_DEPTHS.get(self.profile,4)
        if self.think_loops_max is None:
            object.__setattr__(self,'think_loops_max',4 if self.think_loops_mode=='curriculum' else default)
        if self.think_loops_eval is None:
            object.__setattr__(self,'think_loops_eval',default)
        if (self.think_loops_mode not in ('fixed','curriculum')
                or any(type(x) is not int or x < 1 for x in (self.think_loops_max,self.think_loops_eval))
                or (self.think_loops_mode == 'curriculum' and self.think_loops_max < 4)):
            raise ValueError('Invalid think_loops settings. Curriculum requires a maximum of at least four')
        if self.profile not in LOOP_DEPTHS and (self.think_loops_mode,self.think_loops_max,self.think_loops_eval) != ('fixed',4,4):
            raise ValueError('think_loops settings require a loop profile')
        if (self.matchup_curriculum not in ('legacy','direct')
                or type(self.br_mode) is not bool or type(self.anci_diagnostics) is not bool
                or not isinstance(self.opponent_manifest,str)):
            raise ValueError('Invalid Stage 3 configuration')
        for key, lower, upper in [('anci_lr_mult',.05,2.),('matchup_max_share',1/15,1.),
                                  ('matchup_uniform_frac',0.,1.),('exploiter_frac',0.,.5),
                                  ('br_target_frac',0.,1.),('br_history_frac',0.,1.),('br_self_frac',0.,1.)]:
            value = getattr(self,key)
            if type(value) not in (int,float) or not lower <= value <= upper:
                raise ValueError(f'Invalid {key}')
        if not math.isclose(self.br_self_frac+self.br_history_frac+self.br_target_frac,1.,abs_tol=1e-9):
            raise ValueError('BR fractions must sum to one')
        if (self.br_mode or self.opponent_manifest) and self.observation != A1:
            raise ValueError('BR and opponent manifests require A1')
        if (self.anci_lr_mult!=1. or self.anci_diagnostics) and not self.profile.startswith('anci_'):
            raise ValueError('ANCI options require an ANCI profile')
        if self.br_mode and self.br_target_frac <= 0:
            raise ValueError('BR requires a positive primary target fraction')
        for field, upper in (('replay_mix_frac', .5), ('gae_lambda_policy', 1.), ('gae_lambda_value', 1.)):
            x = getattr(self, field)
            if type(x) not in (int, float) or not 0 <= x <= upper:
                raise ValueError(f'{field} must be in [0, {upper}]')
        from .models.world_model import MODES
        if (self.aux_mode not in MODES or self.aux_phase not in ('ppo','ppg')
                or not 0 <= self.spr_ema_decay < 1
                or any(not 0 <= x < math.inf for x in (self.spr_weight,self.pub_spatial_weight,
                                                        self.pub_hp_weight,self.belief_v2_weight))):
            raise ValueError('Invalid auxiliary configuration')
        if self.aux_mode != 'legacy' and self.profile not in PROFILES:
            raise ValueError('Wave 3 heads require a recurrent A1 profile')
        if self.aux_mode == 'legacy' and self.aux_phase != 'ppg':
            raise ValueError('Legacy auxiliary heads belong to PPG')
        if type(self.legacy_belief_aux) is not bool or type(self.eval_heuristic) is not bool:
            raise ValueError('Expected boolean belief and evaluation switches')
        if not self.legacy_belief_aux and self.aux_mode != 'legacy':
            raise ValueError('legacy_belief_aux only controls legacy PPG')
        if self.cuda_graphs and self.compile:
            raise ValueError('CUDA graph training requires an eager actor')
        if self.seq_len < 1:
            raise ValueError('Expected positive seq_len')
        if self.profile in PROFILES:
            if self.observation != A1:
                raise ValueError('Research profiles require A1')
            if min(self.seq_len, self.ticks//2) > self.macro_ticks:
                from .training.sequences import check_shards
                check_shards(self.rollout(), self.macro_ticks, self.actor_micro)
            if self.seq_len < self.macro_ticks and self.macro_ticks % self.seq_len:
                raise ValueError('seq_len must divide macro_ticks when smaller')
        if self.observation != Observation() and self.export_every:
            raise ValueError('Deployment export requires the default observation contract')
        self.rollout()
        from .models.apex_deploy import temperatures
        temperatures(self.eval_temperature)
        if (self.eval_every < 0 or self.eval_pairs < 1 or self.eval_seed < 0
                or self.eval_seed+self.eval_pairs > 2**64 or not (self.eval_opponent or self.eval_heuristic)
                or min(self.updates, self.max_hours) < 0 or not math.isfinite(self.max_hours)):
            raise ValueError('invalid evaluation or run budget')
        if self.pool not in POOLS or self.deck not in CLASSIC6:
            raise ValueError('unknown deck or pool')
        if (self.seed < 0 or self.macro_ticks < 2 or self.macro_ticks % 2 or self.ticks % self.macro_ticks
                or min(self.actor_micro, self.critic_micro, self.total_frames, self.snapshot_every,
                       self.checkpoint_every, self.critic_epochs, self.max_pending_pairs_per_slot,
                       self.max_pair_age_updates) < 1
                or min(self.ppg_every, self.export_every, self.max_pure_actors, self.export_milestone_every) < 0 or self.lr_scale not in (1., .75, .5, .25)
                or not 0 <= self.sharp_frac <= 1):
            raise ValueError('invalid schedule or geometry')
        if (min(self.warmup_updates, self.schedule_frames, self.sharp_start_frames,
                self.adaptive_start_frames, self.adaptive_min_pairs) < 0
                or not 0 <= self.prior_decay_start < self.prior_decay_end
                or not 0 <= self.tile_decay_start < self.tile_decay_end
                or any(not 0 <= x < math.inf for x in
                       (self.leak_weight, self.gate_entropy_beta, self.opt_entropy_beta))):
            raise ValueError('invalid decay, league or regularization settings')
        start,end = self.opt_entropy_decay_start,self.opt_entropy_decay_end
        if (any(type(v) is not int or v < 0 for v in (start,end))
                or type(self.opt_entropy_floor) not in (float,int)
                or not 0 <= self.opt_entropy_floor < math.inf
                or (end and (start >= end or self.opt_entropy_floor > self.opt_entropy_beta))):
            raise ValueError('Invalid option entropy schedule')
        if self.export_every and profile_name(self.profile) != 'apex_18m_7way':
            raise ValueError('deployment export requires apex_18m')
        if (self.mode not in ('none', 'emagnet_fwd', 'rnad') or not 0 <= self.decay < 1
                or type(self.refresh_updates) is not int or self.refresh_updates < 1
                or not math.isfinite(self.alpha) or self.alpha < 0):
            raise ValueError('invalid magnet settings')

    def rollout(self):
        return RolloutConfig(self.envs_per_chip, self.ticks, self.workers, self.seed, self.pool,
                             self.deck, self.exclude7, self.exclude8, oracle_mode=3 if self.use_oracle else 0,
                             command_delay_ticks=self.command_delay_ticks,
                             reaction_delay_ticks=self.reaction_delay_ticks, strict_human_obs=self.strict_human_obs,
                             seq_len=self.sequence_length,value_micro=self.value_micro,
                             prepack=self.prepack, frozen_graph_rows=self.frozen_graph_rows,
                             critic_ghost_horizon=self.critic_ghost_horizon,
                             belief_label_clock=self.belief_label_clock,
                             self_play_frac=self.br_self_frac if self.br_mode else .5)

    @property
    def sequence_length(self):
        # Preserve the original short-rollout tail handling.
        return self.seq_len if self.ticks//2 > self.macro_ticks else min(self.seq_len,self.macro_ticks)

    def learner(self):
        return dict(seed=self.seed, macro_ticks=self.macro_ticks, seq_len=self.sequence_length, total_frames=self.total_frames,
                    anci_lr_mult=self.anci_lr_mult, anci_diagnostics=self.anci_diagnostics,
                    think_loops_mode=self.think_loops_mode, think_loops_max=self.think_loops_max,
                    think_loops_eval=self.think_loops_eval,
                    lr_scale=self.lr_scale, critic_epochs=self.critic_epochs, ppg_every=self.ppg_every,
                    actor_micro=self.actor_micro, critic_micro=self.critic_micro,
                    warmup_updates=self.warmup_updates, schedule_frames=self.schedule_frames,
                    prior_decay_start=self.prior_decay_start, prior_decay_end=self.prior_decay_end,
                    tile_decay_start=self.tile_decay_start, tile_decay_end=self.tile_decay_end,
                    use_action_prior=self.use_action_prior, leak_weight=self.leak_weight,
                    gate_entropy_beta=self.gate_entropy_beta, opt_entropy_beta=self.opt_entropy_beta,
                    opt_entropy_mode=self.opt_entropy_mode,
                    opt_entropy_floor=self.opt_entropy_floor, opt_entropy_decay_start=self.opt_entropy_decay_start,
                    opt_entropy_decay_end=self.opt_entropy_decay_end,
                    magnet=self.mode, alpha=self.alpha, decay=self.decay, compile=self.compile,
                    refresh_updates=self.refresh_updates,
                    aux_mode=self.aux_mode, aux_phase=self.aux_phase, actor_value_distill=self.actor_value_distill,
                    legacy_belief_aux=self.legacy_belief_aux,
                    spr_ema_decay=self.spr_ema_decay, spr_weight=self.spr_weight,
                    pub_spatial_weight=self.pub_spatial_weight, pub_hp_weight=self.pub_hp_weight,
                    belief_v2_weight=self.belief_v2_weight,
                    cuda_graphs=self.cuda_graphs, fast_embedding=self.fast_embedding)
