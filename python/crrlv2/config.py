"""Strict, immutable effective training configuration."""
from dataclasses import dataclass
import math

from .env.decks import POOLS, CLASSIC6
from .models import ApexConfig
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

    @property
    def observation(self):
        return Observation(self.command_delay_ticks, self.use_oracle, self.use_phys_ghost,
                           self.use_observer_ledger, self.reaction_delay_ticks, self.strict_human_obs)

    def __post_init__(self):
        ApexConfig(self.profile)
        if self.observation != Observation() and self.export_every:
            raise ValueError('Deployment export requires the default observation contract')
        self.rollout()
        from .models.apex_deploy import temperatures
        temperatures(self.eval_temperature)
        if (self.eval_every < 0 or self.eval_pairs < 1 or self.eval_seed < 0
                or self.eval_seed+self.eval_pairs > 2**64 or not self.eval_opponent
                or min(self.updates, self.max_hours) < 0 or not math.isfinite(self.max_hours)):
            raise ValueError('invalid evaluation or run budget')
        if self.pool not in POOLS or self.deck not in CLASSIC6:
            raise ValueError('unknown deck or pool')
        if (self.seed < 0 or self.macro_ticks < 2 or self.macro_ticks % 2 or self.ticks % self.macro_ticks
                or min(self.actor_micro, self.critic_micro, self.total_frames, self.snapshot_every,
                       self.checkpoint_every, self.critic_epochs, self.max_pending_pairs_per_slot,
                       self.max_pair_age_updates) < 1
                or min(self.ppg_every, self.export_every, self.max_pure_actors, self.export_milestone_every) < 0 or self.lr_scale not in (1., .5, .25)
                or not 0 <= self.sharp_frac <= 1):
            raise ValueError('invalid schedule or geometry')
        if self.export_every and ApexConfig(self.profile).name != 'apex_18m_7way':
            raise ValueError('deployment export requires apex_18m')
        if (self.mode not in ('none', 'emagnet_fwd') or not 0 <= self.decay < 1
                or not math.isfinite(self.alpha) or self.alpha < 0):
            raise ValueError('invalid magnet settings')

    def rollout(self):
        return RolloutConfig(self.envs_per_chip, self.ticks, self.workers, self.seed, self.pool,
                             self.deck, self.exclude7, self.exclude8, oracle_mode=3 if self.use_oracle else 0,
                             command_delay_ticks=self.command_delay_ticks,
                             reaction_delay_ticks=self.reaction_delay_ticks, strict_human_obs=self.strict_human_obs)

    def learner(self):
        return dict(seed=self.seed, macro_ticks=self.macro_ticks, total_frames=self.total_frames,
                    lr_scale=self.lr_scale, critic_epochs=self.critic_epochs, ppg_every=self.ppg_every,
                    actor_micro=self.actor_micro, critic_micro=self.critic_micro,
                    magnet=self.mode, alpha=self.alpha, decay=self.decay, compile=self.compile)
