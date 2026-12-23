"""Four logical shards. Time t belongs to bank t%2, successor t+2."""
from dataclasses import dataclass
from .sequences import SequenceRollout
from .returns import ShortReward

import torch

from ..env.schema import Observation


def self_play_rows(envs, fraction):
    """Nearest even row count. Each local pair always has one ownership mode."""
    return 2 * round(envs * fraction / 2)


@dataclass(frozen=True)
class RolloutConfig:
    envs_per_chip: int = 128
    ticks: int = 128
    workers: int = 16
    seed: int = 8100
    pool: str = 'classic6'
    deck: str = 'xbow'
    exclude7: bool | None = None
    exclude8: bool | None = None
    oracle_mode: int = 3
    evaluation: bool = False
    drop_rate: float = .05
    command_delay_ticks: int = 20
    reaction_delay_ticks: int = 0
    strict_human_obs: bool = False
    seq_len: int = 16
    value_micro: int = 0
    prepack: bool = False
    frozen_graph_rows: int = 0
    critic_ghost_horizon: int = 60
    self_play_frac: float = .5
    belief_label_clock: str = 'submit'
    short_reward: ShortReward = ShortReward()

    def __post_init__(self):
        Observation(self.command_delay_ticks, bool(self.oracle_mode), not self.strict_human_obs,
                    not self.strict_human_obs, self.reaction_delay_ticks, self.strict_human_obs)
        if type(self.critic_ghost_horizon) is not int or not 0 <= self.critic_ghost_horizon <= 120:
            raise ValueError('critic_ghost_horizon must be an integer in [0, 120]')
        if self.critic_ghost_horizon != 60 and not self.strict_human_obs:
            raise ValueError('Custom Critic Ghost requires a separate Strict Human-S0 Actor packet')
        if not 0 <= self.self_play_frac < 1 or self.self_play >= self.envs_per_chip:
            raise ValueError('Need a frozen pair in each shard')
        if self.belief_label_clock not in ('submit','obs','off'):
            raise ValueError('Invalid belief label clock')
        if self.value_micro < 0 or self.frozen_graph_rows < 0:
            raise ValueError('Expected nonnegative rollout batch sizes')
        if (self.prepack or self.frozen_graph_rows) and not self.strict_human_obs:
            raise ValueError('Prepacking and frozen graphs require Strict Human-S0')
        if self.seq_len < 1 or self.envs_per_chip <= 0 or self.envs_per_chip % 4 or self.ticks <= 0 or self.ticks % 2:
            raise ValueError('Paired play requires E%4=0 and an even T')
        if self.oracle_mode not in (0, 1, 3) or not 0 <= self.drop_rate <= 1 or self.workers < 1:
            raise ValueError('Invalid packing or worker settings')

    @property
    def self_play(self):
        return self_play_rows(self.envs_per_chip,self.self_play_frac)

    @property
    def learners(self):
        return self.envs_per_chip+self.self_play


@dataclass
class RolloutBatch:
    # Logical seat order = E first, S self-play second, E-S frozen second.
    packed: torch.Tensor          # [4,T,2E,3712] signed storage of U32 words
    critic_packed: torch.Tensor   # current privileged pair, aliases packed in legacy runs
    stale_rejected: torch.Tensor  # [4,T,E,2] logical seats, accepted remains native
    oracle: torch.Tensor          # [4,T,L,4,576,4] or [4,T,L,0]
    both_actions: torch.Tensor    # [4,T,2E,2]
    old_logp: torch.Tensor        # [4,T,L,2] slot and conditional cell
    accepted: torch.Tensor        # [4,T,E,2] logical order
    faults: torch.Tensor          # [4,T,E] native flags
    dones: torch.Tensor
    episode_id: torch.Tensor
    decision_index: torch.Tensor
    pair_id: torch.Tensor
    first_side: torch.Tensor
    opponent_slots: torch.Tensor  # [4,T,E], -1 self-play, else model ID
    rewards: torch.Tensor         # logical first seat, second has opposite sign
    short_rewards: torch.Tensor
    valid: torch.Tensor
    transition_mask: torch.Tensor
    free: torch.Tensor            # [4,T,L] valid and can do more than WAIT
    v: torch.Tensor
    vs: torch.Tensor
    tail_packed: torch.Tensor     # [4,2,2E,3712]
    tail_v: torch.Tensor          # [4,2,E]
    tail_vs: torch.Tensor
    sequences: SequenceRollout | None = None
    obs_belief: torch.Tensor | None = None  # CPU, [4,T,L,6] delayed labels only

    def __post_init__(self):
        # Legacy consumers iterate vars(batch) as a tensor-only payload. Use
        # the class default for absent metadata, retaining dataclasses.replace.
        if self.sequences is None:
            del self.sequences
        if self.obs_belief is None:
            del self.obs_belief

    @property
    def reset_before(self):
        return None if self.sequences is None else self.sequences.reset_before

    @property
    def think_loops(self):
        return getattr(self.sequences,'think_loops',None)

    @property
    def prev_actions(self):
        return None if self.sequences is None else self.sequences.prev_actions

    @property
    def actions(self):
        return self.both_actions[:, :, :self.oracle.size(2)]

    @property
    def masks(self):
        return self.packed[..., 104:177]

    @property
    def learner_valid(self):
        return torch.cat((self.valid, self.valid[..., :self.oracle.size(2)-self.valid.size(2)]), -1)

    @property
    def action_info(self):
        return self.packed[:, :, :self.oracle.size(2), 176:187:10]

    @property
    def hand_cost_u16(self):
        return (self.packed[:, :, :self.oracle.size(2), 416:544:32] & 65535).to(torch.uint16)

    def check_links(self):
        def broken(field, increment):
            return field[:, :-2]+increment != field[:, 2:]
        bad = broken(self.episode_id, 0) | broken(self.decision_index, 1) | broken(self.pair_id, 0)
        bad |= broken(self.opponent_slots, 0) | broken(self.first_side, 0)
        times = torch.cat((self.critic_packed[:, :, :self.valid.size(2), 177],
                           self.tail_packed[:, :, :self.valid.size(2), 177]), 1)
        errors = ((times[:, :-2]+5 != times[:, 2:]) & self.transition_mask).sum()
        errors += (bad & self.transition_mask[:, :-2]).sum()
        reset = self.dones[:, :-2] & self.valid[:, :-2]
        errors += (reset & (~broken(self.episode_id, 0) | (self.decision_index[:, 2:] != 0))).sum()
        if errors.item():
            raise RuntimeError('Rollout t -> t+2 discontinuity')


class RolloutBuffer:
    """Owns a single rollout. Only learner seats retain the expensive Oracle planes."""
    def __init__(self, cfg, device):
        e, l, t = cfg.envs_per_chip, cfg.learners, cfg.ticks
        self.sequences = None
        self.obs_belief = (torch.empty((4,t,l,6),dtype=torch.uint8,device='cpu')
                           if cfg.reaction_delay_ticks and cfg.belief_label_clock=='obs' else None)

        def alloc(*shape, dtype=torch.int32):
            return torch.empty((4, t, *shape), device=device, dtype=dtype)

        self.packed = alloc(2*e, 3712)
        self.critic_packed = (torch.empty_like(self.packed) if cfg.reaction_delay_ticks or cfg.strict_human_obs
                              else self.packed)
        self.oracle = alloc(l, 4, 576, 4) if cfg.oracle_mode else alloc(l, 0)
        self.both_actions = alloc(2*e, 2)
        self.old_logp = alloc(l, 2, dtype=torch.float32)
        self.v = alloc(e, dtype=torch.float32)
        self.vs = torch.empty_like(self.v)
        self.tail_packed = torch.empty((4, 2, 2*e, 3712), dtype=torch.int32, device=device)
        self.tail_v = torch.empty((4, 2, e), device=device)
        self.tail_vs = torch.empty_like(self.tail_v)
        self.meta = {name: torch.empty((4, t, e), dtype=dtype, pin_memory=True) for name, dtype in (
            ('episode_id', torch.int64), ('decision_index', torch.int32), ('pair_id', torch.int64),
            ('first_side', torch.bool), ('opponent_slots', torch.int64), ('dones', torch.bool),
            ('faults', torch.uint8), ('rewards', torch.float32), ('short_rewards', torch.float32))}
        self.meta['accepted'] = torch.empty((4, t, e, 2), dtype=torch.bool, pin_memory=True)
        self.meta['stale_rejected'] = torch.zeros_like(self.meta['accepted'])
        self.host = {key: val.numpy() for key, val in self.meta.items()}

    def finish(self):
        fields = {k: v.to(self.packed.device, non_blocking=True) for k, v in self.meta.items()}
        valid = (fields['accepted'] | fields['stale_rejected']).all(-1) & (fields['faults'] == 0)
        fields['rewards'].masked_fill_(~valid, 0)
        can_act = (self.packed[:, :, :self.oracle.size(2), 176] & 63) != 0
        free = can_act & torch.cat((valid, valid[..., :self.oracle.size(2)-valid.size(2)]), -1)
        return RolloutBatch(packed=self.packed, critic_packed=self.critic_packed, oracle=self.oracle,
                            both_actions=self.both_actions, old_logp=self.old_logp, **fields,
                            valid=valid, transition_mask=valid & ~fields['dones'], free=free,
                            v=self.v, vs=self.vs, tail_packed=self.tail_packed,
                            tail_v=self.tail_v, tail_vs=self.tail_vs, sequences=self.sequences,
                            obs_belief=self.obs_belief)
