"""Four logical shards. Time t belongs to bank t%2, successor t+2."""
from dataclasses import dataclass
from .sequences import SequenceRollout
from .auxiliary import AUX_TASKS, BELIEFS, BeliefDelay

import torch

from ..env.schema import Observation
from ..policy import clicked_hand, decision_flags


def self_play_rows(envs, fraction):
    """Nearest even row count. Each local pair always has one ownership mode."""
    return 2 * round(envs * fraction / 2)


@dataclass(frozen=True)
class RolloutConfig:
    envs_per_chip: int = 128
    ticks: int = 128  # Interleaved decision rows, twice rollout_steps_per_env.
    workers: int = 16
    seed: int = 8100
    pool: str = 'classic6'
    deck: str = 'xbow'
    exclude7: bool | None = None
    exclude8: bool | None = None
    command_delay_ticks: int = 20
    reaction_delay_ticks: int = 5
    strict_human_obs: bool = True
    bptt_steps: int = 16
    value_micro: int = 0
    prepack: bool = False
    frozen_graph_rows: int = 0
    frozen_graph_budget_rows: int = 0
    self_play_frac: float = .5
    pfsp_adaptive: bool = False
    enabled_aux: frozenset[str] = AUX_TASKS
    cuda_graphs: bool = False

    def __post_init__(self):
        Observation(command_delay_ticks=self.command_delay_ticks, reaction_delay_ticks=self.reaction_delay_ticks,
                    strict_human_obs=self.strict_human_obs)
        if not AUX_TASKS.issuperset(self.enabled_aux):
            raise ValueError("Unknown supervision task")
        object.__setattr__(self, "enabled_aux", frozenset(self.enabled_aux))
        if not 0 <= self.self_play_frac < 1 or self.self_play >= self.envs_per_chip:
            raise ValueError('Need a frozen pair in each shard')
        if type(self.frozen_graph_budget_rows) is not int or not 0 <= self.frozen_graph_budget_rows <= 1024:
            raise ValueError('Expected a frozen graph cache budget of 0..1024 rows')
        if self.value_micro < 0 or self.frozen_graph_rows < 0:
            raise ValueError('Expected nonnegative rollout batch sizes')
        if self.bptt_steps < 1 or self.envs_per_chip <= 0 or self.envs_per_chip % 4 or self.ticks <= 0 or self.ticks % 2:
            raise ValueError('Paired play requires E%4=0 and an even T')
        if self.workers < 1:
            raise ValueError('Expected at least one worker')

    @property
    def self_play(self):
        return self_play_rows(self.envs_per_chip,self.self_play_frac)

    @property
    def learners(self):
        return 2*self.envs_per_chip if self.pfsp_adaptive else self.envs_per_chip+self.self_play


def _learner_mask(valid, opponents, rows):
    second = slice(None, rows - valid.size(2))
    return torch.cat((valid, valid[..., second] & (opponents[..., second] == -1)), -1)


@dataclass
class RolloutBatch:
    # Adaptive runs reserve both seats. The live opponent ID determines second-seat ownership.
    packed: torch.Tensor          # [4,T,2E,3712] signed storage of U32 words
    critic_packed: torch.Tensor   # current privileged pair, distinct from delayed public data
    stale_rejected: torch.Tensor  # [4,T,E,2] logical seats, accepted remains native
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
    valid: torch.Tensor
    transition_mask: torch.Tensor
    free: torch.Tensor            # [4,T,L] valid and can do more than WAIT
    v: torch.Tensor
    tail_packed: torch.Tensor     # [4,2,2E,3712]
    tail_v: torch.Tensor          # [4,2,E]
    sequences: SequenceRollout
    enabled_aux: frozenset[str]
    action_flags: torch.Tensor  # learner choices after local click feedback, raw packets stay intact
    obs_belief: torch.Tensor | None = None  # CPU [4,T,L,BeliefDelay.WIDTH]

    @property
    def reset_before(self):
        return self.sequences.reset_before

    @property
    def prev_actions(self):
        return self.sequences.prev_actions

    @property
    def actions(self):
        return self.both_actions[:, :, :self.old_logp.size(2)]

    @property
    def masks(self):
        return self.packed[..., 104:177]

    @property
    def learner_valid(self):
        return _learner_mask(self.valid, self.opponent_slots, self.old_logp.size(2))

    @property
    def action_info(self):
        return torch.stack((self.action_flags, self.packed[:, :, :self.old_logp.size(2), 186]), -1)

    @property
    def hand_cost_u16(self):
        return (self.packed[:, :, :self.old_logp.size(2), 416:544:32] & 65535).to(torch.uint16)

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
    """Preallocate one rollout, retaining labels only when needed."""
    def __init__(self, cfg, device):
        e, l, t = cfg.envs_per_chip, cfg.learners, cfg.ticks
        self.sequences = SequenceRollout(cfg, device)
        self.enabled_aux = cfg.enabled_aux
        self.obs_belief = (torch.empty((4, t, l, BeliefDelay.WIDTH), dtype=torch.float32, pin_memory=True)
                           if cfg.enabled_aux & BELIEFS else None)

        def alloc(*shape, dtype=torch.int32):
            return torch.empty((4, t, *shape), device=device, dtype=dtype)

        self.packed = alloc(2*e, 3712)
        self.critic_packed = torch.empty_like(self.packed)
        self.both_actions = alloc(2*e, 2)
        self.old_logp = alloc(l, 2, dtype=torch.float32)
        self.v = alloc(e, dtype=torch.float32)
        self.tail_packed = torch.empty((4, 2, 2*e, 3712), dtype=torch.int32, device=device)
        self.tail_v = torch.empty((4, 2, e), device=device)
        self.meta = {name: torch.empty((4, t, e), dtype=dtype, pin_memory=True) for name, dtype in (
            ('episode_id', torch.int64), ('decision_index', torch.int32), ('pair_id', torch.int64),
            ('first_side', torch.bool), ('opponent_slots', torch.int64), ('dones', torch.bool),
            ('faults', torch.uint8), ('rewards', torch.float32))}
        self.meta['accepted'] = torch.empty((4, t, e, 2), dtype=torch.bool, pin_memory=True)
        self.meta['stale_rejected'] = torch.zeros_like(self.meta['accepted'])
        self.host = {key: val.numpy() for key, val in self.meta.items()}

    def finish(self, *, click_feedback=False):
        fields = {k: v.to(self.packed.device, non_blocking=True) for k, v in self.meta.items()}
        valid = (fields['accepted'] | fields['stale_rejected']).all(-1) & (fields['faults'] == 0)
        fields['rewards'].masked_fill_(~valid, 0)
        public = self.packed[:, :, :self.old_logp.size(2)]
        flags = public[..., 176]
        if click_feedback:
            clicked = clicked_hand(public, self.sequences.prev_actions)
            flags = decision_flags(public, clicked & ~self.sequences.reset_before[..., None])
        can_act = (flags & 63) != 0
        free = can_act & _learner_mask(valid, fields['opponent_slots'], self.old_logp.size(2))
        return RolloutBatch(packed=self.packed, critic_packed=self.critic_packed,
                            both_actions=self.both_actions, old_logp=self.old_logp, **fields,
                            valid=valid, transition_mask=valid & ~fields['dones'], free=free,
                            v=self.v, tail_packed=self.tail_packed,
                            tail_v=self.tail_v, enabled_aux=self.enabled_aux, sequences=self.sequences,
                            obs_belief=self.obs_belief, action_flags=flags)
