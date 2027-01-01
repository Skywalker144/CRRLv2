"""Pure zero-sum GAE, Critic-only terminal replay and observation-aligned supervision."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..env.schema import STRIDE_U32
from .auxiliary import BELIEFS, belief_labels
from .replay import GAMMA, TerminalReplay, mix_replay

LAMBDA_POLICY = 0.99
LAMBDA_VALUE = 1.0


def gae(reward, value, tail_value, done, valid, *, gamma, lam):
    """Interleaved two-bank GAE for arrays [chips, time, envs] and [chips, 2, envs]."""
    value = np.asarray(value, np.float64)
    reward = np.asarray(reward, np.float64)
    tail_value = np.asarray(tail_value, np.float64)
    done, valid = np.asarray(done, bool), np.asarray(valid, bool)
    c, t, e = value.shape
    if not t or t % 2 or tail_value.shape != (c, 2, e):
        raise ValueError("each bank requires its own tail and equal time axis")
    if not all(np.isfinite(x).all() for x in (reward[valid], value, tail_value)):
        raise FloatingPointError("nonfinite reward or frozen value")
    next_v = np.concatenate((value[:, 2:], tail_value), axis=1)
    delta = np.where(valid, reward + gamma * np.where(done, 0.0, next_v) - value, 0.0)
    link = valid & ~done
    advantage = delta.copy()
    for i in range(t - 3, -1, -1):
        advantage[:, i] += (gamma * lam) * link[:, i] * advantage[:, i + 2]
    return advantage


@dataclass(frozen=True)
class Returns:
    valid: np.ndarray
    winner: np.ndarray
    adv: np.ndarray
    g: np.ndarray


def compute_returns(rollout, *, lam_policy=LAMBDA_POLICY, lam_value=LAMBDA_VALUE,
                    gamma=GAMMA) -> Returns:
    """Only the terminal winner contributes a non-zero reward."""
    if not (0 <= gamma <= 1 and 0 <= lam_policy <= 1 and 0 <= lam_value <= 1):
        raise ValueError('Gamma and GAE lambdas must be in [0, 1]')
    r = rollout
    p = np.asarray(r["first_side"], np.int32)
    sign = 1 - 2 * p
    done = np.asarray(r["done"], bool)
    fault = np.asarray(r["fault"]) != 0
    accepted = np.asarray(r["accepted"], bool)
    valid = ~fault & (accepted | rollout.get("stale_rejected", False)).all(-1)
    outcome = np.asarray(r["winner"], np.int32)
    if not np.isin(outcome[valid & done], [-1, 0, 1]).all():
        raise ValueError("invalid terminal winner")
    winner = np.where(done & valid, outcome * sign, 0)
    for key, offset in (("episode_id", 0), ("decision_index", 1), ("first_side", 0)):
        x = np.asarray(r[key], np.int64)
        if np.any((x[:, :-2] + offset != x[:, 2:]) & valid[:, :-2] & ~done[:, :-2]):
            raise ValueError(f"nonterminal transition discontinuity in {key}")
    v = np.asarray(r['v'], np.float64)
    adv = gae(winner, v, r["tail_v"], done, valid, gamma=gamma, lam=lam_policy)
    av = gae(winner, v, r["tail_v"], done, valid, gamma=gamma, lam=lam_value)
    g = np.where(valid, np.clip(v + av, -1.0, 1.0), 0.0)
    return Returns(valid, winner, adv, g)


def _learners(array, rows, *, signed=False):
    e = array.shape[2]
    second = array[:, :, :rows-e]
    return np.concatenate((array, -second if signed else second), axis=2)


def host_rollout(batch, *, compact=True):
    """Only the reference path copies the complete privileged state to host."""
    def host(x):
        return x.detach().cpu().numpy()

    side = host(batch.first_side)
    outcome = host(batch.rewards).astype(np.int32)*(1-2*side.astype(np.int32))
    u = None if compact else host(batch.critic_packed).view(np.uint32)
    return dict(packed=u, first_side=side, winner=outcome, stale_rejected=host(batch.stale_rejected),
                done=host(batch.dones), fault=host(batch.faults), accepted=host(batch.accepted),
                episode_id=host(batch.episode_id), decision_index=host(batch.decision_index),
                is_self_play=host(batch.opponent_slots) == -1,
                v=host(batch.v), tail_v=host(batch.tail_v))


def prepare_targets(batch, replay: TerminalReplay, *, seed, fast_data=True,
                    replay_mix_frac=.05, replay_ramp_samples=4096, critic_win_loss_self_play_only=True,
                    profile=None, enabled_aux=None, idm_weight=0., dynamics_weight=0., ppg_dynamics_weight=0.,
                    gae_lambda_policy=LAMBDA_POLICY, gae_lambda_value=LAMBDA_VALUE, gamma=GAMMA):
    """Actor value targets follow decisions. Only belief labels follow the delayed picture."""
    if enabled_aux is None:
        enabled_aux = batch.enabled_aux
    r = host_rollout(batch, compact=fast_data)
    c, t, e = r["done"].shape
    rows = batch.actions.size(2)
    returns = compute_returns(r, lam_policy=gae_lambda_policy, lam_value=gae_lambda_value, gamma=gamma)
    valid = returns.valid
    terminal = valid & r["done"]
    actor = dict(packed=batch.packed[:, :, :rows], actions=batch.actions, action_flags=batch.action_flags,
                 old_logp=batch.old_logp, valid=batch.learner_valid,
                 adv=_learners(returns.adv, rows, signed=True).astype(np.float32),
                 g=_learners(returns.g, rows, signed=True).astype(np.float32))
    if idm_weight:
        from .idm import horizons
        actor['idm_horizon'] = horizons(batch, seed)
    if dynamics_weight or ppg_dynamics_weight:
        from .dynamics import ACTION_FORECAST, horizons
        actor['dynamics_horizon'] = horizons(batch, seed, conditioned=profile in ACTION_FORECAST)
    if BELIEFS.intersection(enabled_aux):
        if batch.obs_belief is None or not BELIEFS.intersection(enabled_aux) <= batch.enabled_aux:
            raise ValueError("Requested delayed supervision missing from rollout")
        actor.update(belief_labels(batch.obs_belief, actor["valid"], enabled_aux))

    # Never replace the Actor's on-policy values or delayed frame with a replay sample.
    if fast_data:
        pair = batch.critic_packed.view(c, t, 2, e, STRIDE_U32).transpose(2, 3)

        def fetch(index):
            idx = tuple(torch.as_tensor(a, device=pair.device) for a in index)
            return pair[idx].cpu().numpy().view(np.uint32)
    else:
        pair = r["packed"].reshape(c, t, 2, e, STRIDE_U32).swapaxes(2, 3)
    # Online terminals still drive GAE and the main value target. They have
    # the same chance to reach the outcome head as any other replay position.
    critic = dict(u=pair, y=returns.g.astype(np.float32), valid=valid,
                  win_loss=np.zeros(valid.shape, np.float32),
                  win_loss_valid=np.zeros_like(valid), is_replay=np.zeros_like(valid))
    inserted = 0
    if replay_mix_frac:
        inserted = replay.observe(r, returns, fetch if fast_data else pair)
        patch = mix_replay(critic, replay, seed, write_u=not fast_data, max_frac=replay_mix_frac,
                           gamma=gamma, ramp_samples=replay_ramp_samples,
                           self_play_only=critic_win_loss_self_play_only)
        if fast_data and patch is not None:
            slots, draws, packets = patch
            idx = tuple(torch.as_tensor(a, device=pair.device) for a in slots)
            critic["u"] = pair.clone(memory_format=torch.contiguous_format)
            critic["u"][idx] = torch.from_numpy(packets[draws].view(np.int32)).to(pair.device)
    device = batch.packed.device
    for group in (actor, critic):
        for k, v in group.items():
            if isinstance(v, np.ndarray):
                if v.dtype == np.uint32:
                    v = v.view(np.int32)
                group[k] = torch.from_numpy(v).to(device, non_blocking=True)
    actor["sequences"] = batch.sequences
    metrics = dict(
        valid_seats=int(valid.sum() + (valid & r['is_self_play']).sum()), valid_transitions=int(valid.sum()),
        terminal_transitions=int(terminal.sum()), engine_steps=int(valid.size),
        engine_faults=int(np.count_nonzero(~valid)), need_aux=bool(enabled_aux),
        faults=int(np.count_nonzero(r["fault"])),
        rejected_seats=int(np.count_nonzero(~r["accepted"].astype(bool) & ~r["stale_rejected"])),
        stale_rejected=int(r["stale_rejected"].sum()),
        replay_inserted=inserted, replay_size=len(replay) if replay_mix_frac else 0,
        replay_samples=int(critic["is_replay"].sum()),
    )
    return actor, critic, metrics
