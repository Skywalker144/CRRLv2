"""Pure zero-sum GAE, Critic-only terminal replay and PPG auxiliary targets."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import torch

from .replay import GAMMA, TerminalReplay, mix_replay

DECISION_TICKS, STRIDE_U32 = 5, 3712

SHORT_GAMMA = 0.985
LAMBDA_POLICY = 0.99
LAMBDA_VALUE = 0.99


@dataclass(frozen=True)
class ShortReward:
    hp_weight: float = .65
    crown_weight: float = .25
    leak_weight: float = .008
    hp_scale: float = 1500.

    def __call__(self, hp, crowns, wasted):
        return (self.hp_weight * np.clip(hp / self.hp_scale, -1., 1.)
                + self.crown_weight * crowns + self.leak_weight * wasted)


def short_reward(prev_hp, curr_hp, prev_crowns, curr_crowns, wasted, sign, *, weights=ShortReward()):
    hp = np.asarray(curr_hp, np.float64) - np.asarray(prev_hp, np.float64)
    crowns = np.asarray(curr_crowns, np.float64) - np.asarray(prev_crowns, np.float64)
    wasted = np.asarray(wasted, np.float64)
    delta = hp[..., :3].sum(-1) - hp[..., 3:].sum(-1)
    return sign * weights(delta, crowns[..., 0] - crowns[..., 1], wasted[..., 1] - wasted[..., 0])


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
    gs: np.ndarray


def compute_returns(rollout, *, lam_policy=LAMBDA_POLICY, lam_value=LAMBDA_VALUE,
                    gamma=GAMMA, short_gamma=SHORT_GAMMA, short_weights=ShortReward()) -> Returns:
    """100% pure zero-sum terminal +-1 returns (no tower-HP PBRS bias)."""
    if not (0 <= lam_policy <= 1 and 0 <= lam_value <= 1):
        raise ValueError('GAE lambdas must be in [0, 1]')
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
    rs = r["short_rewards"] if "short_rewards" in r else short_reward(r["prev_hp"], r["curr_hp"], r["prev_crowns"],
                      r["curr_crowns"], r["wasted"], sign, weights=short_weights)
    v, vs = np.asarray(r["v"], np.float64), np.asarray(r["vs"], np.float64)
    adv = gae(winner, v, r["tail_v"], done, valid, gamma=gamma, lam=lam_policy)
    av = gae(winner, v, r["tail_v"], done, valid, gamma=gamma, lam=lam_value)
    avs = gae(rs, vs, r["tail_vs"], done, valid, gamma=short_gamma, lam=lam_value)
    g = np.where(valid, np.clip(v + av, -1.0, 1.0), 0.0)
    gs = np.where(valid, np.clip(vs + avs, -1.5, 1.5), 0.0)
    return Returns(valid, winner, adv, g, gs)


def _learners(array, signed=False, rows=None):
    e = array.shape[2]
    second = array[:, :, :(e//2 if rows is None else rows-e)]
    return np.concatenate((array, -second if signed else second), axis=2)


# Prefix contains token headers, tick, HP and positions. The remaining
# words supply only private belief and occupied-cell labels.
_LABEL_WORDS = (*range(240), 384+32*100+15,
                *(384+32*i+11 for i in range(88,92)),
                *(384+32*i+j for i in range(46,88) for j in range(8)))


def _feature(packed, start, end, column):
    off = 384 + column // 2
    if packed.shape[-1] == len(_LABEL_WORDS):
        first = _LABEL_WORDS.index(off + 32 * start)
        w = packed[..., first:first+end-start]
    else:
        w = packed[..., off + 32 * start:off + 32 * end:32]
    bits = w & np.uint32(0xffff0000) if column & 1 else w << np.uint32(16)
    return bits.view(np.float32)


def _hand_target(base):
    hand = np.zeros((*base.shape[:-1], 256), np.uint8)
    np.put_along_axis(hand, base.astype(np.int32), 1, axis=-1)
    hand[..., 0] = 0
    return hand


def belief_labels(packed, valid):
    enabled = ((packed[..., 100] >> 16) & 1).astype(bool)
    if np.any(valid & ~enabled):
        raise ValueError("private supervision is absent from a training seat")
    elx = np.where(valid, _feature(packed, 100, 101, 30)[..., 0], 0)
    hand_ok = valid[..., None] & (((packed[..., 88:92] >> 16) & 1) != 0)
    base = np.where(hand_ok, _feature(packed, 88, 92, 22) * 256, 0)
    return _hand_target(base), elx.astype(np.int32)


class BeliefDelay:
    """Private label clock parallel to Reaction. One six-byte record per learner."""
    def __init__(self, rows):
        self.previous = np.zeros((4,rows,6),np.uint8)

    def push(self, packed, dst):
        dst[...] = self.previous
        u = packed.reshape(4,-1,STRIDE_U32)[:,:self.previous.shape[1]]
        present = (u[...,88:92] & 65536) != 0
        self.previous[...,:4] = np.where(present,_feature(u,88,92,22)*256,0)
        self.previous[...,4] = _feature(u,100,101,30)[...,0]
        self.previous[...,5] = (u[...,100] & 65536) != 0

    def reset(self, mask):
        # The first E logical seats and the S self-play second seats.
        if mask.any():
            e = mask.shape[1]
            self.previous[:,:e][mask] = 0
            self.previous[:,e:][mask[:,:self.previous.shape[1]-e]] = 0


def _occupied_cells(packed):
    heads = packed[..., 46:88]
    if packed.shape[-1] == len(_LABEL_WORDS):
        dynamic = packed[..., -42*8:].reshape(*heads.shape,8)
    else:
        dynamic = packed[..., 384 + 46 * 32:384 + 88 * 32].reshape(*heads.shape, 32)
    hits = np.nonzero(heads & 65536)
    coord = packed[..., 198:240][hits]
    x, y = (coord & 65535).astype(np.int32), (coord >> 16).astype(np.int32)
    attrs = dynamic[(*hits, slice(0, 8))]
    hp = (attrs[:, 2] & np.uint32(0xffff0000)).view(np.float32)
    ok = ((x <= 18000) & (y <= 32000) & (hp > 0) & ((attrs[:, 6] & 0x7fff) == 0)
          & ((attrs[:, 4] >> 16) == 0x3f80))
    own = (attrs[:, 0] & 0xffff) == 0x3f80
    air = (attrs[:, 7] & 0xffff) == 0x3f80
    hits = hits[:-1]
    if not ok.all():
        hits = tuple(a[ok] for a in hits)
        x, y, own, air = x[ok], y[ok], own[ok], air[ok]
    col = (x - (x > 9000)) // 2000
    cell = 9 * np.minimum(y // 2000, 15) + col
    channel = 2 * (~own).astype(np.int32) + air
    return hits, cell, channel


def _future_valid(r, valid, steps):
    t = valid.shape[1]
    gap = steps * 2
    mask = np.zeros_like(valid)
    if t <= gap:
        return mask
    ok = valid[:, gap:].copy()
    done = np.asarray(r["done"], bool)
    for k in range(0, gap, 2):
        sl = slice(k, k + t - gap)
        ok &= valid[:, sl] & ~done[:, sl]
    eid, idx = np.asarray(r["episode_id"]), np.asarray(r["decision_index"], np.int64)
    tick = np.asarray(r["packed"][:, :, :valid.shape[2], 177], np.int64)
    ok &= (eid[:, gap:] == eid[:, :-gap]) & (idx[:, gap:] - idx[:, :-gap] == steps)
    ok &= tick[:, gap:] - tick[:, :-gap] == DECISION_TICKS * steps
    mask[:, :-gap] = ok
    return mask


def auxiliary_labels(rollout, valid, *, legacy=True, rows=None, delta_hp_steps=20,
                     delta_hp_scale=1500, spatial_near_steps=4, spatial_far_steps=8):
    c, t, e = valid.shape
    rows = e + e // 2 if rows is None else rows
    u = rollout["packed"][:, :, :rows]
    if legacy:
        hand, elx = belief_labels(u, _learners(valid,rows=rows))
    delta_valid = _learners(_future_valid(rollout, valid, delta_hp_steps),rows=rows)
    gap = 2 * delta_hp_steps  # Interleaved banks.
    delta = np.zeros_like(delta_valid, dtype=np.int32)
    if t > gap:
        hp = u[..., 179:185].astype(np.int32)
        net = hp[..., :3].sum(-1) - hp[..., 3:].sum(-1)
        gain = np.clip(net[:, gap:] - net[:, :-gap], -delta_hp_scale, delta_hp_scale)
        bucket = np.minimum(15, (8 * (gain + delta_hp_scale)) // delta_hp_scale)
        delta[:, :-gap] = np.where(delta_valid[:, :-gap], bucket, 0)
    spatial = np.zeros((c, t, rows, 144, 8), np.uint8)
    spatial_valid = np.zeros((c, t, rows, 2), bool)
    horizons = (spatial_near_steps, spatial_far_steps)
    for h, steps in enumerate(horizons):
        spatial_valid[..., h] = _learners(_future_valid(rollout, valid, steps),rows=rows)
    for chip in np.flatnonzero(spatial_valid.any(axis=(1, 2, 3))):
        for start in range(2 * spatial_near_steps, t, 16):
            (time_i, row), cell, channel = _occupied_cells(u[chip, start:start + 16])
            for h, steps in enumerate(horizons):
                if 2 * steps >= t:
                    continue
                pos = time_i + start - 2 * steps
                ok = (pos >= 0) & spatial_valid[chip, pos, row, h]
                if ok.all():
                    spatial[chip, pos, row, cell, 4 * h + channel] = 1
                else:
                    spatial[chip, pos[ok], row[ok], cell[ok], 4 * h + channel[ok]] = 1
    result = dict(delta_hp=delta, delta_valid=delta_valid, spatial=spatial, spatial_valid=spatial_valid)
    return dict(opp_hand=hand,opp_elx=elx,**result) if legacy else result


def host_rollout(batch, *, compact=False, need_aux=True):
    """One host copy of packets for labels and reservoir sampling. Actor stays on device."""
    def host(x):
        return x.detach().cpu().numpy()
    side = host(batch.first_side)
    outcome = host(batch.rewards).astype(np.int32)*(1-2*side.astype(np.int32))
    # Labels, reservoir and both value targets follow the current state.
    words = batch.critic_packed
    if compact and need_aux:
        index = torch.tensor(_LABEL_WORDS,device=words.device)
        words = words[:,:,:batch.oracle.size(2)].index_select(-1,index)
    u = host(words).view(np.uint32) if not compact or need_aux else None
    return dict(packed=u, first_side=side, winner=outcome,
                stale_rejected=host(batch.stale_rejected),
                done=host(batch.dones), fault=host(batch.faults), accepted=host(batch.accepted),
                short_rewards=host(batch.short_rewards), episode_id=host(batch.episode_id),
                decision_index=host(batch.decision_index), v=host(batch.v), vs=host(batch.vs),
                tail_v=host(batch.tail_v), tail_vs=host(batch.tail_vs))


def prepare_targets(batch, replay: TerminalReplay, *, seed, critic_k=8, need_aux=True, fast_data=False,
                    aux_mode='legacy', aux_phase='ppg', spr_ema=None, replay_mix_frac=.05,
                    gae_lambda_policy=LAMBDA_POLICY, gae_lambda_value=LAMBDA_VALUE,
                    gamma=GAMMA, short_gamma=SHORT_GAMMA, belief_targets=('opp_hand', 'opp_elx'),
                    delta_hp_steps=20, delta_hp_scale=1500, spatial_near_steps=4, spatial_far_steps=8):
    private = need_aux and aux_mode not in ('spr_self','spr_both')
    r = host_rollout(batch,compact=fast_data,need_aux=private)
    u = r["packed"]
    c, t, e = r["done"].shape
    rows = batch.actions.size(2)
    returns = compute_returns(r, lam_policy=gae_lambda_policy, lam_value=gae_lambda_value,
                              gamma=gamma, short_gamma=short_gamma)
    valid = returns.valid
    wdl_valid = valid & r["done"]
    actor = dict(packed=batch.packed[:, :, :rows], oracle=batch.oracle, actions=batch.actions,
                 old_logp=batch.old_logp, valid=batch.learner_valid,
                 adv=_learners(returns.adv, True, rows).astype(np.float32),
                 g=_learners(returns.g, True, rows).astype(np.float32))
    if private:
        belief = aux_mode == 'legacy' and bool(belief_targets)
        delayed = getattr(batch, 'obs_belief', None) if belief else None
        labels = auxiliary_labels(r, valid, rows=rows, legacy=belief and delayed is None,
                                  delta_hp_steps=delta_hp_steps, delta_hp_scale=delta_hp_scale,
                                  spatial_near_steps=spatial_near_steps, spatial_far_steps=spatial_far_steps)
        if delayed is not None:
            obs = delayed.numpy()
            labels['belief_valid'] = _learners(valid, rows=rows) & obs[..., 5].astype(bool)
            if 'opp_hand' in belief_targets:
                labels['opp_hand'] = _hand_target(obs[..., :4])
            if 'opp_elx' in belief_targets:
                labels['opp_elx'] = obs[..., 4].astype(np.int32)
        for key in ('opp_hand', 'opp_elx'):
            if key not in belief_targets:
                labels.pop(key, None)
        actor.update(wdl=1 + _learners(returns.winner, True, rows),
                     wdl_valid=_learners(wdl_valid,rows=rows), **labels)
    if aux_mode != 'legacy' and (need_aux or aux_phase=='ppo'):
        from . import auxiliary
        actor.update(auxiliary.labels(batch,aux_mode))
        if 'wm_valid' in actor and spr_ema is not None:
            auxiliary.teacher_targets(spr_ema,actor)
    # Keep replay patches entirely separate from the GPU actor ring.
    if fast_data:
        pair = batch.critic_packed.view(c,t,2,e,STRIDE_U32).transpose(2,3)
        def fetch(index):
            idx = tuple(torch.as_tensor(a, device=pair.device) for a in index)
            return pair[idx].cpu().numpy().view(np.uint32)
    else:
        pair = u.reshape(c, t, 2, e, STRIDE_U32).swapaxes(2, 3)
    critic = dict(u=pair, y=returns.g.astype(np.float32), gs=returns.gs.astype(np.float32),
                  wdl=1+returns.winner, valid=valid, short_valid=valid.copy(),
                  wdl_valid=wdl_valid.copy(), is_replay=np.zeros_like(valid))
    inserted = replay.observe(r, returns, fetch if fast_data else pair)
    patch = mix_replay(critic, replay, seed, critic_k, write_u=not fast_data, max_frac=replay_mix_frac, gamma=gamma)
    if fast_data and patch is not None:
        # On-policy data may alias the Actor ring. Never let replay mutate it.
        slots, draws, packets = patch
        idx = tuple(torch.as_tensor(a,device=pair.device) for a in slots)
        critic["u"] = pair.clone(memory_format=torch.contiguous_format)
        critic["u"][idx] = torch.from_numpy(packets[draws].view(np.int32)).to(pair.device)
    device = batch.packed.device
    for group in (actor, critic):
        for k, v in group.items():
            if isinstance(v, np.ndarray):
                if v.dtype == np.uint32:
                    v = v.view(np.int32)
                group[k] = torch.from_numpy(v).to(device, non_blocking=True)
    if batch.sequences is not None:
        actor['sequences'] = batch.sequences
    candidates = int(_learners(valid,rows=rows).sum())
    metrics = dict(
        valid_seats=candidates, valid_transitions=int(valid.sum()),
        terminal_transitions=int(wdl_valid.sum()), engine_steps=int(valid.size),
        engine_faults=int(np.count_nonzero(~valid)), need_aux=bool(need_aux),
        faults=int(np.count_nonzero(r["fault"])),
        rejected_seats=int(np.count_nonzero(~r["accepted"].astype(bool) & ~r["stale_rejected"])),
        stale_rejected=int(r["stale_rejected"].sum()),
        replay_inserted=inserted, replay_size=len(replay),
        replay_samples=int(critic["is_replay"].sum()),
    )
    if aux_mode != 'legacy':
        metrics.update(aux_mode=aux_mode,PrivStateAux=aux_mode in ('belief_v2','hybrid'),
                       OppActionCond=aux_mode=='spr_both')
    return actor, critic, metrics
