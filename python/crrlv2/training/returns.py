"""Pure zero-sum GAE (lambda=0.99, zero PBRS), light 5% TerminalReplay and PPG aux targets."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import torch

from .replay import TerminalReplay, mix_replay

DECISION_TICKS, STRIDE_U32 = 5, 3712

GAMMA = 0.9998
SHORT_GAMMA = 0.985
LAMBDA_POLICY = 0.99
LAMBDA_VALUE = 0.99


def short_reward(prev_hp, curr_hp, prev_crowns, curr_crowns, wasted, sign):
    hp = np.asarray(curr_hp, np.float64) - np.asarray(prev_hp, np.float64)
    crowns = np.asarray(curr_crowns, np.float64) - np.asarray(prev_crowns, np.float64)
    wasted = np.asarray(wasted, np.float64)
    delta = hp[..., :3].sum(-1) - hp[..., 3:].sum(-1)
    return sign * (0.65 * np.clip(delta / 1500.0, -1.0, 1.0)
                   + 0.25 * (crowns[..., 0] - crowns[..., 1])
                   + 0.008 * (wasted[..., 1] - wasted[..., 0]))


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


def compute_returns(rollout) -> Returns:
    """100% pure zero-sum terminal +-1 returns (no tower-HP PBRS bias)."""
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
                      r["curr_crowns"], r["wasted"], sign)
    v, vs = np.asarray(r["v"], np.float64), np.asarray(r["vs"], np.float64)
    adv = gae(winner, v, r["tail_v"], done, valid, gamma=GAMMA, lam=LAMBDA_POLICY)
    av = gae(winner, v, r["tail_v"], done, valid, gamma=GAMMA, lam=LAMBDA_VALUE)
    avs = gae(rs, vs, r["tail_vs"], done, valid, gamma=SHORT_GAMMA, lam=LAMBDA_VALUE)
    g = np.where(valid, np.clip(v + av, -1.0, 1.0), 0.0)
    gs = np.where(valid, np.clip(vs + avs, -1.5, 1.5), 0.0)
    return Returns(valid, winner, adv, g, gs)


def _learners(array, signed=False):
    second = array[:, :, :array.shape[2] // 2]
    return np.concatenate((array, -second if signed else second), axis=2)


def _feature(packed, start, end, column):
    off = 384 + column // 2
    w = packed[..., off + 32 * start:off + 32 * end:32]
    bits = w & np.uint32(0xffff0000) if column & 1 else w << np.uint32(16)
    return bits.view(np.float32)


def belief_labels(packed, valid):
    enabled = ((packed[..., 100] >> 16) & 1).astype(bool)
    if np.any(valid & ~enabled):
        raise ValueError("private supervision is absent from a training seat")
    elx = np.where(valid, _feature(packed, 100, 101, 30)[..., 0], 0)
    hand_ok = valid[..., None] & (((packed[..., 88:92] >> 16) & 1) != 0)
    base = np.where(hand_ok, _feature(packed, 88, 92, 22) * 256, 0)
    hand = np.zeros((*valid.shape, 256), np.uint8)
    np.put_along_axis(hand, base.astype(np.int32), 1, axis=-1)
    hand[..., 0] = 0
    return hand, elx.astype(np.int32)


def _occupied_cells(packed):
    heads = packed[..., 46:88]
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


def auxiliary_labels(rollout, valid):
    c, t, e = valid.shape
    rows = e + e // 2
    u = rollout["packed"][:, :, :rows]
    hand, elx = belief_labels(u, _learners(valid))
    delta_valid = _learners(_future_valid(rollout, valid, 20))
    delta = np.zeros_like(delta_valid, dtype=np.int32)
    if t > 40:
        hp = u[..., 179:185].astype(np.int32)
        net = hp[..., :3].sum(-1) - hp[..., 3:].sum(-1)
        gain = np.clip(net[:, 40:] - net[:, :-40], -1500, 1500)
        bucket = np.minimum(15, (8 * (gain + 1500)) // 1500)
        delta[:, :-40] = np.where(delta_valid[:, :-40], bucket, 0)
    spatial = np.zeros((c, t, rows, 144, 8), np.uint8)
    spatial_valid = np.zeros((c, t, rows, 2), bool)
    for h, steps in enumerate((4, 8)):
        spatial_valid[..., h] = _learners(_future_valid(rollout, valid, steps))
    for chip in np.flatnonzero(spatial_valid.any(axis=(1, 2, 3))):
        for start in range(8, t, 16):
            (time_i, row), cell, channel = _occupied_cells(u[chip, start:start + 16])
            for h, gap in enumerate((8, 16)):
                pos = time_i + start - gap
                ok = (pos >= 0) & spatial_valid[chip, pos, row, h]
                if ok.all():
                    spatial[chip, pos, row, cell, 4 * h + channel] = 1
                else:
                    spatial[chip, pos[ok], row[ok], cell[ok], 4 * h + channel[ok]] = 1
    return dict(opp_hand=hand, opp_elx=elx, delta_hp=delta, delta_valid=delta_valid,
                spatial=spatial, spatial_valid=spatial_valid)


def host_rollout(batch):
    """One host copy of packets for labels and reservoir sampling. Actor stays on device."""
    def host(x):
        return x.detach().cpu().numpy()
    side = host(batch.first_side)
    outcome = host(batch.rewards).astype(np.int32)*(1-2*side.astype(np.int32))
    # Labels, reservoir and both value targets follow the current state.
    return dict(packed=host(batch.critic_packed).view(np.uint32), first_side=side, winner=outcome,
                stale_rejected=host(batch.stale_rejected),
                done=host(batch.dones), fault=host(batch.faults), accepted=host(batch.accepted),
                short_rewards=host(batch.short_rewards), episode_id=host(batch.episode_id),
                decision_index=host(batch.decision_index), v=host(batch.v), vs=host(batch.vs),
                tail_v=host(batch.tail_v), tail_vs=host(batch.tail_vs))


def prepare_targets(batch, replay: TerminalReplay, *, seed, critic_k=8, need_aux=True):
    r = host_rollout(batch)
    u = r["packed"]
    c, t, e = r["done"].shape
    rows = e + e//2
    returns = compute_returns(r)
    valid = returns.valid
    wdl_valid = valid & r["done"]
    actor = dict(packed=batch.packed[:, :, :rows], oracle=batch.oracle, actions=batch.actions,
                 old_logp=batch.old_logp, valid=batch.learner_valid,
                 adv=_learners(returns.adv, True).astype(np.float32),
                 g=_learners(returns.g, True).astype(np.float32))
    if need_aux:
        actor.update(wdl=1 + _learners(returns.winner, True), wdl_valid=_learners(wdl_valid),
                     **auxiliary_labels(r, valid))
    # Keep replay patches entirely separate from the GPU actor ring.
    pair = u.reshape(c, t, 2, e, STRIDE_U32).swapaxes(2, 3)
    critic = dict(u=pair, y=returns.g.astype(np.float32), gs=returns.gs.astype(np.float32),
                  wdl=1+returns.winner, valid=valid, short_valid=valid.copy(),
                  wdl_valid=wdl_valid.copy(), is_replay=np.zeros_like(valid))
    inserted = replay.observe(r, returns, pair)
    mix_replay(critic, replay, seed, critic_k)
    device = batch.packed.device
    for group in (actor, critic):
        for k, v in group.items():
            if isinstance(v, np.ndarray):
                if v.dtype == np.uint32:
                    v = v.view(np.int32)
                group[k] = torch.from_numpy(v).to(device, non_blocking=True)
    candidates = int(_learners(valid).sum())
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
    return actor, critic, metrics
