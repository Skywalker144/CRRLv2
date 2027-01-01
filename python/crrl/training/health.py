"""Training telemetry for CR-Clean (dashboard-compatible + play_by_mana + play_by_cost)."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from ..env._tables import load_schema_v2
from .spells import estimate_coverage, non_summons

WINDOW = 16
MAX_FAULT_RATE = 0.001


def clean(value):
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError("non-finite training telemetry")
    return value


def canonical(obj) -> bytes:
    return json.dumps(clean(obj), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def opening(rollout, *, batch=None):
    """Behavior telemetry: play_by_mana, play_by_cost, spell_share_mixed, unit tile spread."""
    accepted = rollout["accepted"]
    joint = (rollout["fault"] == 0) & accepted[..., 0] & accepted[..., 1]
    if 'learner_valid' in rollout:
        valid = rollout['learner_valid']
    else:
        valid = np.concatenate((joint, joint[..., :rollout['action_info'].shape[2]-joint.shape[-1]]), axis=-1)
    info = rollout["action_info"]
    flags, mana = info[..., 0], info[..., 1]
    actions = np.asarray(rollout["actions"])
    slot = actions[..., 0]
    tile = actions[..., 1]
    free = valid & ((flags & 63) != 0)
    played = free & (slot > 0)

    by_mana = {}
    n0 = p0 = 0
    for name, upper in (("0_2", 20000), ("2_4", 40000), ("4_6", 60000),
                        ("6_8", 80000), ("8_95", 95000), ("ge95", None)):
        avail = free if upper is None else free & (mana < upper)
        n = int(np.count_nonzero(avail))
        p = int(np.count_nonzero(avail & played))
        cnt, pl = n - n0, p - p0
        by_mana[name] = [pl / max(1, cnt), cnt]
        n0, p0 = n, p
    # Keep the historical full_* series comparable across a resume.
    full = int(np.count_nonzero(free & (mana >= 96500)))
    full_play = int(np.count_nonzero(played & (mana >= 96500)))

    card_mask = played & (slot >= 1) & (slot <= 4)
    idx = np.flatnonzero(card_mask)
    choices = flags.reshape(-1)[idx]
    cards, spells = choices & 15, (choices >> 12) & 15
    mixed = ((cards & spells) != 0) & ((cards & ~spells) != 0)
    opt = slot.reshape(-1)[idx] - 1
    ctile = tile.reshape(-1)[idx]
    spell = ((spells >> opt) & 1) != 0
    mixed_n = int(np.count_nonzero(mixed))
    mixed_sp = int(np.count_nonzero(mixed & spell))
    unit_tiles = ctile[~spell]
    hist = np.bincount(unit_tiles, minlength=576)

    # One player per historical match, both players for live self-play.
    stale = rollout.get('stale', np.zeros_like(accepted))
    stale = np.concatenate((stale[..., 0], stale[..., :slot.shape[2]-joint.shape[2], 1]), axis=-1)
    repeated = played & (slot == rollout.get('previous_slots', -1))
    failed = played & stale
    successes = played & ~failed
    valid_minutes = valid.sum()/240
    by_card = {}
    card_stats = {}
    spell_stats = {}
    if 'hand_ids' in rollout:
        ids = rollout['hand_ids']
        names = load_schema_v2().card_names
        cast_ids = ids.reshape(-1, 4)[idx[spell], opt[spell]]
        spell_tiles = ctile[spell]
        spell_stats['spell_tile_histogram'] = np.bincount(
            spell_tiles[non_summons(cast_ids)], minlength=576).tolist()
        if batch is not None:
            accepted_spell = ~failed.reshape(-1)[idx[spell]]
            positions = np.unravel_index(idx[spell][accepted_spell], slot.shape)
            spell_stats['spell_coverage'] = estimate_coverage(
                batch, positions, cast_ids[accepted_spell], spell_tiles[accepted_spell])
        legal = (flags[...,None] & (1 << np.arange(4))) != 0
        available = valid[...,None] & (ids != 0)
        chosen = card_mask[...,None] & (slot[...,None] == np.arange(1,5))
        accepted_cards = chosen & ~failed[...,None]
        def histogram(mask):
            return np.bincount(ids[mask],minlength=256)
        in_hand, playable, attempts, success = map(histogram,
            (available, available & legal, chosen, accepted_cards))
        costs_sum = np.bincount(ids[accepted_cards],weights=mana[card_mask & ~failed],minlength=256)
        for i in np.flatnonzero(in_hand):
            card_stats[names[i]] = dict(in_hand=int(in_hand[i]), legal=int(playable[i]),
                                        attempts=int(attempts[i]), accepted=int(success[i]))
            if success[i]:
                by_card[names[i]] = [int(success[i]),float(costs_sum[i]/success[i]/10000)]
    mean_cost = None
    if len(idx) and "card_id" in rollout:
        ids = rollout["card_id"].reshape(-1)[idx]
        counts = np.bincount(ids)
        totals = np.bincount(ids, weights=mana.reshape(-1)[idx])
        names = load_schema_v2().card_names
        for i in np.flatnonzero(counts):
            if i:
                by_card[names[i]] = [int(counts[i]), float(totals[i]/counts[i]/10000)]

    # Actual played card cost histogram from BF16 hand_cost_u16 (cost / 10)
    by_cost = {"1_2": 0, "3_4": 0, "5_6": 0, "7p": 0}
    if len(idx) and "hand_cost_u16" in rollout:
        hc_u16 = rollout["hand_cost_u16"].reshape(-1, 4)[idx, opt]
        costs = (hc_u16.astype(np.uint32) << np.uint32(16)).view(np.float32) * 10.0
        mean_cost = float(costs.mean())
        by_cost = {
            "1_2": int(np.count_nonzero(costs < 2.5)),
            "3_4": int(np.count_nonzero((costs >= 2.5) & (costs < 4.5))),
            "5_6": int(np.count_nonzero((costs >= 4.5) & (costs < 6.5))),
            "7p": int(np.count_nonzero(costs >= 6.5)),
        }

    return dict(
        play_rate=p/max(n, 1), full_wait_rate=(full-full_play)/max(full, 1),
        free=n, played=p, full=full, full_play=full_play,
        forced_wait=int(valid.sum()-n), voluntary_wait=n-p,
        voluntary_wait_rate=(n-p)/n if n else None,
        accepted_actions=int(successes.sum()), accepted_cards=int((successes & card_mask).sum()),
        cards_per_minute=float((successes & card_mask).sum()/valid_minutes) if valid_minutes else None,
        repeated_slot_intents=int(repeated.sum()), stale_intents=int(failed.sum()),
        stale_repeated_slot=int((repeated & failed).sum()),
        repeated_slot_rate=float(repeated.sum()/p) if p else None,
        rejected_intent_rate=float(failed.sum()/p) if p else None,
        mean_card_cost=mean_cost, card_counts=card_stats,
        unit_tile_histogram=hist.tolist(), **spell_stats,
        play_by_mana=by_mana, play_by_cost=by_cost, play_by_card=by_card,
        mixed_plays=mixed_n, mixed_spell_plays=mixed_sp,
        spell_share_mixed=mixed_sp / max(1, mixed_n),
        unit_plays=len(unit_tiles),
        unit_top4_tile_share=int(np.partition(hist, -4)[-4:].sum()) / max(1, len(unit_tiles)),
        unit_unique_tiles=int(np.count_nonzero(hist)),
    )


def analyze(rows):
    durations = [x["wall_s"] for x in rows]
    seats = sum(x["targets"]["valid_seats"] for x in rows)
    speed = seats / max(sum(durations), 1.e-12)
    peaks = [chip["conservative_gib"] for x in rows for chip in x["chip_memory"]]
    limit = max(peaks) if peaks and None not in peaks else None
    failures, warnings = [], []
    engine_steps = engine_faults = 0
    for x in rows:
        if x["peak_reserved_gib"] > 28:
            failures.append("vram")
        lm, tar = x["learn"], x["targets"]
        engine_steps += tar["engine_steps"]
        engine_faults += tar["engine_faults"]
        if lm["rollback"]["nonfinite"]:
            failures.append("nonfinite")
        k3 = lm.get("initial_policy_kl")
        if k3 is None or any(not math.isfinite(v) or v > 1.e-4 for v in k3):
            failures.append("initial_policy_kl")
    fault_rate = engine_faults / max(engine_steps, 1)
    if engine_faults > 1 and fault_rate > MAX_FAULT_RATE:
        failures.append("engine")
    return dict(
        updates=len(rows), valid_seats=seats, training_frames_per_second=speed,
        seconds=sum(durations),
        update_seconds_p50_p95_p99=np.percentile(durations, [50, 95, 99]).tolist(),
        peak_conservative_gib=limit, engine_steps=engine_steps,
        engine_faults=engine_faults, fault_rate=fault_rate,
        warnings=warnings, failures=sorted(set(failures)),
    )


class Health:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.rows = []

    def preview(self, row: dict) -> dict:
        cand = clean(dict(row, timestamp=time.time()))
        return analyze([*self.rows[1 - WINDOW:], cand])

    def prepare(self, row):
        row = clean(dict(row, timestamp=time.time()))
        row["window"] = analyze([*self.rows[1 - WINDOW:], row])
        return row

    def record(self, row: dict, *, prepared=False) -> dict:
        if not prepared:
            row = self.prepare(row)
        self.rows = [*self.rows[1 - WINDOW:], row]
        data = canonical(row)
        for name in ("train.jsonl", "metrics.jsonl"):
            with (self.root / name).open("ab") as f:
                f.write(data + b"\n")
                f.flush()
                os.fsync(f.fileno())
        atomic(self.root / "health.json", data)
        (self.root / "heartbeat").touch()
        return row
