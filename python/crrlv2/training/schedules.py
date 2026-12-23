import math


def thinking_depth(seed, update, mode, maximum):
    """One-based update clock. No optimizer, replay or environment RNG is consumed."""
    if type(update) is not int or update < 1 or type(maximum) is not int or maximum < 1:
        raise ValueError('Expected positive update and think_loops_max')
    if mode == 'fixed':
        return maximum
    if mode != 'curriculum' or maximum < 4:
        raise ValueError('Invalid thinking curriculum')
    if update <= 100:
        return 2
    import numpy as np
    rng = np.random.default_rng([seed,update,0x4C4F4F50])
    return int(rng.integers(2,4) if update <= 300 else rng.integers(1,5))


def cosine_decay(update, initial, floor, start, end):
    """Cosine interpolation on the caller’s clock, with exact plateaus."""
    if not end or update <= start:
        return initial
    if update >= end:
        return floor
    x = (update-start)/(end-start)
    return floor+(initial-floor)*.5*(1.+math.cos(math.pi*x))


def option_entropy(update, initial, floor, start, end):
    return cosine_decay(update, initial, floor, start, end)


def training_schedule(update: int, frames: int, total_frames: int, *, warmup_updates=150,
                      schedule_frames=0, lr_peak=1.5e-4, lr_floor=1.5e-5, lr_hold_fraction=.2,
                      prior_decay_start=60_000_000, prior_decay_end=3_000_000_000,
                      mana_prior_kl_weight=.04, mana_prior_kl_floor=0.,
                      tile_decay_start=100_000_000, tile_decay_end=2_500_000_000,
                      tile_entropy_weight=.008, tile_entropy_mid_ratio=.25,
                      tile_entropy_end_ratio=.0625, tile_knot_fraction=5/24,
                      stage2_start_frames=800_000_000, late_fraction=.85,
                      ppg_every_early=8, ppg_every_late=16) -> dict:
    """Use frames collected before this update. Only warmup uses the update clock."""
    if total_frames < 1 or frames < 0 or update < 0:
        raise ValueError("invalid schedule position")
    warm = min((update + 1) / warmup_updates, 1.0) if warmup_updates else 1.0
    frac = frames / (schedule_frames or total_frames)
    base_lr = cosine_decay(frac, lr_peak, lr_floor, lr_hold_fraction, 1.)
    beta_prior = cosine_decay(frames, mana_prior_kl_weight, mana_prior_kl_floor,
                              prior_decay_start, prior_decay_end)
    # Keep the two log-linear tile segments independent of the mana schedule.
    knot = tile_decay_start + tile_knot_fraction * (tile_decay_end - tile_decay_start)
    if frames <= tile_decay_start:
        beta_tile = tile_entropy_weight
    elif frames <= knot:
        t = (frames - tile_decay_start) / (knot - tile_decay_start)
        beta_tile = tile_entropy_weight * tile_entropy_mid_ratio ** t
    elif frames < tile_decay_end:
        t = (frames - knot) / (tile_decay_end - knot)
        beta_tile = tile_entropy_weight * tile_entropy_mid_ratio * (tile_entropy_end_ratio / tile_entropy_mid_ratio) ** t
    else:
        beta_tile = tile_entropy_weight * tile_entropy_end_ratio
    stage = 1 if frames < stage2_start_frames else (2 if frames / total_frames < late_fraction else 3)
    return dict(
        stage=stage, update=int(update), frames=int(frames), total_frames=int(total_frames),
        lr=float(base_lr * warm), beta_prior=float(beta_prior), beta_tile=float(beta_tile),
        ppg_every=ppg_every_late if stage == 3 else ppg_every_early,
    )
