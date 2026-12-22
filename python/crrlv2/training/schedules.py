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


def option_entropy(update, initial, floor, start, end):
    """One-based update, with exact plateaus (including an optional zero floor)."""
    if not end or update <= start:
        return initial
    if update >= end:
        return floor
    x = (update-start)/(end-start)
    return floor+(initial-floor)*.5*(1.+math.cos(math.pi*x))


def training_schedule(update: int, frames: int, total_frames: int, *, warmup_updates=150,
                      schedule_frames=0, prior_decay_start=60_000_000, prior_decay_end=3_000_000_000,
                      tile_decay_start=100_000_000, tile_decay_end=2_500_000_000,
                      use_action_prior=True) -> dict:
    if total_frames < 1 or frames < 0 or update < 0:
        raise ValueError("invalid schedule position")
    warm = min((update + 1) / warmup_updates, 1.0) if warmup_updates else 1.0
    frac = min(frames / (schedule_frames or total_frames), 1.0)
    # Cosine decay of LR after 20% of total frames: 1.5e-4 -> 1.5e-5
    if frac <= 0.20:
        base_lr = 1.5e-4
    else:
        p = (frac - 0.20) / 0.80
        base_lr = 1.5e-5 + 0.5 * (1.5e-4 - 1.5e-5) * (1.0 + math.cos(math.pi * p))
    beta_prior = _prior(_rescale(frames, prior_decay_start, prior_decay_end,
                                 60_000_000, 3_000_000_000)) if use_action_prior else 0.
    beta_tile = _tile(_rescale(frames, tile_decay_start, tile_decay_end, 100_000_000, 2_500_000_000))
    stage = 1 if frames < 800_000_000 else (2 if frames / total_frames < 0.85 else 3)
    return dict(
        stage=stage, update=int(update), frames=int(frames), total_frames=int(total_frames),
        lr=float(base_lr * warm), beta_prior=float(beta_prior), beta_tile=float(beta_tile),
        ppg_every=16 if stage == 3 else 8,
    )


def _rescale(frames, start, end, original_start, original_end):
    """Preserve the relative positions of all internal decay knots."""
    if (start, end) == (original_start, original_end):
        return frames
    if not 0 <= start < end:
        raise ValueError('invalid decay interval')
    t = min(1., max(0., (frames-start)/(end-start)))
    return original_start + t*(original_end-original_start)


def _prior(frames):
    # Prior KL: 0.04 (0..60M) -> log-linear 0.004 (250M) -> 0.0005 (1.5B) -> 0.0 (3.0B)
    if frames <= 60_000_000:
        beta_prior = 0.04
    elif frames <= 250_000_000:
        t = (frames - 60_000_000) / 190_000_000
        beta_prior = 0.04 * (0.1 ** t)
    elif frames <= 1_500_000_000:
        t = (frames - 250_000_000) / 1_250_000_000
        beta_prior = 0.004 * (0.125 ** t)
    elif frames <= 3_000_000_000:
        t = (frames - 1_500_000_000) / 1_500_000_000
        beta_prior = 0.0005 * (1.0 - t)
    else:
        beta_prior = 0.0
    return beta_prior


def _tile(frames):
    # Tile entropy: 0.008 (0..100M) -> log-linear 0.002 (600M) -> 0.0005 (2.5B)
    if frames <= 100_000_000:
        beta_tile = 0.008
    elif frames <= 600_000_000:
        t = (frames - 100_000_000) / 500_000_000
        beta_tile = 0.008 * (0.25 ** t)
    elif frames <= 2_500_000_000:
        t = (frames - 600_000_000) / 1_900_000_000
        beta_tile = 0.002 * (0.25 ** t)
    else:
        beta_tile = 0.0005
    return beta_tile
