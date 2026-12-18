import math


def training_schedule(update: int, frames: int, total_frames: int) -> dict:
    if total_frames < 1 or frames < 0 or update < 0:
        raise ValueError("invalid schedule position")
    warm = min((update + 1) / 150.0, 1.0)
    frac = min(frames / total_frames, 1.0)
    # Cosine decay of LR after 20% of total frames: 1.5e-4 -> 1.5e-5
    if frac <= 0.20:
        base_lr = 1.5e-4
    else:
        p = (frac - 0.20) / 0.80
        base_lr = 1.5e-5 + 0.5 * (1.5e-4 - 1.5e-5) * (1.0 + math.cos(math.pi * p))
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
    stage = 1 if frames < 800_000_000 else (2 if frac < 0.85 else 3)
    return dict(
        stage=stage, update=int(update), frames=int(frames), total_frames=int(total_frames),
        lr=float(base_lr * warm), beta_prior=float(beta_prior), beta_tile=float(beta_tile),
        ppg_every=16 if stage == 3 else 8,
    )
