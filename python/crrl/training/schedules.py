import math
from statistics import median


class TargetKL:
    """Control the next PPO epoch using completed, post-warmup epochs only."""

    def __init__(self, *, ppo_kl_target, ppo_kl_tolerance, ppo_kl_interval, ppo_kl_beta_init,
                 ppo_kl_beta_min, ppo_kl_beta_max, ppo_kl_factor):
        self.target = ppo_kl_target
        self.low = self.target * (1 - ppo_kl_tolerance)
        self.high = self.target * (1 + ppo_kl_tolerance)
        self.interval = ppo_kl_interval
        self.beta = ppo_kl_beta_init
        self.minimum, self.maximum = ppo_kl_beta_min, ppo_kl_beta_max
        self.factor = ppo_kl_factor
        self.window = []

    def observe(self, final_kl, *, warmup):
        used = self.beta
        value = None
        if not warmup and final_kl is not None:
            self.window.append(final_kl)
            if len(self.window) == self.interval:
                value = median(self.window)
                self.window.clear()
                if value > self.high and not math.isclose(value, self.high):
                    self.beta = min(self.beta * self.factor, self.maximum)
                elif value < self.low and not math.isclose(value, self.low):
                    self.beta = max(self.beta / self.factor, self.minimum)
        return dict(target=self.target, beta=used, next_beta=self.beta, final_kl=final_kl,
                    window_median=value, pending=len(self.window), warmup=warmup)

    def state_dict(self):
        return dict(beta=self.beta, window=self.window.copy())

    def load_state_dict(self, state):
        beta, window = state['beta'], state['window']
        if (not self.minimum <= beta <= self.maximum or len(window) >= self.interval
                or not all(math.isfinite(v) and v >= 0 for v in window)):
            raise ValueError('Invalid PPO KL controller state')
        self.beta, self.window = beta, list(window)


def cosine_decay(update, initial, floor, start, end):
    """Cosine interpolation on the caller’s clock, with exact plateaus."""
    if not end or update <= start:
        return initial
    if update >= end:
        return floor
    x = (update-start)/(end-start)
    return floor+(initial-floor)*.5*(1.+math.cos(math.pi*x))


def training_schedule(update: int, frames: int, total_frames: int, *, warmup_updates=50,
                      lr_schedule_frames=0, lr_peak=1.5e-4, lr_floor=1.5e-4, lr_hold_fraction=.2,
                      prior_decay_start_frames=15_000_000, prior_decay_end_frames=90_000_000,
                      elixir_prior_kl_weight=0., elixir_prior_kl_floor=0.,
                      tile_decay_start_frames=15_000_000, tile_decay_end_frames=90_000_000,
                      tile_entropy_weight=.002, tile_entropy_mid_ratio=1.,
                      tile_entropy_end_ratio=1., tile_knot_fraction=5/24) -> dict:
    """Use frames collected before this update. Only warmup uses the update clock."""
    if total_frames < 1 or frames < 0 or update < 0:
        raise ValueError("invalid schedule position")
    warm = min((update + 1) / warmup_updates, 1.0) if warmup_updates else 1.0
    frac = frames / (lr_schedule_frames or total_frames)
    base_lr = cosine_decay(frac, lr_peak, lr_floor, lr_hold_fraction, 1.)
    beta_prior = cosine_decay(frames, elixir_prior_kl_weight, elixir_prior_kl_floor,
                              prior_decay_start_frames, prior_decay_end_frames)
    # Keep the two log-linear tile segments independent of the mana schedule.
    knot = tile_decay_start_frames + tile_knot_fraction * (tile_decay_end_frames - tile_decay_start_frames)
    if frames <= tile_decay_start_frames:
        beta_tile = tile_entropy_weight
    elif frames <= knot:
        t = (frames - tile_decay_start_frames) / (knot - tile_decay_start_frames)
        beta_tile = tile_entropy_weight * tile_entropy_mid_ratio ** t
    elif frames < tile_decay_end_frames:
        t = (frames - knot) / (tile_decay_end_frames - knot)
        beta_tile = tile_entropy_weight * tile_entropy_mid_ratio * (tile_entropy_end_ratio / tile_entropy_mid_ratio) ** t
    else:
        beta_tile = tile_entropy_weight * tile_entropy_end_ratio
    return dict(update=int(update), frames=int(frames), total_frames=int(total_frames),
                lr=float(base_lr * warm), beta_prior=float(beta_prior), beta_tile=float(beta_tile))
