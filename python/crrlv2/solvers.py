"""Meta-strategies for finite, symmetric two-player zero-sum games."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SymmetricMetaStrategy:
    weights: np.ndarray
    prd_value: float
    max_exploit: float
    duality_gap: float

    def as_dict(self):
        return dict(weights=self.weights.tolist(), prd_value=self.prd_value,
                    max_exploit=self.max_exploit, duality_gap=self.duality_gap)


def _payoffs(win_rates):
    w = np.asarray(win_rates, dtype=np.float64)
    if w.ndim != 2 or not w.size or w.shape[0] != w.shape[1] or not np.isfinite(w).all():
        raise ValueError("win rates must form a finite, nonempty square matrix")
    if (np.any((w < 0) | (w > 1)) or not np.allclose(w + w.T, 1, atol=1e-12, rtol=0)):
        raise ValueError("win rates must be complementary, with 0.5 on the diagonal")
    return (w - w.T) * 0.5


def _project(values, gamma):
    floor = gamma / values.size
    residual_mass = 1.0 - gamma
    if not residual_mass:
        return np.full_like(values, floor)
    shifted = values - floor
    ordered = np.sort(shifted)[::-1]
    indices = np.arange(1, values.size + 1)
    thresholds = (np.cumsum(ordered) - residual_mass) / indices
    threshold = thresholds[np.flatnonzero(ordered > thresholds)[-1]]
    residual = np.maximum(shifted - threshold, 0.0)
    return floor + residual * (residual_mass / residual.sum())


def _result(payoffs, weights):
    values = payoffs @ weights
    exploit = float(values.max())
    return SymmetricMetaStrategy(weights, float(weights @ values), exploit, 2.0 * exploit)


def solve_projected_replicator_dynamics(win_rates, *, exploration_gamma=0.4,
                                        iterations=5000, step_size=0.05):
    a = _payoffs(win_rates)
    if not 0 <= exploration_gamma <= 1 or iterations < 1 or not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("invalid projected replicator dynamics settings")
    weights = np.full(len(a), 1.0 / len(a))
    initial = a @ weights
    if exploration_gamma == 1 or np.all(initial == initial[0]):
        return _result(a, weights)
    total = weights.copy()
    for _ in range(iterations):
        values = a @ weights
        weights = _project(weights + step_size * weights * (values - weights @ values), exploration_gamma)
        total += weights
    return _result(a, _project(total / (iterations + 1), exploration_gamma))


def solve_symmetric_nash(win_rates):
    """Minimize the best pure response value. The symmetric game value is zero."""
    a = _payoffs(win_rates)
    from scipy.optimize import linprog
    n = len(a)
    solution = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.c_[a, -np.ones(n)], b_ub=np.zeros(n),
                       A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0],
                       bounds=[(0.0, None)] * n + [(None, None)], method="highs",
                       options=dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9))
    if not solution.success:
        raise RuntimeError(f"symmetric Nash LP failed: {solution.message}")
    weights = np.maximum(solution.x[:n], 0.0)
    weights[weights < 1e-12] = 0.0
    result = _result(a, weights / weights.sum())
    if result.duality_gap >= 1e-7:
        raise RuntimeError(f"symmetric Nash LP returned gap {result.duality_gap:g}")
    return result


def bradley_terry_elo(wins, games, *, center=1000.0, prior_games=2.0, sparse=False):
    """Fit all paired outcomes jointly. A symmetric half-win prior fixes separation."""
    from scipy.optimize import minimize
    from scipy.special import expit

    wins, games = np.asarray(wins, dtype=float), np.asarray(games, dtype=float)
    if (games.ndim != 2 or games.shape[0] != games.shape[1] or wins.shape != games.shape
            or not len(games) or not np.isfinite(games).all() or not np.isfinite(wins).all()
            or np.any(wins < 0) or np.any(wins > games)
            or not np.allclose(games, games.T) or not np.allclose(wins + wins.T, games)
            or not np.isfinite(prior_games) or prior_games <= 0 or not np.isfinite(center)):
        raise ValueError("BT Elo needs complementary square wins and games matrices and a positive prior")
    left, right = np.triu_indices(len(wins), 1)
    if sparse and len(wins)>1:
        from scipy.sparse.csgraph import connected_components
        if connected_components(games, directed=False, return_labels=False)!=1:
            raise ValueError('Cannot compare disconnected Elo histories')
        played = games[left, right] > 0
        left, right = left[played], right[played]
    count = games[left, right] + prior_games
    success = wins[left, right] + prior_games / 2

    def objective(free):
        ratings = np.empty(len(wins), dtype=float)
        ratings[0] = 0.0
        ratings[1:] = free
        diff = ratings[left] - ratings[right]
        loss = np.sum(count * np.logaddexp(0, diff) - success * diff)
        residual = count * expit(diff) - success
        gradient = (np.bincount(left, residual, minlength=len(ratings))
                    - np.bincount(right, residual, minlength=len(ratings)))
        return loss, gradient[1:]

    if len(wins) == 1:
        return np.array([center])
    x0 = np.zeros(len(wins) - 1, dtype=float)
    result = minimize(objective, x0, jac=True, method="BFGS")
    if not result.success and np.linalg.norm(result.jac, ord=np.inf) > 1e-5:
        result = minimize(objective, result.x, jac=True, method="L-BFGS-B",
                          options={"ftol": 0.0, "gtol": 1e-9})
    if not result.success and np.linalg.norm(result.jac, ord=np.inf) > 1e-5:
        raise RuntimeError(f"Bradley–Terry fit failed: {result.message}")
    scores = np.empty(len(wins), dtype=float)
    scores[0] = 0.0
    scores[1:] = result.x
    scores -= scores.mean()
    return center + (400 / np.log(10)) * scores
