"""Classical rank-based rules and numerical Bellman recursion."""
from dataclasses import dataclass
import numpy as np
from numpy.polynomial.hermite import hermgauss
from .model import Market, Objective

def secretary_probability(n: int, k: int) -> float:
    """Chance of selecting the maximum among n distinct random-order values."""
    if not (n >= 1 and 0 <= k < n):
        raise ValueError("Require n >= 1 and 0 <= k < n.")
    return 1/n if k == 0 else k/n * sum(1/j for j in range(k, n))

def classical_cutoff(n: int) -> int:
    return max(range(n), key=lambda k: secretary_probability(n, k))

def secretary_stop(paths, k):
    """Reject first k observations, then sell at first strict record; else at deadline."""
    n, length = paths.shape
    if not 0 <= k < length:
        raise ValueError("Invalid observation cutoff.")
    if k == 0:
        return np.zeros(n, dtype=int)
    seen_max = paths[:, :k].max(axis=1)
    hits = paths[:, k:] > seen_max[:, None]
    return np.where(hits.any(axis=1), k+hits.argmax(axis=1), length-1)

def choose_tuned_cutoff(training, objective):
    """Optimize sample mean utility on training paths only, never on test paths."""
    rows = np.arange(len(training))
    scores = []
    for k in range(training.shape[1]):
        day = secretary_stop(training, k)
        scores.append(objective.reward(training[rows, day], day).mean())
    return int(np.argmax(scores)), np.array(scores)

@dataclass
class Policy:
    market: Market
    objective: Objective
    grid: np.ndarray
    value: np.ndarray
    continuation: np.ndarray

    def stop(self, paths):
        """Execute sequentially using only today's price and the precomputed policy."""
        if paths.shape[1] != self.market.horizon+1:
            raise ValueError("Paths do not match policy horizon.")
        days = np.full(len(paths), self.market.horizon, dtype=int)
        active = np.ones(len(paths), dtype=bool)
        for t in range(self.market.horizon):
            idx = np.flatnonzero(active)
            if not len(idx):
                break
            x = np.log(paths[idx, t])
            cont = np.interp(x, self.grid, self.continuation[t])
            reward = self.objective.reward(paths[idx, t], t)
            decided = idx[reward >= cont - 1e-12]
            days[decided] = t
            active[decided] = False
        return days

    @property
    def exercise_region(self):
        times = np.arange(self.market.horizon+1)[:, None]
        return self.objective.reward(np.exp(self.grid)[None, :], times) >= self.continuation-1e-12

def solve_policy(market, objective, grid_size=801, quadrature=32):
    """Backward induction on a log-price grid with Gauss-Hermite integration."""
    if grid_size < 101 or quadrature < 8:
        raise ValueError("Grid or quadrature resolution too low.")
    means, sd = market.moments()
    lo = min(-0.4, float((means-8*sd).min())-0.2)
    hi = max(0.4, float((means+8*sd).max())+0.2)
    # Include mean-reverting anchor and initial log price in the numerical domain.
    if market.kind == "Mean reversion":
        lo = min(lo, np.log(market.anchor_ratio)-0.2)
        hi = max(hi, np.log(market.anchor_ratio)+0.2)
    grid = np.sort(np.unique(np.r_[np.linspace(lo, hi, grid_size), 0.0]))
    nodes, weights = hermgauss(quadrature)
    means, sigma = market.transition(grid)
    next_states = means[:, None] + np.sqrt(2)*sigma*nodes[None, :]
    weights = weights/np.sqrt(np.pi)
    T = market.horizon
    V = np.empty((T+1, len(grid)))
    C = np.empty_like(V)
    C[T] = -np.inf
    V[T] = objective.reward(np.exp(grid), T)
    for t in range(T-1, -1, -1):
        # Clip at distant grid boundaries; widening/refining the grid checks sensitivity.
        expected = np.interp(next_states.ravel(), grid, V[t+1]).reshape(next_states.shape)
        C[t] = np.sum(expected * weights[None, :], axis=1)
        V[t] = np.maximum(objective.reward(np.exp(grid), t), C[t])
    return Policy(market, objective, grid, V, C)
