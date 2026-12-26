"""Exact discrete-time sampling of GBM or log-price mean reversion."""
from dataclasses import dataclass
import numpy as np

TRADING_DAYS = 252

@dataclass(frozen=True)
class Market:
    horizon: int = 30
    initial: float = 100.0
    drift: float = 0.08
    volatility: float = 0.30
    kind: str = "GBM"
    reversion: float = 8.0
    anchor_ratio: float = 1.02

    def __post_init__(self):
        if not (isinstance(self.horizon, int) and 1 <= self.horizon <= 252):
            raise ValueError("Horizon must be an integer between 1 and 252.")
        if not np.isfinite([self.initial, self.drift, self.volatility, self.reversion, self.anchor_ratio]).all():
            raise ValueError("All parameters must be finite.")
        if not (self.initial > 0 and 0 <= self.volatility <= 3 and abs(self.drift) <= 5
                and self.reversion > 0 and self.anchor_ratio > 0):
            raise ValueError("Invalid market parameters.")
        if self.kind not in ("GBM", "Mean reversion"):
            raise ValueError("Unknown market model.")

    def transition(self, x):
        """Return conditional Gaussian mean and standard deviation of log(S/S0)."""
        dt = 1 / TRADING_DAYS
        if self.kind == "GBM":
            return x + (self.drift - 0.5 * self.volatility**2) * dt, self.volatility * np.sqrt(dt)
        a = np.exp(-self.reversion * dt)
        mean = a * x + (1-a) * np.log(self.anchor_ratio)
        sd = self.volatility * np.sqrt(-np.expm1(-2*self.reversion*dt)/(2*self.reversion))
        return mean, sd

    def moments(self):
        means, vars_ = [0.0], [0.0]
        a = 1.0 if self.kind == "GBM" else np.exp(-self.reversion/TRADING_DAYS)
        for _ in range(self.horizon):
            mean, sd = self.transition(means[-1])
            means.append(mean)
            vars_.append(a*a*vars_[-1] + sd*sd)
        return np.array(means), np.sqrt(vars_)

@dataclass(frozen=True)
class Objective:
    gamma: float = 1.0
    fee_bps: float = 5.0
    carry_bps: float = 1.0

    def __post_init__(self):
        if not np.isfinite([self.gamma, self.fee_bps, self.carry_bps]).all():
            raise ValueError("Objective parameters must be finite.")
        if not (0 <= self.gamma <= 10 and 0 <= self.fee_bps < 10000 and 0 <= self.carry_bps <= 100):
            raise ValueError("Invalid objective parameters.")

    def net_ratio(self, ratio, day):
        """Net proceeds divided by initial price, with a modeled delay charge."""
        return ratio * (1-self.fee_bps/10000) * np.exp(-self.carry_bps/10000 * day)

    def utility(self, net):
        logw = np.log(net)
        if abs(self.gamma-1) < 1e-10:
            return logw
        return np.expm1((1-self.gamma)*logw)/(1-self.gamma)

    def reward(self, ratio, day):
        return self.utility(self.net_ratio(ratio, day))

    def certainty_equivalent(self, mean_utility):
        if abs(self.gamma-1) < 1e-10:
            return np.exp(mean_utility)
        return np.exp(np.log1p((1-self.gamma)*mean_utility)/(1-self.gamma))

def generate_paths(market: Market, n: int, seed: int) -> np.ndarray:
    """Rows are paths; columns are days 0,...,T. Return normalized prices."""
    if n < 1:
        raise ValueError("At least one path is required.")
    rng = np.random.default_rng(seed)
    x = np.zeros((n, market.horizon+1))
    for day in range(1, market.horizon+1):
        mean, sd = market.transition(x[:, day-1])
        x[:, day] = mean + sd*rng.standard_normal(n)
    return np.exp(x)
