"""Reproducible, paired out-of-sample evaluation."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .model import generate_paths
from .policy import (classical_cutoff, secretary_stop, choose_tuned_cutoff,
                     solve_policy, secretary_probability)

IMMEDIATE = "Sell immediately"
DEADLINE = "Hold to deadline"
RANDOM = "Random day"
SECRETARY = "Classical secretary"
TUNED = "Tuned secretary"
DP = "Bellman optimal stopping"
ORACLE = "Hindsight oracle"
STRATEGIES = [IMMEDIATE, DEADLINE, RANDOM, SECRETARY, TUNED, DP, ORACLE]

def evaluate(paths, days, objective, initial=100.0):
    """Long-form common-path outcomes. Oracle is non-tradable."""
    n = len(paths)
    rows = np.arange(n)
    all_net = objective.net_ratio(paths, np.arange(paths.shape[1]))
    best_net = all_net.max(axis=1)
    best_gross = paths.max(axis=1)
    result = []
    for name, d in days.items():
        ratio = paths[rows, d]
        net = all_net[rows, d]
        result.append(pd.DataFrame({
            "path": rows, "strategy": name, "sell_day": d,
            "initial_price": initial, "sale_price": initial*ratio,
            "net_proceeds": initial*net, "net_return_pct": 100*(net-1),
            "utility": objective.utility(net),
            "net_regret_pct": 100*(best_net-net),
            "hit_peak": np.isclose(ratio, best_gross, rtol=1e-9, atol=1e-12)
        }))
    return pd.concat(result, ignore_index=True)

def summarize(outcomes, objective):
    records = []
    for name, g in outcomes.groupby("strategy", sort=False):
        r = g.net_return_pct.to_numpy()
        u = g.utility.to_numpy()
        mean = r.mean()
        se = r.std(ddof=1)/np.sqrt(len(r)) if len(r)>1 else np.nan
        q5 = np.quantile(r, .05)
        records.append({
            "strategy": name, "mean_net_return_pct": mean,
            "ci_low": mean-1.96*se, "ci_high": mean+1.96*se,
            "ce_return_pct": 100*(objective.certainty_equivalent(u.mean())-1),
            "p05_return_pct": q5, "loss_pct": 100*np.mean(r<0),
            "peak_hit_pct": 100*g.hit_peak.mean(),
            "mean_regret_pct": g.net_regret_pct.mean(),
            "mean_sell_day": g.sell_day.mean(), "n": len(r)
        })
    return pd.DataFrame(records)

def paired_difference(outcomes, a=DP, b=SECRETARY, field="net_return_pct"):
    p = outcomes.pivot(index="path", columns="strategy", values=field)
    d = (p[a]-p[b]).to_numpy()
    se = d.std(ddof=1)/np.sqrt(len(d)) if len(d)>1 else np.nan
    return float(d.mean()), float(d.mean()-1.96*se), float(d.mean()+1.96*se)

def apply_strategies(paths, objective, policy, tuned_k, rng):
    n, length = paths.shape
    return {
        IMMEDIATE: np.zeros(n, int), DEADLINE: np.full(n, length-1),
        RANDOM: rng.integers(0, length, size=n),
        SECRETARY: secretary_stop(paths, classical_cutoff(length)),
        TUNED: secretary_stop(paths, tuned_k),
        DP: policy.stop(paths),
        ORACLE: objective.net_ratio(paths, np.arange(length)).argmax(axis=1)
    }

@dataclass
class Experiment:
    paths: np.ndarray
    outcomes: pd.DataFrame
    summary: pd.DataFrame
    policy: object
    classical_k: int
    tuned_k: int
    tuning_scores: np.ndarray
    train_n: int

def run_experiment(market, objective, n=10000, seed=42, train_n=5000, grid_size=801):
    children = np.random.SeedSequence(seed).spawn(3)
    training = generate_paths(market, train_n, children[0])
    paths = generate_paths(market, n, children[1])
    tuned, scores = choose_tuned_cutoff(training, objective)
    policy = solve_policy(market, objective, grid_size=grid_size)
    days = apply_strategies(paths, objective, policy, tuned, np.random.default_rng(children[2]))
    outcomes = evaluate(paths, days, objective, market.initial)
    return Experiment(paths, outcomes, summarize(outcomes, objective), policy,
                      classical_cutoff(paths.shape[1]), tuned, scores, train_n)

def validate_secretary(n=100, trials=20000, seed=42):
    """Pure random-order rank experiment, separate from the market model."""
    rng = np.random.default_rng(seed)
    # Independent continuous values induce uniformly random rank permutations.
    paths = rng.random((trials, n))
    best = paths.argmax(axis=1)
    records = []
    for k in range(n):
        hit = (secretary_stop(paths,k)==best).mean()
        records.append((k, secretary_probability(n,k), hit))
    return pd.DataFrame(records, columns=["observations", "theoretical", "simulated"])
