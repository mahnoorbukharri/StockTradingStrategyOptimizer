"""Finite-horizon stochastic optimal stopping research."""
from .model import Market, Objective, generate_paths
from .policy import solve_policy, secretary_stop, classical_cutoff
