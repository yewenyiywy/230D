"""Deep BSDE with MLP and KAN networks against Monte Carlo and nested Monte Carlo.

Experiment 1 (static) prices an arithmetic basket call today.
Experiment 2 (dynamic) needs the value and delta at every rebalancing date on every
scenario path, where Monte Carlo has to be nested.
"""
