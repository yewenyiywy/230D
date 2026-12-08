"""Deep BSDE with MLP and KAN networks against nested Monte Carlo and moment matching.

Experiment 1 (dynamic pricing) needs the value and delta at every rebalancing date on every
scenario path, where Monte Carlo has to be nested. Experiment 2 delta-hedges an arithmetic
basket call, which has no closed-form value or delta. The ranking module prices and hedges a
weekly "best-performing coin" prediction market, an eight-asset digital on an argmax.
"""
