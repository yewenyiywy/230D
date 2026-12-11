"""Run one job of the two Deep BSDE experiments and write its result as JSON.

Jobs (separate processes so they can run in parallel):
  bsde-dynamic    D KIND SEED     Deep BSDE value and delta at every node, heterogeneous
                                  geometric basket (exact answer known everywhere)
  nested          D INNER [stepped]  nested MC at the same nodes
  bsde-hedge      D KIND SEED     delta hedge of the heterogeneous arithmetic basket with the
                                  Deep BSDE delta (no closed form exists)
  hedge-baselines D               the same hedge with nested-MC and Levy deltas, and the price
                                  reference

Both experiments use a heterogeneous market (volatilities 10%-60%, factor loadings
0.2-0.9), where the arithmetic basket is visibly non-lognormal.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .market import Basket
from .solver import Solver

OUT = Path("empirical_results/bsde")
ITERATIONS = 3000
BATCH = 512
REFERENCE_PAIRS = 2**22
OUTER_PATHS, OUTER_SEED = 500, 2026  # Experiment 1 scenarios
HEDGE_PATHS, HEDGE_SEED = 1000, 77  # Experiment 2 hedging paths
HEDGE_INNER = (100, 1_000, 10_000)


def write(name, payload, arrays=None):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    if arrays:
        np.savez_compressed(OUT / f"{name}.npz", **arrays)
    print(json.dumps(payload)[:300], flush=True)


def nodes_of(market, paths):
    """All rebalancing dates on all paths: times (n,), states (n, d)."""
    count, n = paths.shape[0], market.steps
    times = np.tile(np.arange(n) * market.dt, count)
    return times, paths[:, :-1].reshape(-1, market.dimension)


# ---- Experiment 1: dynamic pricing -----------------------------------------------------------


def dynamic_market(d):
    return Basket.heterogeneous(d, payoff="geometric")


def outer_scenarios(market):
    paths = market.paths_numpy(OUTER_PATHS, np.random.default_rng(OUTER_SEED))
    return (paths, *nodes_of(market, paths))


def hedge_pnl(market, paths, deltas):
    """Discounted P&L of a self-financing delta hedge rebalanced at every grid date, short the
    option, excluding the premium (a constant, so it does not affect dispersion)."""
    count, n, d = paths.shape[0], market.steps, market.dimension
    dl = deltas.reshape(count, n, d)
    disc = np.exp(-market.rate * np.arange(n + 1) * market.dt)
    discounted = market.spot * np.exp(paths) * disc[None, :, None]
    gains = (dl * np.diff(discounted, axis=1)).sum(axis=(1, 2))
    return gains - disc[-1] * market.payoff_value(paths[:, -1])


def score(market, paths, times, states, values, deltas):
    """Accuracy, hedging and exposure metrics against the exact geometric-basket solution."""
    n, d = market.steps, market.dimension
    exact_v, exact_d = market.geometric_exact(states, market.maturity - times)
    v0 = float(market.geometric_exact(np.zeros(d), np.array(market.maturity))[0])

    def rel(a, b):
        return float(np.sqrt(((a - b) ** 2).sum() / (b**2).sum()))

    late = times >= 0.75 * market.maturity
    pnl, pnl_exact = hedge_pnl(market, paths, deltas), hedge_pnl(market, paths, exact_d)
    v_grid, e_grid = values.reshape(-1, n), exact_v.reshape(-1, n)
    pfe, pfe_exact = np.quantile(v_grid, 0.95, axis=0), np.quantile(e_grid, 0.95, axis=0)
    return {
        "v0_exact": v0,
        "value_rmse": float(np.sqrt(((values - exact_v) ** 2).mean())),
        "value_rmse_pct_of_v0": float(100 * np.sqrt(((values - exact_v) ** 2).mean()) / v0),
        "value_rmse_last_quarter": float(np.sqrt(((values - exact_v)[late] ** 2).mean())),
        "delta_rel_rmse_pct": 100 * rel(deltas, exact_d),
        "delta_rel_rmse_pct_last_quarter": 100 * rel(deltas[late], exact_d[late]),
        "pnl_std": float(pnl.std(ddof=1)),
        "pnl_std_exact_delta": float(pnl_exact.std(ddof=1)),
        "pnl_std_vs_exact_delta": float((pnl - pnl_exact).std(ddof=1)),
        "pfe95": pfe.tolist(),
        "pfe95_exact": pfe_exact.tolist(),
        "pfe95_max_abs_error": float(np.abs(pfe - pfe_exact).max()),
        "ee_max_abs_error": float(np.abs(v_grid.mean(0) - e_grid.mean(0)).max()),
    }


def nested(d, inner, stepped):
    market = dynamic_market(d)
    paths, times, states = outer_scenarios(market)
    start = time.perf_counter()
    values, deltas = market.nested_monte_carlo(
        states, market.maturity - times, inner, seed=inner + d, stepped=stepped
    )
    seconds = time.perf_counter() - start
    write(
        f"nested_d{d}_k{inner}{'_stepped' if stepped else ''}",
        {
            "dimension": d,
            "method": "nested_mc_stepped" if stepped else "nested_mc",
            "inner": inner,
            "nodes": len(times),
            "seconds": seconds,
            "seconds_per_node": seconds / len(times),
            **score(market, paths, times, states, values, deltas),
        },
    )


def bsde_dynamic(d, kind, seed):
    market = dynamic_market(d)
    solver = Solver(market, kind, seed).fit(ITERATIONS, BATCH, log_every=500)
    paths, times, states = outer_scenarios(market)
    start = time.perf_counter()
    values, deltas = solver.evaluate(times, states)
    inference = time.perf_counter() - start
    write(
        f"bsde_dynamic_d{d}_{kind}_s{seed}",
        {
            "dimension": d,
            "method": kind,
            "seed": seed,
            "parameters": solver.parameters,
            "fit_seconds": solver.fit_seconds,
            "inference_seconds": inference,
            "nodes": len(times),
            "loss": solver.history,
            **score(market, paths, times, states, values, deltas),
        },
    )


# ---- Experiment 2: hedging without a closed form ---------------------------------------------


def hedge_market(d):
    return Basket.heterogeneous(d, payoff="arithmetic")


def hedge_paths(market):
    paths = market.paths_numpy(HEDGE_PATHS, np.random.default_rng(HEDGE_SEED))
    return (paths, *nodes_of(market, paths))


def bsde_hedge(d, kind, seed):
    market = hedge_market(d)
    solver = Solver(market, kind, seed).fit(ITERATIONS, BATCH, log_every=500)
    paths, times, states = hedge_paths(market)
    start = time.perf_counter()
    _, deltas = solver.evaluate(times, states)
    inference = time.perf_counter() - start
    price, delta0 = solver.price_today()
    pnl = hedge_pnl(market, paths, deltas)
    write(
        f"hedge_d{d}_{kind}_s{seed}",
        {
            "dimension": d,
            "method": kind,
            "seed": seed,
            "parameters": solver.parameters,
            "fit_seconds": solver.fit_seconds,
            "inference_seconds": inference,
            "nodes": len(times),
            "price": price,
            "delta0": delta0.tolist(),
            "pnl_std": float(pnl.std(ddof=1)),
            "loss": solver.history,
        },
        {"pnl": pnl},
    )


def hedge_baselines(d):
    market = hedge_market(d)
    reference = market.monte_carlo(REFERENCE_PAIRS, seed=4400 + d)
    levy_price, levy_delta0 = market.moment_matched(np.zeros((1, d)), np.array([market.maturity]))
    write(
        f"hedge_reference_d{d}",
        {
            "dimension": d,
            "reference": reference,
            "levy_price": float(levy_price[0]),
            "levy_delta0": levy_delta0[0].tolist(),
            "vols": market.vol.tolist(),
            "betas": market.beta.tolist(),
        },
    )
    paths, times, states = hedge_paths(market)
    tau = market.maturity - times
    methods = [("levy", None)] + [("nested", k) for k in HEDGE_INNER]
    for name, inner in methods:
        start = time.perf_counter()
        if name == "levy":
            _, deltas = market.moment_matched(states, tau)
        else:
            _, deltas = market.nested_monte_carlo(states, tau, inner, seed=inner + 31 * d)
        seconds = time.perf_counter() - start
        pnl = hedge_pnl(market, paths, deltas)
        label = name if inner is None else f"nested_k{inner}"
        write(
            f"hedge_d{d}_{label}",
            {
                "dimension": d,
                "method": label,
                "seconds": seconds,
                "nodes": len(times),
                "seconds_per_node": seconds / len(times),
                "pnl_std": float(pnl.std(ddof=1)),
            },
            {"pnl": pnl},
        )


def main():
    jobs = ["bsde-dynamic", "nested", "bsde-hedge", "hedge-baselines"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=jobs)
    parser.add_argument("args", nargs="+")
    parser.add_argument("--threads", type=int, default=2)
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    d = int(a.args[0])
    if a.job == "bsde-dynamic":
        bsde_dynamic(d, a.args[1], int(a.args[2]))
    elif a.job == "nested":
        nested(d, int(a.args[1]), len(a.args) > 2 and a.args[2] == "stepped")
    elif a.job == "bsde-hedge":
        bsde_hedge(d, a.args[1], int(a.args[2]))
    else:
        hedge_baselines(d)


if __name__ == "__main__":
    main()
