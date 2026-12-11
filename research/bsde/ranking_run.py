"""Run one job of the ranking-contract experiments and write its result as JSON.

Jobs (separate processes so they can run in parallel):
  scenarios            simulated week paths for the simulation week and the conditional
                       Monte Carlo reference prices and deltas at every hourly node
  mc KIND DRAWS        Monte Carlo prices and deltas at the same nodes; KIND is lr
                       (plain Monte Carlo, likelihood-ratio delta) or cond (conditional MC)
  fit WEEK NET SEED [grad]
                       train a Deep BSDE solver on WEEK's calibrated market, evaluate it on the
                       week's realised hourly path, and on the simulated scenarios if WEEK is the
                       simulation week
  real WEEK            conditional (reference) and likelihood-ratio Monte Carlo on WEEK's
                       realised hourly path
  latency              response time for one state (eight prices and 64 hedge ratios) on one
                       thread; network latency does not depend on the trained weights

Each week's market is calibrated only to Binance data before the week opens; the week's own
prices are used only for evaluation.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .ranking import RankingMarket, RankingSolver

DATA = Path("data/extensions/ranking")
OUT = Path("empirical_results/bsde/ranking")
SIM_WEEK = "2026-11-30"
SCENARIOS, SCENARIO_SEED = 500, 2027
REF_DRAWS = 20_000
ITERATIONS, BATCH = 3000, 256


def write(name, payload, arrays=None):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    if arrays:
        np.savez_compressed(OUT / f"{name}.npz", **arrays)
    print(json.dumps(payload)[:300], flush=True)


def event(week):
    return json.loads((DATA / f"{week}.json").read_text())


def realised_path(ev, market):
    """Log returns since the week's open at each hour 0..168 from Binance hourly candles."""
    start = int(datetime.fromisoformat(ev["start"]).timestamp() * 1000)
    end = int(datetime.fromisoformat(ev["end"]).timestamp() * 1000)
    rows = {a: [r for r in ev["candles"][a] if start <= r[0] < end] for a in market.names}
    if any(len(r) != 168 for r in rows.values()):
        raise ValueError("incomplete week")
    opens = np.array([[float(r[1]) for r in rows[a]] for a in market.names]).T  # (168, d)
    last = np.array([float(rows[a][-1][2]) for a in market.names])
    levels = np.vstack((opens, last))
    return np.log(levels / levels[0])


def hourly_nodes(market, paths):
    count, n = paths.shape[0], market.steps
    times = np.tile(np.arange(n) * market.dt, count)
    return times, paths[:, :-1].reshape(-1, market.dimension)


def hedge_pnl(market, paths, prices0, deltas):
    """P&L of selling each outcome at prices0 and holding the dollar deltas hourly.

    Returns (paths, outcomes). Unhedged when deltas is None.
    """
    count, n, d = paths.shape[0], market.steps, market.dimension
    win = market.payoff(paths[:, -1])
    pnl = prices0 - win
    if deltas is None:
        return pnl
    simple = np.expm1(np.diff(paths, axis=1))  # (count, n, d)
    dl = deltas.reshape(count, n, d, d)
    return pnl + np.einsum("cnji,cni->cj", dl, simple)


def scenario_paths(market):
    return market.paths_numpy(SCENARIOS, np.random.default_rng(SCENARIO_SEED))


# ---- jobs ------------------------------------------------------------------------------------


def scenarios():
    market = RankingMarket.from_week(event(SIM_WEEK))
    paths = scenario_paths(market)
    times, states = hourly_nodes(market, paths)
    start = time.perf_counter()
    prices, deltas = market.conditional_mc(states, market.maturity - times, REF_DRAWS, seed=1)
    seconds = time.perf_counter() - start
    write(
        "reference",
        {
            "week": SIM_WEEK,
            "market": market.to_dict(),
            "paths": SCENARIOS,
            "nodes": len(times),
            "draws": REF_DRAWS,
            "seconds": seconds,
            "seconds_per_node": seconds / len(times),
        },
        {"paths": paths, "prices": prices, "deltas": deltas},
    )


def mc(kind, draws):
    market = RankingMarket.from_week(event(SIM_WEEK))
    paths = scenario_paths(market)
    times, states = hourly_nodes(market, paths)
    method = market.conditional_mc if kind == "cond" else market.likelihood_ratio_mc
    start = time.perf_counter()
    prices, deltas = method(states, market.maturity - times, draws, seed=draws + 11)
    seconds = time.perf_counter() - start
    write(
        f"mc_{kind}_{draws}",
        {
            "method": kind,
            "draws": draws,
            "nodes": len(times),
            "seconds": seconds,
            "seconds_per_node": seconds / len(times),
        },
        {"prices": prices, "deltas": deltas},
    )


def fit(week, kind, seed, grad):
    market = RankingMarket.from_week(event(week))
    solver = RankingSolver(market, kind, seed, grad=grad).fit(ITERATIONS, BATCH, log_every=250)
    tag = f"{kind}{'_grad' if grad else ''}_s{seed}"
    real = realised_path(event(week), market)[None]
    times, states = hourly_nodes(market, real)
    prices, deltas = solver.evaluate(times, states)
    payload = {
        "week": week,
        "method": kind,
        "grad": grad,
        "seed": seed,
        "parameters": solver.parameters,
        "fit_seconds": solver.fit_seconds,
        "loss": solver.history,
        "market": market.to_dict(),
    }
    arrays = {"real_prices": prices, "real_deltas": deltas}
    if week == SIM_WEEK:
        paths = scenario_paths(market)
        times, states = hourly_nodes(market, paths)
        start = time.perf_counter()
        prices, deltas = solver.evaluate(times, states)
        payload["inference_seconds"] = time.perf_counter() - start
        payload["nodes"] = len(times)
        arrays |= {"prices": prices, "deltas": deltas}
    write(f"fit_{week}_{tag}", payload, arrays)


def real(week):
    market = RankingMarket.from_week(event(week))
    path = realised_path(event(week), market)[None]
    times, states = hourly_nodes(market, path)
    tau = market.maturity - times
    ref_p, ref_d = market.conditional_mc(states, tau, REF_DRAWS, seed=5)
    lr_p, lr_d = market.likelihood_ratio_mc(states, tau, 10_000, seed=6)
    ev = event(week)
    winner = [
        a
        for a, p in ev["products"].items()
        if float(p["outcome_prices"][p["outcomes"].index("Yes")]) == 1
    ]
    write(
        f"real_{week}",
        {
            "week": week,
            "market": market.to_dict(),
            "winner": winner,
            "terminal_leader": market.names[int(path[0, -1].argmax())],
            "realised_vol": (np.diff(path[0], axis=0).std(0, ddof=1) * np.sqrt(365 * 24)).tolist(),
        },
        {
            "path": path[0],
            "ref_prices": ref_p,
            "ref_deltas": ref_d,
            "lr_prices": lr_p,
            "lr_deltas": lr_d,
        },
    )


def latency():
    torch.set_num_threads(1)
    market = RankingMarket.from_week(event(SIM_WEEK))
    x = np.random.default_rng(0).normal(0, 0.03, (1, market.dimension))
    t = np.array([0.5 * market.maturity])
    xt, tt = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(t, dtype=torch.float32)

    def median_ms(call, repeats):
        call()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            call()
            times.append(time.perf_counter() - start)
        return 1e3 * float(np.median(times))

    def network(kind):
        solver = RankingSolver(market, kind, 0)

        def call():
            with torch.no_grad():
                solver.heads(tt, xt)

        return call

    tau = market.maturity - t
    write(
        "latency",
        {
            "threads": 1,
            "unit": "milliseconds per state",
            "mlp": median_ms(network("mlp"), 2000),
            "kan": median_ms(network("kan"), 500),
            "lr_1000": median_ms(lambda: market.likelihood_ratio_mc(x, tau, 1000, 1), 200),
            "lr_10000": median_ms(lambda: market.likelihood_ratio_mc(x, tau, 10_000, 1), 100),
            "cond_1000": median_ms(lambda: market.conditional_mc(x, tau, 1000, 1), 100),
            "cond_20000": median_ms(lambda: market.conditional_mc(x, tau, REF_DRAWS, 1), 30),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["scenarios", "mc", "fit", "real", "latency"])
    parser.add_argument("args", nargs="*")
    parser.add_argument("--threads", type=int, default=2)
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    if a.job == "scenarios":
        scenarios()
    elif a.job == "mc":
        mc(a.args[0], int(a.args[1]))
    elif a.job == "fit":
        fit(a.args[0], a.args[1], int(a.args[2]), len(a.args) > 3 and a.args[3] == "grad")
    elif a.job == "latency":
        latency()
    else:
        real(a.args[0])


if __name__ == "__main__":
    main()
