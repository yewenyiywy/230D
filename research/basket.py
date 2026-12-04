"""Price a hypothetical BTC–ETH digital basket with option-calibrated flat marginals."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from research.empirical import TIME

CORRELATIONS = (-0.5, 0.0, 0.25, 0.5, 0.75, 0.9)
THRESHOLDS = (-0.002, 0.0, 0.002)


def scenario(spot, forward, volatility, normals, rho, threshold):
    """Return a $1 digital estimate and MC standard error under a Gaussian copula."""
    correlated_eth = rho * normals[0] + math.sqrt(1 - rho**2) * normals[1]
    shocks = np.stack((normals[0], correlated_eth))
    std = np.asarray(volatility) * math.sqrt(TIME)
    terminal = np.asarray(forward)[:, None] * np.exp(
        -(std[:, None] ** 2) / 2 + std[:, None] * shocks
    )
    returns = terminal / np.asarray(spot)[:, None] - 1
    success = returns.mean(axis=0) > threshold
    both = (returns > threshold).all(axis=0)
    p = float(success.mean())
    p_both = float(both.mean())
    if rho == 0:
        cutoff = np.asarray(spot) * (1 + threshold)
        independent_both = float(ndtr((np.log(forward / cutoff) - std**2 / 2) / std).prod())
    else:
        independent_both = math.nan
    return {
        "basket_price": p,
        "mc_se": math.sqrt(p * (1 - p) / len(success)),
        "joint_event_price": p_both,
        "independence_analytic_joint": independent_both,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("empirical_results"))
    parser.add_argument("--paths", type=int, default=250_000)
    args = parser.parse_args()
    marginals = pd.read_csv(args.results / "marginals.csv")
    normals = np.random.default_rng(232).standard_normal((2, args.paths))
    rows = []
    for date, group in marginals.groupby("date"):
        group = group.set_index("asset")
        if set(group.index) != {"BTC", "ETH"}:
            continue
        group = group.loc[["BTC", "ETH"]]
        spot, forward, volatility = group[["spot", "forward", "atm_iv"]].to_numpy().T
        for rho in CORRELATIONS:
            for threshold in THRESHOLDS:
                rows.append(
                    {
                        "date": date,
                        "rho": rho,
                        "threshold": threshold,
                        **scenario(spot, forward, volatility, normals, rho, threshold),
                    }
                )
    if not rows:
        parser.error("no date had valid BTC and ETH option inputs")
    result = pd.DataFrame(rows)
    result.to_csv(args.results / "basket_scenarios.csv", index=False)
    print(f"{result['date'].nunique()} matched BTC–ETH dates, {len(result)} scenarios")


if __name__ == "__main__":
    main()
