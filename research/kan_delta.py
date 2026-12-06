"""MLP against KAN inside the Deep BSDE solver: prices, time-0 deltas and hedging error.

Both architectures solve the benchmark cases of ``research.synthetic`` with the same
seeds, training steps and batch size, and about the same number of parameters. The delta
is the sum of the per-asset deltas at time 0, i.e. the price sensitivity to moving every
starting price by one dollar. It is read off the learned controls in two ways: from the
idiosyncratic controls (``delta``) and, for correlated baskets, from the common-factor
control (``delta_from_common``). A well-trained solver gives the same number both ways.

Reference deltas are exact in one dimension. For baskets they use conditional Monte
Carlo: given the idiosyncratic shocks, the basket is lognormal in the common shock, so
the price and its derivative are closed-form inside the expectation. This stays smooth
for the digital, where a bump-and-revalue estimate would be very noisy.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

from research.kan import parameter_count
from research.synthetic import CASES, DISCOUNT, RATE, Integrand, analytic_1d, fit, monte_carlo

ARCHS = ("mlp", "kan")


def analytic_delta_1d(binary):
    d2 = (RATE - 0.04 / 2) / 0.2
    if binary:
        return float(DISCOUNT * norm.pdf(d2) / (100 * 0.2))
    return float(ndtr(d2 + 0.2))


def conditional_reference(case, binary, paths, seed, start=0.0):
    """(price, price se, total delta, delta se) by conditioning on idiosyncratic shocks.

    ``start`` is the valuation time, with every asset at 100 at that time.
    """
    rng = np.random.default_rng(seed)
    variance = case.variance(1) - case.variance(start)
    tau = 1 - start
    discount = math.exp(-RATE * tau)
    s = math.sqrt(variance * case.correlation)
    center = RATE * tau - variance / 2
    prices, deltas = [], []
    for first in range(0, paths, 10_000):
        n = min(10_000, paths - first)
        private = rng.standard_normal((n, case.dimension))
        for sign in (1.0, -1.0):
            a = np.exp(center + sign * math.sqrt(variance * (1 - case.correlation)) * private).mean(
                axis=1
            )  # basket / 100 with the common shock removed
            d = np.log(a) / s
            if binary:
                prices.append(discount * ndtr(d))
                deltas.append(discount * norm.pdf(d) / (100 * s))
            else:
                grown = a * math.exp(s * s / 2)
                prices.append(discount * 100 * (grown * ndtr(d + s) - ndtr(d)))
                deltas.append(discount * grown * ndtr(d + s))
    p, dl = np.concatenate(prices), np.concatenate(deltas)
    return (
        float(p.mean()),
        float(p.std() / math.sqrt(p.size)),
        float(dl.mean()),
        float(dl.std() / math.sqrt(dl.size)),
    )


def reference(case, binary, paths, seed):
    if case.dimension == 1:
        return analytic_1d(binary), 0.0, analytic_delta_1d(binary), 0.0
    return conditional_reference(case, binary, paths, seed)


def summarise(rows):
    """Mean absolute errors per (dimension, payoff, architecture)."""
    out = []
    keys = sorted({(r["dimension"], r["payoff"], r["arch"]) for r in rows})
    for dim, payoff, arch in keys:
        group = [r for r in rows if (r["dimension"], r["payoff"], r["arch"]) == (dim, payoff, arch)]
        ref_delta = group[0]["reference_delta"]
        common = [r["delta_from_common"] for r in group if r["delta_from_common"] is not None]
        common_mae = float(np.mean([abs(c - ref_delta) for c in common])) if common else None
        out.append(
            {
                "dimension": dim,
                "payoff": payoff,
                "arch": arch,
                "seeds": len(group),
                "parameters": group[0]["parameters"],
                "reference_price": group[0]["reference_price"],
                "reference_delta": ref_delta,
                "price_mae": float(np.mean([r["price_abs_error"] for r in group])),
                "delta_mae": float(np.mean([r["delta_abs_error"] for r in group])),
                "delta_relative_mae": float(
                    np.mean([r["delta_abs_error"] for r in group]) / abs(ref_delta)
                ),
                "delta_common_mae": common_mae,
                "delta_common_relative_mae": common_mae / abs(ref_delta) if common else None,
                "hedged_to_unhedged_sd": float(
                    np.mean([r["hedged_to_unhedged_sd"] for r in group])
                ),
                "fit_seconds": float(np.mean([r["fit_seconds"] for r in group])),
            }
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("empirical_results/kan_delta.json"))
    parser.add_argument("--dimensions", type=int, nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--validation-paths", type=int, default=4096)
    parser.add_argument("--reference-paths", type=int, default=200_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[230, 231, 232])
    parser.add_argument("--device", default="cpu", help="cpu or cuda (GPU random streams differ)")
    args = parser.parse_args()
    import torch

    if args.device == "cpu":
        torch.set_num_threads(2)
    rows = []
    for dim in args.dimensions:
        case = CASES[dim]
        for binary in (False, True):
            ref_price, ref_price_se, ref_delta, ref_delta_se = reference(
                case, binary, args.reference_paths, 914 + dim
            )
            if dim > 1:  # the two independent estimators must agree
                plain, plain_se = monte_carlo(case, binary, 100_000, 77 + dim)
                assert abs(plain - ref_price) < 5 * math.hypot(plain_se, ref_price_se)
            for arch in ARCHS:
                params = parameter_count(Integrand(case, binary, arch))
                for seed in args.seeds:
                    start = time.perf_counter()
                    result = fit(
                        case,
                        binary,
                        args.steps,
                        args.batch_size,
                        args.validation_paths,
                        seed,
                        arch=arch,
                        with_delta=True,
                        device=args.device,
                    )
                    sqrt_n = math.sqrt(args.validation_paths)
                    rows.append(
                        {
                            "dimension": dim,
                            "payoff": "binary" if binary else "call",
                            "arch": arch,
                            "seed": seed,
                            "parameters": params,
                            "reference_price": ref_price,
                            "reference_price_se": ref_price_se,
                            "reference_delta": ref_delta,
                            "reference_delta_se": ref_delta_se,
                            "price": result["learned_price"],
                            "price_abs_error": abs(result["learned_price"] - ref_price),
                            "delta": result["delta_private"],
                            "delta_from_common": result["delta_common"],
                            "delta_abs_error": abs(result["delta_private"] - ref_delta),
                            "hedged_to_unhedged_sd": result["held_out_control_variate_se"]
                            / result["held_out_unhedged_se"],
                            "hedged_sd": result["held_out_control_variate_se"] * sqrt_n,
                            "fit_seconds": result["fit_seconds"],
                            "total_seconds": time.perf_counter() - start,
                        }
                    )
                    print(json.dumps(rows[-1]), flush=True)
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    args.out.write_text(
                        json.dumps(
                            {
                                "run": {k: v for k, v in vars(args).items() if k != "out"},
                                "summary": summarise(rows),
                                "results": rows,
                            },
                            indent=2,
                        )
                        + "\n"
                    )


if __name__ == "__main__":
    main()
