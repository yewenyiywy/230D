"""Generate publication figures from the versioned result summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.figures import AMBER, GREY, NAVY, TEAL, finish

plt.switch_backend("Agg")


def read(path):
    return json.loads(path.read_text())


def solver(results, out):
    frame = pd.DataFrame(read(results / "synthetic.json")["results"])
    fig, ax = plt.subplots(figsize=(7, 2.45), layout="constrained")
    for offset, name, color in [(-0.13, "call", TEAL), (0.13, "binary", AMBER)]:
        for index, (_, rows) in enumerate(frame[frame["payoff"].eq(name)].groupby("dimension")):
            jitter = np.linspace(-0.07, 0.07, len(rows))
            errors = 100 * rows["abs_error"] / rows["reference"]
            ax.scatter(
                index + offset + jitter,
                errors,
                s=28,
                color=color,
                label=name.title() if index == 0 else None,
            )
    ax.set(
        xticks=range(3),
        xticklabels=["1", "10", "100"],
        xlabel="Number of assets",
        ylabel="Absolute relative error (%)",
    )
    ax.legend(frameon=False, loc="upper right")
    finish(fig, ax, out, "solver_benchmarks")


def quote_errors(results, out):
    btc = read(results / "btc_summary.json")["results"]["holdout"]["models"]
    spx = read(results / "extensions" / "spx_summary.json")["results"]
    models = ["Black–76", "Deep BSDE", "SVI"]
    btc_values = [
        btc[k]["mid_mae_cents"]["mean"] for k in ("flat_price", "neural_flat_price", "smile_price")
    ]

    def errors(product):
        return [
            spx[f"holdout_{product}"]["models"][k]["mae_cents"]["mean"]
            for k in ("flat", "neural", "svi")
        ]

    fig, ax = plt.subplots(figsize=(7, 2.55), layout="constrained")
    x = np.arange(3)
    for i, (label, values, color) in enumerate(
        zip(
            ["BTC thresholds", "SPX thresholds", "SPX ranges"],
            [btc_values, errors("digital"), errors("range")],
            [GREY, TEAL, AMBER],
            strict=True,
        )
    ):
        ax.bar(x + 0.24 * (i - 1), values, width=0.23, color=color, label=label)
    ax.set(xticks=x, xticklabels=models, ylabel="Midpoint MAE (¢ per $1)", ylim=(0, 3.65))
    ax.legend(frameon=False, ncols=3, loc="upper center")
    finish(fig, ax, out, "market_quote_errors")


def dependence(results, out):
    frame = pd.read_csv(results / "basket_scenarios.csv")
    latest = frame[frame["date"].eq(frame["date"].max())]
    fig, ax = plt.subplots(figsize=(7, 2.6), layout="constrained")
    for (threshold, rows), color in zip(
        latest.groupby("threshold"), (AMBER, GREY, TEAL), strict=True
    ):
        ax.plot(
            rows["rho"],
            100 * rows["basket_price"],
            color=color,
            marker="o",
            ms=4,
            label=f"Return exceeds {100 * threshold:+.1f}%",
        )
    ax.set(xlabel="Assumed BTC–ETH correlation", ylabel="Digital price (¢ per $1)")
    ax.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(0.98, 0.65))
    finish(fig, ax, out, "basket_dependence")


def ranking(results, out):
    summary = read(results / "extensions" / "ranking_summary.json")["results"]
    fig, ax = plt.subplots(figsize=(7, 2.55), layout="constrained")
    for i, (name, color) in enumerate([("uniform", GREY), ("historical", AMBER), ("hybrid", TEAL)]):
        x = np.arange(2) + 0.24 * (i - 1)
        scores = [summary[f"holdout_{h}"][name]["multiclass_brier"] for h in ("5d", "6h")]
        ax.bar(x, scores, width=0.22, color=color, label=name.capitalize())
    ax.set(
        xticks=range(2),
        xticklabels=["Five days left", "Six hours left"],
        ylim=(0, 1.1),
        ylabel="Mean multiclass Brier score",
    )
    ax.legend(frameon=False, ncols=3, loc="upper center")
    finish(fig, ax, out, "ranking_holdout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("empirical_results"))
    parser.add_argument("--out", type=Path, default=Path("report/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "xtick.color": GREY,
            "ytick.color": GREY,
        }
    )
    for figure in (solver, quote_errors, dependence, ranking):
        figure(args.results, args.out)


if __name__ == "__main__":
    main()
