"""Build publication figures from frozen result CSV and JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.switch_backend("Agg")

NAVY, TEAL, AMBER, GREY = "#172949", "#087e81", "#b85a14", "#52627b"


def finish(fig, axis, folder, name):
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.grid(axis="y", alpha=0.22, linewidth=0.65)
    axis.set_axisbelow(True)
    fig.savefig(folder / f"{name}.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def quotes(root, folder):
    data = pd.read_csv(root / "btc_prices.csv")
    holdout = data[(data["split"] == "holdout") & data["two_sided_target"]]
    selected = holdout[holdout["date"] == holdout.groupby("date").size().idxmax()]
    selected = selected.sort_values("strike")
    x = 100 * (selected["strike"] / selected["spot"] - 1)
    fig, ax = plt.subplots(figsize=(8, 3.35), layout="constrained")
    ax.fill_between(
        x,
        100 * selected["call_spread_lower"],
        100 * selected["call_spread_upper"],
        color=NAVY,
        alpha=0.13,
        label="Deribit call-spread bounds",
    )
    ax.vlines(
        x,
        100 * selected["bid"],
        100 * selected["ask"],
        linewidth=3,
        color=AMBER,
        label="Kalshi bid–ask",
    )
    ax.plot(x, 100 * selected["flat_price"], color=TEAL, label="Black–76")
    ax.plot(x, 100 * selected["neural_flat_price"], color=GREY, ls="--", label="Deep BSDE")
    ax.scatter(x, 100 * selected["mid"], s=13, color=AMBER, zorder=4)
    ax.set(xlabel="Threshold relative to Deribit index (%)", ylabel="Price (cents per $1)")
    ax.set_title(f"Kalshi threshold ladder at 07:30 UTC · {selected.iloc[0]['date']}", loc="left")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    finish(fig, ax, folder, "btc_holdout")


def digital(root, folder):
    curve = pd.read_csv(root / "digital_bsde_curve.csv")
    curve = curve[curve["standardized_moneyness"].abs() <= 4]
    x = curve["standardized_moneyness"]
    fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    seed_columns = [name for name in curve.columns if name.startswith("seed_")]
    for column in seed_columns:
        ax.plot(x, 100 * (curve[column] - curve["flat_exact"]), color=GREY, alpha=0.35)
    ax.plot(
        x,
        100 * (curve["bsde_price"] - curve["flat_exact"]),
        color=TEAL,
        label="Mean of three seeds",
    )
    ax.axhline(0, color=NAVY, lw=0.8)
    ax.set(xlabel="Standardized log-moneyness (Black–76 d₂)", ylabel="BSDE minus exact (cents)")
    ax.set_title("Neural digital approximation error under identical assumptions", loc="left")
    ax.legend(frameon=False, fontsize=8)
    finish(fig, ax, folder, "digital_error")


def basket(root, folder):
    data = pd.read_csv(root / "basket_scenarios.csv")
    default = data[data["date"] == data["date"].max()]
    fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
    for (threshold, subset), color in zip(
        default.groupby("threshold"), (AMBER, GREY, TEAL), strict=True
    ):
        ax.plot(
            subset["rho"],
            100 * subset["basket_price"],
            marker="o",
            color=color,
            label=f"Basket exceeds {100 * threshold:+.1f}%",
        )
    ax.set(xlabel="Assumed BTC–ETH correlation", ylabel="Basket price (cents per $1)")
    ax.set_title(f"Dependence sensitivity · {default.iloc[0]['date']}", loc="left")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.67), frameon=False, fontsize=8)
    finish(fig, ax, folder, "basket_sensitivity")


def synthetic(root, folder):
    frame = pd.DataFrame(json.loads((root / "synthetic.json").read_text())["results"])
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    for label, marker, color in [("call", "o", TEAL), ("binary", "s", AMBER)]:
        data = frame[frame["payoff"] == label]
        for i, (_, group) in enumerate(data.groupby("dimension")):
            error = 100 * group["abs_error"] / group["reference"]
            x = i + np.linspace(-0.09, 0.09, len(group)) + (0.12 if label == "binary" else -0.12)
            ax.scatter(
                x, error, color=color, marker=marker, label=label.capitalize() if i == 0 else None
            )
    ax.set(
        xticks=range(3),
        xticklabels=["1 asset", "10 assets", "100 assets"],
        ylabel="Absolute relative error (%)",
    )
    ax.set_title("Deep BSDE errors on simulated payoffs", loc="left")
    ax.legend(frameon=False, fontsize=8)
    finish(fig, ax, folder, "synthetic_errors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("empirical_results"))
    args = parser.parse_args()
    folder = args.results / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titleweight": "semibold",
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
            "xtick.color": GREY,
            "ytick.color": GREY,
        }
    )
    for plot in (quotes, digital, basket, synthetic):
        plot(args.results, folder)


if __name__ == "__main__":
    main()
