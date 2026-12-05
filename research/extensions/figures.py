"""Render the two figures used in the listed-market extension report."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.figures import AMBER, GREY, NAVY, TEAL, finish

ROOT = Path("empirical_results/extensions")


def spx_ladder():
    frame = pd.read_csv(ROOT / "spx_prices.csv")
    pool = frame[frame["split"].eq("holdout") & frame["type"].eq("digital") & frame["two_sided"]]
    ladder = pool[pool["date"].eq(pool["date"].max())].sort_values("lower_strike")
    x = np.ceil(ladder["lower_strike"] * 100) / 100
    fig, ax = plt.subplots(figsize=(8, 2.75), layout="constrained")
    ax.fill_between(
        x, 100 * ladder["lower"], 100 * ladder["upper"], color=NAVY, alpha=0.13, label="SPXW bounds"
    )
    ax.vlines(
        x, 100 * ladder["bid"], 100 * ladder["ask"], color=AMBER, lw=2, label="Kalshi bid–ask"
    )
    ax.plot(x, 100 * ladder["svi"], color=TEAL, marker=".", label="SVI")
    ax.set(xlabel="S&P 500 closing threshold", ylabel="Price (¢ per $1)")
    ax.set_title(f"Kalshi closing digital ladder · {ladder.iloc[0]['date']}", loc="left")
    ax.legend(frameon=False, fontsize=8)
    finish(fig, ax, ROOT, "spx_ladder")


def coin_winners():
    frame = pd.read_csv(ROOT / "ranking_prices.csv")
    leaders = frame[frame["yes"].eq(1)].pivot(
        index=["week", "asset"], columns="horizon", values="hybrid"
    )
    x = np.arange(len(leaders))
    label = [f"{day[5:]}\n{coin}" for day, coin in leaders.index]
    fig, ax = plt.subplots(figsize=(8, 2.6), layout="constrained")
    ax.bar(x - 0.18, 100 * leaders["5d"], width=0.36, color=GREY, label="Five days left")
    ax.bar(x + 0.18, 100 * leaders["6h"], width=0.36, color=TEAL, label="Six hours left")
    ax.set(xticks=x, xticklabels=label, ylabel="Price (¢ per $1)", ylim=(0, 108))
    ax.set_title("Model price assigned to the eventual winning coin", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1.02), ncols=2)
    finish(fig, ax, ROOT, "ranking_winners")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "axes.titleweight": "bold"})
    spx_ladder()
    coin_winners()
