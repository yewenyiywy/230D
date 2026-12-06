"""Figure for the MLP-against-KAN comparison: delta error and hedging error by training length."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = (
    ("mlp", 400, "#a9c0e0", "MLP, 400 steps"),
    ("kan", 400, "#f2c4a8", "KAN, 400 steps"),
    ("mlp", 2000, "#4c72b0", "MLP, 2,000 steps"),
    ("kan", 2000, "#dd8452", "KAN, 2,000 steps"),
)
CASES = [(p, d) for p in ("call", "binary") for d in (1, 10, 100)]


def delta_error(rows):
    """Mean absolute delta error in percent: common-factor estimate for baskets."""
    ref = rows[0]["reference_delta"]
    key = "delta" if rows[0]["delta_from_common"] is None else "delta_from_common"
    return 100 * float(np.mean([abs(r[key] - ref) for r in rows])) / ref


def hedge_ratio(rows):
    return float(np.mean([r["hedged_to_unhedged_sd"] for r in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("empirical_results"))
    parser.add_argument("--out", type=Path, default=Path("report/figures/kan_delta.png"))
    args = parser.parse_args()
    runs = {
        steps: json.loads((args.results / f"kan_delta_gpu_{steps}steps.json").read_text())[
            "results"
        ]
        for steps in (400, 2000)
    }
    names = [
        f"{'Digital' if p == 'binary' else 'Call'}\n{d} asset{'s' if d > 1 else ''}"
        for p, d in CASES
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    x = np.arange(len(CASES))
    panels = (
        (delta_error, "Delta error at time 0 (% of reference)"),
        (hedge_ratio, "Hedged / unhedged standard deviation"),
    )
    for ax, (measure, title) in zip(axes, panels, strict=True):
        for index, (arch, steps, color, label) in enumerate(SERIES):
            values = [
                measure(
                    [
                        r
                        for r in runs[steps]
                        if (r["payoff"], r["dimension"], r["arch"]) == (p, d, arch)
                    ]
                )
                for p, d in CASES
            ]
            ax.bar(x + 0.2 * (index - 1.5), values, 0.2, color=color, label=label)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks(x, names, fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)


if __name__ == "__main__":
    main()
