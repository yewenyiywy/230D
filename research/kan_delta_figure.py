"""Figure for the MLP-against-KAN comparison: price error, delta error and fit time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"mlp": "#4c72b0", "kan": "#dd8452"}
LABELS = {"mlp": "MLP", "kan": "KAN"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("empirical_results/kan_delta.json"))
    parser.add_argument("--out", type=Path, default=Path("report/figures/kan_delta.png"))
    args = parser.parse_args()
    summary = json.loads(args.results.read_text())["summary"]
    cases = sorted({(s["payoff"], s["dimension"]) for s in summary}, key=lambda c: (c[0], c[1]))
    names = [
        f"{'Digital' if p == 'binary' else 'Call'}\n{d} asset{'s' if d > 1 else ''}"
        for p, d in cases
    ]
    panels = [
        ("price_mae_relative", "Price error (% of reference)", 100),
        ("delta_relative_mae", "Delta error, idiosyncratic controls (%)", 100),
        ("delta_common_relative_mae", "Delta error, common-factor control (%)", 100),
        ("fit_seconds", "Training time per seed (s)", 1),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    x = np.arange(len(cases))
    for ax, (key, title, scale) in zip(axes.flat, panels, strict=True):
        for offset, arch in ((-0.2, "mlp"), (0.2, "kan")):
            values = []
            for payoff, dim in cases:
                row = next(
                    s
                    for s in summary
                    if (s["payoff"], s["dimension"], s["arch"]) == (payoff, dim, arch)
                )
                value = (
                    row["price_mae"] / abs(row["reference_price"])
                    if key == "price_mae_relative"
                    else row[key]
                )
                values.append(np.nan if value is None else scale * value)
            ax.bar(x + offset, values, 0.4, color=COLORS[arch], label=LABELS[arch])
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks(x, names, fontsize=8)
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)


if __name__ == "__main__":
    main()
