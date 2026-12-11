"""Draw the map of Section 3: the equation, two solvers, the networks, how answers are judged."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

NAVY, TEAL, PALE, GREY = "#172949", "#066e71", "#eef5f5", "#5b6673"

ENGLISH = {
    "groups": ["3.1  The problem", "3.2  Solving it", "3.3  Judging\nthe answers"],
    "equation": (
        "The equation",
        "payoff = price today + hedge gains\nunknowns: the price and the hedge",
    ),
    "first": (
        "3.2.1  Terminal-loss solver",
        "learns the price today and the hedge\nused in Section 4",
    ),
    "second": (
        "3.2.2  Value-and-hedge solver",
        "also learns the price at every state\nused in Sections 5 and 6",
    ),
    "network": ("3.2.3  The network inside either solver", "an MLP or a KAN"),
    "baselines": (
        "3.3.1  What we compare with",
        "Monte Carlo, nested Monte Carlo,\nmoment matching; reference values",
    ),
    "measures": (
        "3.3.2  How we score",
        "price error, delta error,\nhedging error, cost",
    ),
}


def draw(labels, path, font=None):
    fig, ax = plt.subplots(figsize=(11, 4.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    extra = {"fontproperties": font} if font is not None else {}

    def box(x, y, width, height, key):
        title, body = labels[key]
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.4,rounding_size=1.5",
                facecolor=PALE,
                edgecolor=TEAL,
                linewidth=1.2,
            )
        )
        ax.text(
            x + width / 2,
            y + height - 4.5,
            title,
            ha="center",
            va="center",
            color=NAVY,
            fontsize=9.5,
            fontweight="bold",
            **extra,
        )
        ax.text(
            x + width / 2,
            y + (height - 8) / 2,
            body,
            ha="center",
            va="center",
            color=NAVY,
            fontsize=8.5,
            linespacing=1.35,
            **extra,
        )

    def arrow(start, end):
        ax.annotate(
            "", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": GREY, "lw": 1.2}
        )

    for label, y in zip(labels["groups"], (87, 52, 11), strict=True):
        ax.text(
            1,
            y,
            label,
            ha="left",
            va="center",
            color=TEAL,
            fontsize=9.5,
            fontweight="bold",
            **extra,
        )

    box(40, 77, 42, 20, "equation")
    box(24, 49, 34, 19, "first")
    box(64, 49, 34, 19, "second")
    box(40, 28, 42, 13, "network")
    box(24, 2, 34, 18, "baselines")
    box(64, 2, 34, 18, "measures")
    arrow((52, 77), (43, 68.5))
    arrow((70, 77), (79, 68.5))
    arrow((52, 41.5), (43, 48.5))
    arrow((70, 41.5), (79, 48.5))
    for y in (73.5, 24.5):
        ax.plot([1, 99], [y, y], color="#c9d3d6", lw=0.8, ls=(0, (4, 3)))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("report/figures/method_map.png"))
    draw(ENGLISH, parser.parse_args().out)
