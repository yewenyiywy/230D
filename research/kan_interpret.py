"""What the two networks learned: delta surfaces, KAN edge functions and time profiles.

Three diagnostics for the MLP-against-KAN comparison:

1. One asset: the learned delta as a function of the spot price at two dates, against the
   Black-Scholes delta, for a call and a $1 digital.
2. The KAN's first-layer edge functions of the log price, which can be plotted directly
   because each is a function of one variable.
3. Ten assets with time-varying volatility: the learned at-the-money delta through time
   after short and long training, against a conditional Monte Carlo reference.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import ndtr
from scipy.stats import norm

from research.kan_delta import conditional_reference
from research.synthetic import CASES, RATE, Case, fit

COLORS = {"mlp": "#4c72b0", "kan": "#dd8452"}
LABELS = {"mlp": "MLP", "kan": "KAN"}
TERM_CASE = Case(10, 0.3, 50, True)


def black_scholes_delta(spot, time, binary):
    tau = 1 - time
    d2 = (np.log(spot / 100) + (RATE - 0.02) * tau) / (0.2 * math.sqrt(tau))
    if binary:
        return math.exp(-RATE * tau) * norm.pdf(d2) / (spot * 0.2 * math.sqrt(tau))
    return ndtr(d2 + 0.2 * math.sqrt(tau))


def delta_curve(net, step, spots):
    with torch.no_grad():
        return np.array([net.total_delta(step, math.log(s / 100))[0] for s in spots])


def edge_functions(net, grid):
    """First KAN layer: one function of the log price per hidden unit (bias excluded)."""
    layer = net.features[0]
    x = torch.tensor(grid, dtype=torch.float32)[:, None]
    with torch.no_grad():
        basis = layer.basis(x)[:, 0]  # (points, coefficients)
        silu = torch.nn.functional.silu(x)
        out = silu * layer.base.weight[:, 0][None, :] + basis @ layer.spline[:, 0].T
    return out.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("empirical_results/kan_interpret.json"))
    parser.add_argument("--figures", type=Path, default=Path("report/figures"))
    parser.add_argument("--seed", type=int, default=230)
    parser.add_argument("--steps-1d", type=int, default=2000)
    parser.add_argument("--short", type=int, default=400)
    parser.add_argument("--long", type=int, default=8000)
    args = parser.parse_args()
    torch.set_num_threads(2)
    spots = np.linspace(70, 140, 71)
    result = {"run": {k: v for k, v in vars(args).items() if k not in ("out", "figures")}}
    figures = []

    # 1. One-asset delta against the spot price.
    fig, shape_axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    figures.append((fig, "kan_interpret_shape.png"))
    nets = {}
    surfaces = []
    for column, binary in enumerate((False, True)):
        ax = shape_axes[column]
        for step, style in ((20, "-"), (36, "--")):
            time = step / 40
            exact = black_scholes_delta(spots, time, binary)
            ax.plot(spots, exact, color="black", lw=1, ls=style, label=f"Exact, t = {time:.1f}")
            for arch in ("mlp", "kan"):
                if (arch, binary) not in nets:
                    nets[arch, binary] = fit(
                        CASES[1],
                        binary,
                        args.steps_1d,
                        128,
                        256,
                        args.seed,
                        arch=arch,
                        return_net=True,
                    )["net"]
                learned = delta_curve(nets[arch, binary], step, spots)
                ax.plot(
                    spots,
                    learned,
                    color=COLORS[arch],
                    lw=1.3,
                    ls=style,
                    label=f"{LABELS[arch]}, t = {time:.1f}",
                )
                core = (spots >= 85) & (spots <= 120)
                surfaces.append(
                    {
                        "payoff": "binary" if binary else "call",
                        "arch": arch,
                        "time": time,
                        "rmse_spot_85_120": float(np.sqrt(np.mean((learned - exact)[core] ** 2))),
                        "max_exact_delta": float(exact[core].max()),
                    }
                )
        ax.set_title(
            ("Digital" if binary else "Call") + ": delta against spot, one asset",
            fontsize=10,
            loc="left",
        )
        ax.set_xlabel("Spot price")
        ax.legend(frameon=False, fontsize=7)
    result["delta_surfaces"] = surfaces

    # 2. KAN edge functions of the log price (digital).
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    figures.append((fig, "kan_interpret_edges.png"))
    grid = np.linspace(-0.5, 0.5, 201)
    curves = edge_functions(nets["kan", True], grid)
    for j in range(curves.shape[1]):
        ax.plot(100 * np.exp(grid), curves[:, j] - curves[100, j], lw=1)
    ax.axvline(100, color="grey", lw=0.6, ls=":")
    ax.set_title("KAN first-layer functions of the price (digital)", fontsize=10, loc="left")
    ax.set_xlabel("Spot price (strike 100)")
    result["edge_function_range"] = [float(v) for v in np.ptp(curves, axis=0)]

    # 3. Time profile of the at-the-money delta under time-varying volatility.
    steps = list(range(0, 50, 2))
    times = [s / 50 for s in steps]
    reference = [
        conditional_reference(TERM_CASE, False, 20_000, 40 + s, start=t)[2]
        for s, t in zip(steps, times, strict=True)
    ]
    profiles = {"time": times, "reference": reference}
    fig, time_axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    figures.append((fig, "kan_interpret_time.png"))
    for column, arch in ((0, "mlp"), (1, "kan")):
        ax = time_axes[column]
        ax.plot(times, reference, color="black", lw=1.2, label="Reference")
        for count, style in ((args.short, ":"), (args.long, "-")):
            net = fit(TERM_CASE, False, count, 128, 256, args.seed, arch=arch, return_net=True)[
                "net"
            ]
            with torch.no_grad():
                private = [net.total_delta(s)[0] for s in steps]
                common = [net.total_delta(s)[1] for s in steps]
            profiles[f"{arch}_{count}_private"] = private
            profiles[f"{arch}_{count}_common"] = common
            ax.plot(
                times,
                common,
                color=COLORS[arch],
                lw=1.4,
                ls=style,
                label=f"{LABELS[arch]}, {count:,} steps",
            )
        ax.set_title(
            f"{LABELS[arch]}: at-the-money delta through time\n"
            "10-asset call, time-varying volatility",
            fontsize=10,
            loc="left",
        )
        ax.set_xlabel("Time (years)")
        ax.legend(frameon=False, fontsize=8)
    result["time_profiles"] = profiles

    ax = time_axes[2]
    sigma = 0.20 + 0.05 * np.sin(2 * np.pi * np.array(times))
    ax.plot(times, sigma, color="black", lw=1.2)
    ax.set_title("Volatility path the control must track", fontsize=10, loc="left")
    ax.set_xlabel("Time (years)")
    args.figures.mkdir(parents=True, exist_ok=True)
    for fig, name in figures:
        for ax in fig.axes:
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(args.figures / name, dpi=160)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"delta_surfaces": surfaces}, indent=1))


if __name__ == "__main__":
    main()
