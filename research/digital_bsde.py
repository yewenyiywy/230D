"""Learn a reusable digital price curve from normalized Brownian terminal payoffs."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
from torch import nn
from torch.nn import functional as F


class DigitalBSDE(nn.Module):
    """Monotone price head and state-dependent martingale control."""

    def __init__(self, steps):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(16))
        self.slopes = nn.Parameter(torch.ones(16))
        self.shifts = nn.Parameter(torch.linspace(-1.5, 1.5, 16))
        self.control = nn.Sequential(
            nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.register_buffer("times", torch.arange(steps) / steps)

    def price(self, x):
        logits = (F.softplus(self.slopes) + 0.01) * x[..., None] + self.shifts
        return (self.weights.softmax(dim=0) * logits.sigmoid()).sum(dim=-1)

    def forward(self, start, increments):
        brownian = torch.cat((torch.zeros_like(start[:, None]), increments.cumsum(dim=1)), dim=1)
        state = start[:, None] + brownian
        control = self.control(
            torch.stack((state[:, :-1], self.times.expand_as(increments)), dim=-1)
        )
        return self.price(start) + (control.squeeze(-1) * increments).sum(dim=1), state[:, -1] > 0


def train(steps, iterations, batch_size, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 950)
    net = DigitalBSDE(steps)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations, eta_min=0.0004)
    for _ in range(iterations):
        x = 10 * torch.rand(batch_size, generator=rng) - 5
        increments = torch.randn(batch_size, steps, generator=rng) / math.sqrt(steps)
        optimizer.zero_grad()
        estimate, payoff = net(x, increments)
        (estimate - payoff.float()).square().mean().backward()
        optimizer.step()
        scheduler.step()
    return net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("empirical_results"))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[230, 231, 232])
    args = parser.parse_args()
    torch.set_num_threads(2)
    grid = torch.linspace(-12, 12, 2401)
    exact = ndtr(grid.numpy().astype(float))
    output = pd.DataFrame({"standardized_moneyness": grid.numpy(), "flat_exact": exact})
    runtimes = {}
    for seed in args.seeds:
        start = time.perf_counter()
        fitted = train(args.steps, args.iterations, args.batch_size, seed)
        with torch.no_grad():
            output[f"seed_{seed}"] = fitted.price(grid).numpy()
        runtimes[seed] = time.perf_counter() - start
    output["bsde_price"] = output[[f"seed_{s}" for s in args.seeds]].mean(axis=1)
    core = np.abs(output["standardized_moneyness"]) <= 4
    errors = 100 * (output["bsde_price"] - output["flat_exact"]).abs()
    report = {
        "steps": args.steps,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "seeds": args.seeds,
        "core_mean_abs_error_cents": float(errors[core].mean()),
        "core_max_abs_error_cents": float(errors[core].max()),
        "fit_seconds_by_seed": runtimes,
    }
    args.results.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.results / "digital_bsde_curve.csv", index=False)
    (args.results / "digital_bsde_curve_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
