"""Zhou's GBM benchmarks and a time-conditioned Deep BSDE experiment.

The fitted processes are discounted throughout. The only training target is the
simulated terminal payoff. The network approximates the Brownian-integrand process
in the martingale representation of the price.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from torch import nn

from research.kan import kan_features


@dataclass(frozen=True)
class Case:
    dimension: int
    correlation: float
    segments: int
    term_volatility: bool = False

    def variance(self, time):
        """Integrated squared volatility, using Zhou's sinusoid for the 100D case."""
        if not self.term_volatility:
            return 0.04 * time
        return (
            0.04125 * time
            + 0.02 * (1 - np.cos(2 * np.pi * time)) / (2 * np.pi)
            - 0.00125 * np.sin(4 * np.pi * time) / (4 * np.pi)
        )


CASES = {1: Case(1, 0.0, 40), 10: Case(10, 0.3, 50), 100: Case(100, 0.2, 50, True)}
RATE = 0.05
DISCOUNT = math.exp(-RATE)


def payoff(basket, binary):
    return (basket > 100) if binary else (basket - 100).clip(min=0)


def analytic_1d(binary):
    d2 = (RATE - 0.04 / 2) / 0.2
    return float(DISCOUNT * ndtr(d2) if binary else 100 * (ndtr(d2 + 0.2) - DISCOUNT * ndtr(d2)))


def monte_carlo(case, binary, pairs, seed):
    """Exact terminal sampling. The confidence interval uses independent antithetic pairs."""
    rng = np.random.default_rng(seed)
    variance = case.variance(1)
    total, squares = 0.0, 0.0
    for start in range(0, pairs, 10_000):
        n = min(10_000, pairs - start)
        common = rng.standard_normal((n, 1))
        private = rng.standard_normal((n, case.dimension))
        scaled = math.sqrt(variance) * (
            math.sqrt(case.correlation) * common + math.sqrt(1 - case.correlation) * private
        )
        center = RATE - variance / 2
        upper = 100 * np.exp(center + scaled).mean(axis=1)
        lower = 100 * np.exp(center - scaled).mean(axis=1)
        values = DISCOUNT / 2 * (payoff(upper, binary).astype(float) + payoff(lower, binary))
        total += values.sum()
        squares += np.dot(values, values)
    mean = total / pairs
    se = math.sqrt(max(0.0, squares / pairs - mean**2) / (pairs - 1))
    return float(mean), se


class Integrand(nn.Module):
    """Shared time-conditioned network, with permutation symmetry across assets.

    The common shock gets one control and each asset gets an idiosyncratic control.
    A symmetric architecture encodes the exchangeability of these equal-weight cases.
    ``arch`` picks the feature network: the default MLP (width 32) or a KAN of width 10,
    which has about the same number of parameters (1,190 against 1,184).
    """

    def __init__(self, case, binary, arch="mlp"):
        super().__init__()
        self.dimension = case.dimension
        if arch == "mlp":
            width = 32
            self.features = nn.Sequential(
                nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
            )
        elif arch == "kan":
            width = 10
            self.features = kan_features(3, width)
        else:
            raise ValueError(f"unknown architecture {arch!r}")
        self.private = nn.Linear(width, 1)
        self.common = nn.Linear(width, 1)
        self.price = nn.Parameter(torch.tensor(0.0))
        self.scale = 1.0 if binary else 10.0
        self.register_buffer("clock", torch.linspace(0, 1, case.segments + 1))
        v = case.variance(np.linspace(0, 1, case.segments + 1))
        self.register_buffer("std", torch.tensor(np.sqrt(np.diff(v)), dtype=torch.float32))
        self.register_buffer(
            "drift", torch.tensor(RATE / case.segments - np.diff(v) / 2, dtype=torch.float32)
        )
        self.case = case

    def total_delta(self, step=0, log_price=0.0):
        """Sum of the per-asset deltas at a time step, with every asset at 100 * exp(log_price).

        Over one step the discounted price moves by the sum over assets of
        exp(-r t) * delta_i * S_i * std * (sqrt(rho) * common + sqrt(1 - rho) * private_i).
        Matching this to the learned controls gives one estimate from the private controls
        and, when rho > 0, a second from the common control.
        """
        state = torch.full((1, 1, self.dimension), float(log_price), device=self.std.device)
        clock = torch.full_like(state, float(self.clock[step]))
        features = self.features(torch.stack((state, state, clock), dim=-1))
        growth = math.exp(RATE * float(self.clock[step]))
        spot = 100 * math.exp(log_price)
        unit = self.scale * growth / (math.sqrt(self.case.segments) * spot * float(self.std[step]))
        rho = self.case.correlation
        private = self.private(features).squeeze(-1) / self.dimension
        from_private = unit * float(private.sum()) / math.sqrt(1 - rho)
        from_common = None
        if rho > 0:
            from_common = unit * float(self.common(features.mean(dim=2))) / math.sqrt(rho)
        return from_private, from_common

    def initial_delta(self):
        return self.total_delta(0)

    def batch(self, count, generator, binary):
        segments = self.case.segments
        innovations = torch.randn(
            count, segments, 1 + self.dimension, generator=generator, device=self.std.device
        )
        common, private = innovations[:, :, :1], innovations[:, :, 1:]
        correlated = (
            math.sqrt(self.case.correlation) * common
            + math.sqrt(1 - self.case.correlation) * private
        )
        increments = self.drift[None, :, None] + self.std[None, :, None] * correlated
        log_prices = torch.cat(
            (torch.zeros_like(increments[:, :1]), increments.cumsum(dim=1)), dim=1
        )
        basket = 100 * log_prices[:, -1].exp().mean(dim=-1)
        target = DISCOUNT * payoff(basket, binary).to(torch.float32) / self.scale
        state = log_prices[:, :-1]
        mean = state.mean(dim=-1, keepdim=True).expand_as(state)
        clock = self.clock[:-1][None, :, None].expand_as(state)
        features = self.features(torch.stack((state, mean, clock), dim=-1))
        private_control = self.private(features).squeeze(-1) / self.dimension
        common_control = self.common(features.mean(dim=2)).squeeze(-1)
        if self.case.correlation == 0:
            common_control = torch.zeros_like(common_control)
        stochastic_integral = (
            common_control * common.squeeze(-1) + (private_control * private).sum(dim=-1)
        ).sum(dim=-1) / math.sqrt(segments)
        return target, stochastic_integral


def fit(
    case,
    binary,
    steps,
    batch_size,
    validation_paths,
    seed,
    arch="mlp",
    with_delta=False,
    device="cpu",
    return_net=False,
):
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 100)
    validation_generator = torch.Generator(device=device).manual_seed(seed + 1000)
    net = Integrand(case, binary, arch).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0003)
    start = time.perf_counter()
    with torch.no_grad():
        initial_target, _ = net.batch(batch_size, generator, binary)
        net.price.copy_(initial_target.mean())
    net.train()
    for _ in range(steps):
        optimizer.zero_grad()
        target, integral = net.batch(batch_size, generator, binary)
        loss = (net.price + integral - target).square().mean()
        loss.backward()
        optimizer.step()
        scheduler.step()
    elapsed = time.perf_counter() - start
    net.eval()
    with torch.no_grad():
        held_out = []
        raw = []
        for first in range(0, validation_paths, batch_size):
            target, integral = net.batch(
                min(batch_size, validation_paths - first), validation_generator, binary
            )
            raw.append(target * net.scale)
            held_out.append((target - integral) * net.scale)
        raw = torch.cat(raw).double().cpu()
        held_out = torch.cat(held_out).double().cpu()
        price = float(net.price) * net.scale
        extra = {}
        if with_delta:
            from_private, from_common = net.initial_delta()
            extra = {"delta_private": from_private, "delta_common": from_common}
        if return_net:
            extra["net"] = net
        return {
            **extra,
            "learned_price": price,
            "held_out_control_variate_price": float(held_out.mean()),
            "held_out_control_variate_se": float(held_out.std() / math.sqrt(validation_paths)),
            "held_out_unhedged_se": float(raw.std() / math.sqrt(validation_paths)),
            "held_out_terminal_rmse": float((held_out - price).square().mean().sqrt()),
            "fit_seconds": elapsed,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("empirical_results/synthetic.json"))
    parser.add_argument("--dimensions", type=int, nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--validation-paths", type=int, default=4096)
    parser.add_argument("--pairs", type=int, default=500_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[230, 231, 232])
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for dim in args.dimensions:
        for binary in (False, True):
            start = time.perf_counter()
            mc, se = monte_carlo(CASES[dim], binary, args.pairs, 514 + dim)
            mc_seconds = time.perf_counter() - start
            reference = analytic_1d(binary) if dim == 1 else mc
            for seed in args.seeds:
                fit_result = fit(
                    CASES[dim], binary, args.steps, args.batch_size, args.validation_paths, seed
                )
                rows.append(
                    {
                        "dimension": dim,
                        "payoff": "binary" if binary else "call",
                        "seed": seed,
                        "monte_carlo": mc,
                        "monte_carlo_se": se,
                        "monte_carlo_seconds": mc_seconds,
                        "reference": reference,
                        "abs_error": abs(fit_result["learned_price"] - reference),
                        **fit_result,
                    }
                )
                print(json.dumps(rows[-1]), flush=True)
                args.out.write_text(
                    json.dumps(
                        {
                            "run": {
                                key: value for key, value in vars(args).items() if key != "out"
                            },
                            "results": rows,
                        },
                        indent=2,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
