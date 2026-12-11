"""Deep BSDE solver that learns the value u(t, x) and the hedge delta(t, x) at every state.

Under the pricing measure the discounted value is a martingale whose increments are the
discounted gains of the delta hedge:

    d(e^{-rt} V(t, S_t)) = sum_i delta_i(t, S_t) d(e^{-rt} S_i,t).

Following Han, Jentzen and E (2018), the hedge (the BSDE's Z, here expressed in shares of
each asset) is its own network. A second network gives the value u(t, x). Because the
payoff depends on the assets only through the basket level B, the chain rule says the hedge
lies mostly along the basket gradient, so the delta network outputs a scalar basket delta
a(t, x) and a small per-asset correction r(t, x):

    delta_i(t, x) = a(t, x) dB/dS_i + res_scale r_i(t, x) / d.

This uses only the payoff's form, no pricing formula; with res_scale large it reduces to an
unconstrained d-dimensional head. Both take time, the standardised log returns and the basket's
standardised log-moneyness as inputs. Both are trained on simulated forward paths with two losses:

  * global (Han, Jentzen and E): u(0, x0) plus the summed discounted hedge gains minus the
    discounted payoff. This is exactly the terminal error of the discrete delta hedge, so
    the delta network is trained to minimise hedging error on the rebalancing grid.
  * local (one-step consistency, as in Raissi's FBSNN and Hure, Pham and Warin's DBDP):
    each step's discounted value change minus that step's hedge gain, with the payoff in
    place of u at maturity. This pins down u at every intermediate (t, x).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from .market import Basket
from .nets import build, parameter_count


class Solver:
    def __init__(self, market: Basket, kind: str, seed: int, factored=True, res_scale=0.3):
        torch.manual_seed(seed)
        self.market = market
        self.kind = kind
        d = market.dimension
        self.factored = factored
        self.res_scale = res_scale
        self.value_net = build(kind, d + 2)
        self.delta_net = build(kind, d + 2, d + 1 if factored else d)
        self.scale = 0.1 * market.strike
        self.seed = seed
        self.vol_scale = torch.as_tensor(
            market.vol * math.sqrt(market.maturity), dtype=torch.float32
        )
        # Rough basket volatility, used only to standardise the moneyness feature.
        cov = market.correlation() * np.outer(market.vol, market.vol)
        self.basket_vol = float(np.sqrt(cov.sum()) / d)
        self.fit_seconds = 0.0
        self.history: list[tuple[int, float]] = []

    def modules(self):
        return [self.value_net, self.delta_net]

    # ---- features and evaluation ----------------------------------------------------

    def features(self, t, x):
        """Time, standardised log returns, and the basket's standardised log-moneyness.

        The moneyness feature is the d1-like quantity log(B / K) / (sigma_B sqrt(T - t)); it lets
        either network represent the sharp dependence of delta on moneyness near expiry.
        """
        m = self.market
        clock = 2 * t / m.maturity - 1
        remaining = torch.clamp(m.maturity - t, min=m.dt / 2)
        moneyness = torch.log(m.basket_level(x) / m.strike) / (self.basket_vol * remaining.sqrt())
        return torch.cat(
            (clock[..., None], x / self.vol_scale, moneyness.clamp(-4, 4)[..., None]), dim=-1
        )

    def heads(self, t, x):
        f = self.features(t, x)
        value = self.scale * self.value_net(f)
        out = self.delta_net(f)
        d = self.market.dimension
        if not self.factored:
            return value, out / d
        return value, out[:, :1] * self.basket_gradient(x) + self.res_scale * out[:, 1:] / d

    def basket_gradient(self, x):
        """dB/dS_i at log returns x (the payoff's own sensitivity to each asset)."""
        m = self.market
        if m.payoff == "geometric":
            return m.basket_level(x)[:, None] / (m.dimension * m.spot * x.exp())
        return torch.full_like(x, 1.0 / m.dimension)

    @torch.no_grad()
    def evaluate(self, t, x, chunk=50_000):
        """Value and per-asset delta dV/dS_i (shares) at numpy states x (n, d), times t (n,)."""
        for module in self.modules():
            module.eval()
        values, deltas = [], []
        for start in range(0, len(t), chunk):
            tt = torch.as_tensor(t[start : start + chunk], dtype=torch.float32)
            xx = torch.as_tensor(x[start : start + chunk], dtype=torch.float32)
            v, dl = self.heads(tt, xx)
            values.append(v.numpy())
            deltas.append(dl.numpy())
        return np.concatenate(values).astype(float), np.concatenate(deltas).astype(float)

    # ---- training ------------------------------------------------------------------------

    def loss(self, paths):
        m = self.market
        count, n1, d = paths.shape
        n = n1 - 1
        grid = torch.arange(n1, dtype=torch.float32) * m.dt
        disc = torch.exp(-m.rate * grid)
        t = grid[:-1].expand(count, n).reshape(-1)
        x = paths[:, :-1].reshape(-1, d)
        u, delta = self.heads(t, x)
        u, delta = u.view(count, n), delta.view(count, n, d)
        discounted_spots = m.spot * paths.exp() * disc[None, :, None]
        gains = (delta * discounted_spots.diff(dim=1)).sum(-1)  # discounted hedge P&L per step
        discounted = disc[:-1] * u
        terminal = disc[-1] * m.payoff_value(paths[:, -1])
        following = torch.cat((discounted[:, 1:], terminal[:, None]), dim=1)
        local = (following - discounted - gains).square().sum(1).mean()
        global_ = (discounted[:, 0] + gains.sum(1) - terminal).square().mean()
        return (local + global_) / self.scale**2

    def fit(self, iterations=3000, batch=512, lr=2e-3, log_every=0):
        generator = torch.Generator().manual_seed(self.seed + 7)
        params = [p for module in self.modules() for p in module.parameters()]
        opt = torch.optim.Adam(params, lr=lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=iterations, pct_start=0.1
        )
        for module in self.modules():
            module.train()
        start = time.perf_counter()
        for i in range(iterations):
            paths = self.market.paths_torch(batch, generator)
            opt.zero_grad()
            loss = self.loss(paths)
            loss.backward()
            opt.step()
            sched.step()
            if log_every and (i % log_every == 0 or i == iterations - 1):
                value = float(loss.detach())
                self.history.append((i, value))
                print(
                    f"  [{self.kind} d={self.market.dimension}] it {i} loss {value:.5f}", flush=True
                )
        self.fit_seconds = time.perf_counter() - start
        return self

    @property
    def parameters(self):
        return sum(parameter_count(module) for module in self.modules())

    def price_today(self):
        d = self.market.dimension
        v, delta = self.evaluate(np.zeros(1), np.zeros((1, d)))
        return float(v[0]), delta[0]
