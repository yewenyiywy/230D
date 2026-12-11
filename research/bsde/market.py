"""Correlated Black–Scholes basket: simulation, closed forms, Monte Carlo and nested MC.

Asset i follows dS_i / S_i = r dt + sigma_i dW_i. Correlation comes from one market factor,
dW_i = beta_i dB + sqrt(1 - beta_i^2) dB_i, so rho_ij = beta_i beta_j. The homogeneous
case (all sigma_i = sigma, all beta_i = sqrt(rho)) is the equicorrelated basket of the
proposal. The state is the log return x_i = log(S_i / S0).

The geometric-average basket is lognormal in every case, so its call has a closed-form
value and delta at every (t, x). The arithmetic basket has no closed form; its standard
closed-form approximation is Levy's lognormal moment matching.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import ndtr


@dataclass(frozen=True)
class Basket:
    dimension: int
    payoff: str = "arithmetic"  # or "geometric"
    spot: float = 100.0
    strike: float = 100.0
    rate: float = 0.05
    sigma: float = 0.2
    rho: float = 0.3
    maturity: float = 1.0
    steps: int = 20
    sigmas: tuple[float, ...] | None = None  # per-asset volatilities (heterogeneous case)
    betas: tuple[float, ...] | None = None  # per-asset factor loadings (heterogeneous case)

    @classmethod
    def heterogeneous(
        cls, dimension, payoff="arithmetic", vol_range=(0.1, 0.6), beta_range=(0.2, 0.9), **kwargs
    ):
        """Dispersed volatilities and factor loadings, interleaved so neither is sorted."""
        vols = np.linspace(*vol_range, dimension)
        betas = np.linspace(*beta_range, dimension)
        order = np.argsort(np.arange(dimension) * 7 % dimension) if dimension > 1 else [0]
        return cls(
            dimension,
            payoff,
            sigmas=tuple(float(v) for v in vols),
            betas=tuple(float(b) for b in betas[order]),
            **kwargs,
        )

    # ---- parameters -----------------------------------------------------------------------

    @property
    def dt(self) -> float:
        return self.maturity / self.steps

    @property
    def vol(self) -> np.ndarray:
        if self.sigmas is not None:
            return np.asarray(self.sigmas, dtype=float)
        return np.full(self.dimension, self.sigma)

    @property
    def beta(self) -> np.ndarray:
        if self.dimension == 1:
            return np.zeros(1)
        if self.betas is not None:
            return np.asarray(self.betas, dtype=float)
        return np.full(self.dimension, math.sqrt(self.rho))

    @property
    def drift(self) -> np.ndarray:
        """Per-step drift of each log return."""
        return (self.rate - self.vol**2 / 2) * self.dt

    def correlation(self) -> np.ndarray:
        b = self.beta
        c = np.outer(b, b)
        np.fill_diagonal(c, 1.0)
        return c

    def shocks(self, common, private):
        """Correlated unit shocks from one common and d private standard normals."""
        beta = self.beta
        if torch.is_tensor(common):
            beta = torch.as_tensor(beta, dtype=common.dtype)
            return beta * common + torch.sqrt(1 - beta**2) * private
        return beta * common + np.sqrt(1 - beta**2) * private

    # ---- payoff -----------------------------------------------------------------------------

    def basket_level(self, x):
        """Basket level from log returns; works on numpy arrays and torch tensors."""
        if torch.is_tensor(x):
            inner = x.mean(-1).exp() if self.payoff == "geometric" else x.exp().mean(-1)
        else:
            inner = np.exp(x.mean(-1)) if self.payoff == "geometric" else np.exp(x).mean(-1)
        return self.spot * inner

    def payoff_value(self, x):
        level = self.basket_level(x)
        if torch.is_tensor(level):
            return torch.clamp(level - self.strike, min=0.0)
        return np.maximum(level - self.strike, 0.0)

    def basket_gradient(self, xt, level):
        """d(basket at T) / d(log return at T) per asset, used by pathwise deltas."""
        d = self.dimension
        if self.payoff == "geometric":
            return level[..., None] / d * np.ones(d)
        return np.exp(xt) * self.spot / d

    # ---- simulation ---------------------------------------------------------------------------

    def paths_torch(self, count, generator):
        """Log-return paths on the time grid, shape (count, steps + 1, d), x_0 = 0."""
        d, n = self.dimension, self.steps
        common = torch.randn(count, n, 1, generator=generator)
        private = torch.randn(count, n, d, generator=generator)
        drift = torch.as_tensor(self.drift, dtype=torch.float32)
        scale = torch.as_tensor(self.vol * math.sqrt(self.dt), dtype=torch.float32)
        increments = drift + scale * self.shocks(common, private)
        zero = torch.zeros(count, 1, d)
        return torch.cat((zero, increments.cumsum(dim=1)), dim=1)

    def paths_numpy(self, count, rng):
        d, n = self.dimension, self.steps
        common = rng.standard_normal((count, n, 1))
        private = rng.standard_normal((count, n, d))
        increments = self.drift + self.vol * math.sqrt(self.dt) * self.shocks(common, private)
        return np.concatenate((np.zeros((count, 1, d)), increments.cumsum(axis=1)), axis=1)

    # ---- exact geometric-basket value and delta ---------------------------------------------

    def geometric_exact(self, x, tau):
        """Value and per-asset delta dV/dS_i of the geometric basket call at state x."""
        x = np.asarray(x, dtype=float)
        tau = np.asarray(tau, dtype=float)
        d, vol = self.dimension, self.vol
        cov = self.correlation() * np.outer(vol, vol)
        var_rate = cov.sum() / d**2  # variance per unit time of mean log return
        drift_rate = float(np.mean(self.rate - vol**2 / 2))
        g = self.spot * np.exp(x.mean(-1))
        forward = g * np.exp((drift_rate + var_rate / 2) * tau)
        sd = np.sqrt(var_rate * tau)
        d1 = (np.log(forward / self.strike) + sd**2 / 2) / sd
        d2 = d1 - sd
        disc = np.exp(-self.rate * tau)
        value = disc * (forward * ndtr(d1) - self.strike * ndtr(d2))
        dv_dg = disc * forward / g * ndtr(d1)
        spots = self.spot * np.exp(x)
        delta = (dv_dg * g)[..., None] / (d * spots)
        return value, delta

    # ---- Levy moment matching for the arithmetic basket ------------------------------------

    def moment_matched(self, x, tau, chunk=2_000):
        """Levy (1992) lognormal moment-matching value and per-asset delta, arithmetic basket.

        The basket's first two risk-neutral moments are matched to a lognormal and priced
        with Black's formula; delta is the exact derivative of that approximation.
        """
        x = np.atleast_2d(np.asarray(x, dtype=float))
        tau = np.atleast_1d(np.asarray(tau, dtype=float))
        d = self.dimension
        vol = torch.as_tensor(self.vol, dtype=torch.float64)
        cov = torch.as_tensor(self.correlation(), dtype=torch.float64) * torch.outer(vol, vol)
        normal = torch.distributions.Normal(0.0, 1.0)
        values, deltas = [], []
        for start in range(0, len(tau), chunk):
            xs = torch.as_tensor(x[start : start + chunk]).clone().requires_grad_(True)
            t = torch.as_tensor(tau[start : start + chunk])
            spots = self.spot * xs.exp()
            growth = torch.exp(self.rate * t)
            m1 = spots.sum(-1) / d * growth
            kernel = torch.exp(cov[None] * t[:, None, None])
            m2 = torch.einsum("ni,nij,nj->n", spots, kernel, spots) / d**2 * growth**2
            var = torch.log(m2 / m1**2)
            sd = var.sqrt()
            d1 = (torch.log(m1 / self.strike) + var / 2) / sd
            value = torch.exp(-self.rate * t) * (
                m1 * normal.cdf(d1) - self.strike * normal.cdf(d1 - sd)
            )
            (grad,) = torch.autograd.grad(value.sum(), xs)
            values.append(value.detach().numpy())
            deltas.append((grad / spots).detach().numpy())
        return np.concatenate(values), np.concatenate(deltas)

    # ---- plain Monte Carlo at t = 0 ------------------------------------------------------------

    def monte_carlo(self, pairs, seed, chunk=20_000):
        """Antithetic terminal-sampling MC price and pathwise delta (mean over assets)."""
        rng = np.random.default_rng(seed)
        d, t = self.dimension, self.maturity
        disc = math.exp(-self.rate * t)
        center = (self.rate - self.vol**2 / 2) * t
        scale = self.vol * math.sqrt(t)
        price_values, delta_values, delta_vectors = [], [], []
        for start in range(0, pairs, chunk):
            n = min(chunk, pairs - start)
            z = self.shocks(rng.standard_normal((n, 1)), rng.standard_normal((n, d)))
            p_sum, dl_sum = 0.0, 0.0
            for sign in (1.0, -1.0):
                x = center + sign * scale * z
                level = self.basket_level(x)
                itm = level > self.strike
                p_sum = p_sum + disc * np.maximum(level - self.strike, 0.0)
                dl_sum = dl_sum + disc * itm[:, None] * self.basket_gradient(x, level) / self.spot
            price_values.append(p_sum / 2)
            delta_values.append((dl_sum / 2).mean(-1))
            delta_vectors.append((dl_sum / 2).sum(0))
        price_values = np.concatenate(price_values)
        delta_values = np.concatenate(delta_values)
        se = lambda v: float(v.std(ddof=1) / math.sqrt(len(v)))  # noqa: E731
        return {
            "price": float(price_values.mean()),
            "price_se": se(price_values),
            "delta": float(delta_values.mean()),
            "delta_se": se(delta_values),
            "delta_vector": (np.sum(delta_vectors, axis=0) / pairs).tolist(),
        }

    # ---- nested Monte Carlo at many future nodes -----------------------------------------------

    def nested_monte_carlo(self, x, tau, inner, seed, stepped=False, chunk_nodes=None):
        """Value and per-asset delta at each node (x, tau) from `inner` fresh inner paths.

        Antithetic, with the pathwise delta estimator. With stepped=False the terminal state
        is drawn in one exact step, the cheapest nested scheme and only available because
        this model has a closed-form transition and the payoff is terminal. With stepped=True
        each inner path is simulated over the remaining grid steps, as a path-dependent payoff
        or a model without a closed-form transition requires; the terminal distribution is
        the same, only the cost differs.
        """
        rng = np.random.default_rng(seed)
        x = np.asarray(x, dtype=float)
        tau = np.asarray(tau, dtype=float)
        nodes, d = x.shape
        half = max(1, inner // 2)
        if chunk_nodes is None:
            chunk_nodes = max(1, 4_000_000 // (half * (d + 1)))
        rate_drift = self.rate - self.vol**2 / 2
        values = np.empty(nodes)
        deltas = np.empty((nodes, d))
        for start in range(0, nodes, chunk_nodes):
            sl = slice(start, min(nodes, start + chunk_nodes))
            xs, ts = x[sl], tau[sl]
            n = xs.shape[0]
            if stepped:
                remaining = np.rint(ts / self.dt).astype(int)
                z = np.zeros((n, half, d))
                for step in range(int(remaining.max())):
                    active = np.flatnonzero(remaining > step)
                    z[active] += self.shocks(
                        rng.standard_normal((len(active), half, 1)),
                        rng.standard_normal((len(active), half, d)),
                    )
                z /= np.sqrt(np.maximum(remaining, 1))[:, None, None]
            else:
                z = self.shocks(
                    rng.standard_normal((n, half, 1)), rng.standard_normal((n, half, d))
                )
            center = rate_drift * ts[:, None, None]
            scale = self.vol * np.sqrt(ts)[:, None, None]
            disc = np.exp(-self.rate * ts)
            spots = self.spot * np.exp(xs)
            v_sum = np.zeros(n)
            d_sum = np.zeros((n, d))
            for sign in (1.0, -1.0):
                xt = xs[:, None, :] + center + sign * scale * z
                level = self.basket_level(xt)
                itm = level > self.strike
                v_sum += np.maximum(level - self.strike, 0.0).mean(1)
                d_sum += (itm[..., None] * self.basket_gradient(xt, level)).mean(1) / spots
            values[sl] = disc * v_sum / 2
            deltas[sl] = disc[:, None] * d_sum / 2
        return values, deltas
