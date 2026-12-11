"""Deep BSDE for a "best-performing coin of the week" prediction market.

The contract has one $1 outcome per coin; outcome j pays 1 if coin j has the highest return
over the week. Prices are probabilities under the pricing measure, so with zero rates each
outcome price p_j(t, x) is a martingale. Coins follow correlated geometric Brownian motion
with zero drift in price, and the state is each coin's log return since the week's open.

A market maker who quotes all outcomes needs the eight prices and their sensitivities to
each coin at every hour of the week. The hedge of outcome j in coin i is the dollar delta
D_ji = dp_j / dx_i, the notional of coin i to hold per $1 contract, because

    dp_j = sum_i D_ji dS_i / S_i.

Neither the price nor the delta has a closed form. The payoff is an indicator of an argmax,
so the pathwise Monte Carlo delta is zero almost surely and Monte Carlo must use a
likelihood-ratio or finite-difference estimator. Conditional Monte Carlo smooths the
indicator by integrating the winner's own Gaussian shock analytically; it needs the
Gaussian conditional law and serves here as the reference.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
from scipy.special import ndtr
from torch.func import functional_call, jacfwd, vmap

from .nets import build, parameter_count

HOURS_YEAR = 365 * 24
SQRT_2PI = math.sqrt(2 * math.pi)


@dataclass(frozen=True)
class RankingMarket:
    names: tuple[str, ...]
    vol: np.ndarray  # annualised volatility per coin
    corr: np.ndarray  # correlation matrix
    steps: int = 168  # hourly rebalancing over one week
    hours: float = 168.0

    @property
    def dimension(self) -> int:
        return len(self.names)

    @property
    def maturity(self) -> float:
        return self.hours / HOURS_YEAR

    @property
    def dt(self) -> float:
        return self.maturity / self.steps

    @property
    def cov_rate(self) -> np.ndarray:
        """Covariance of log returns per year."""
        return self.corr * np.outer(self.vol, self.vol)

    @classmethod
    def from_week(cls, event, shrink=0.75, days=26):
        """Historical volatility and shrunk correlation from hourly Binance closes before the
        week opens (the same estimator as the ranking model of Section 6)."""
        assets = sorted(event["products"], key=lambda a: event["products"][a]["label"])
        start = int(datetime.fromisoformat(event["start"]).timestamp() * 1000)
        first = start - days * 86_400_000
        closes = {
            a: {row[3]: float(row[2]) for row in event["candles"][a] if first <= row[3] < start}
            for a in assets
        }
        common = sorted(set.intersection(*(set(c) for c in closes.values())))
        prices = np.array([[closes[a][t] for a in assets] for t in common])
        gaps = np.diff(common) == 3_600_000
        returns = np.diff(np.log(prices), axis=0)[gaps]
        vol = returns.std(axis=0, ddof=1) * math.sqrt(HOURS_YEAR)
        corr = shrink * np.corrcoef(returns.T) + (1 - shrink) * np.eye(len(assets))
        return cls(tuple(assets), vol, corr)

    @classmethod
    def from_dict(cls, payload):
        return cls(tuple(payload["names"]), np.array(payload["vol"]), np.array(payload["corr"]))

    def to_dict(self):
        return {"names": list(self.names), "vol": self.vol.tolist(), "corr": self.corr.tolist()}

    # ---- simulation ---------------------------------------------------------------------------

    def paths_numpy(self, count, rng, start=None):
        d, n = self.dimension, self.steps
        chol = np.linalg.cholesky(self.cov_rate * self.dt)
        inc = rng.standard_normal((count, n, d)) @ chol.T - self.vol**2 / 2 * self.dt
        x0 = np.zeros((count, 1, d)) if start is None else start
        return np.concatenate((x0, x0 + inc.cumsum(axis=1)), axis=1)

    def paths_torch(self, count, generator):
        d, n = self.dimension, self.steps
        chol = torch.as_tensor(np.linalg.cholesky(self.cov_rate * self.dt), dtype=torch.float32)
        drift = torch.as_tensor(self.vol**2 / 2 * self.dt, dtype=torch.float32)
        inc = torch.randn(count, n, d, generator=generator) @ chol.T - drift
        return torch.cat((torch.zeros(count, 1, d), inc.cumsum(dim=1)), dim=1)

    @staticmethod
    def payoff(x):
        """One-hot winner of terminal log returns (numpy or torch), shape (..., d)."""
        if torch.is_tensor(x):
            return torch.nn.functional.one_hot(x.argmax(-1), x.shape[-1]).to(x.dtype)
        return np.eye(x.shape[-1])[x.argmax(-1)]

    # ---- Monte Carlo ---------------------------------------------------------------------------

    def _chunks(self, nodes, draws, budget=6_000_000):
        return max(1, budget // (draws * self.dimension**2))

    def conditional_mc(self, x, tau, draws, seed):
        """Prices and dollar deltas by conditional Monte Carlo.

        For outcome j the other coins' terminal returns are simulated and coin j's terminal
        return is integrated out from its Gaussian conditional law N(m_j, s_j^2), so
        p_j = E[Phi((m_j - M_j) / s_j)] with M_j the best competitor. The integrand is smooth in
        the state; its pathwise derivative is phi(.) / s_j (e_j - e_{argmax competitor}).
        """
        rng = np.random.default_rng(seed)
        x, tau = np.atleast_2d(x), np.atleast_1d(tau)
        d, cov = self.dimension, self.cov_rate
        half = max(1, draws // 2)
        chol = np.linalg.cholesky(cov)
        # Regression of coin j on the others: m_j = mean_j + b_j . eps_{-j}, s_j^2 per unit time.
        coef, cvar = np.zeros((d, d)), np.zeros(d)
        for j in range(d):
            o = np.delete(np.arange(d), j)
            b = np.linalg.solve(cov[np.ix_(o, o)], cov[o, j])
            coef[j, o] = b
            cvar[j] = cov[j, j] - cov[j, o] @ b
        prices, deltas = np.empty((len(x), d)), np.empty((len(x), d, d))
        step = self._chunks(len(x), 2 * half)
        eye = np.eye(d)
        for s in range(0, len(x), step):
            xs, ts = x[s : s + step], np.maximum(tau[s : s + step], 1e-9)
            n = len(xs)
            z = rng.standard_normal((n, half, d)) @ chol.T
            z = np.concatenate((z, -z), axis=1) * np.sqrt(ts)[:, None, None]
            mean = xs - self.vol**2 / 2 * ts[:, None]  # (n, d)
            terminal = mean[:, None, :] + z  # (n, k, d)
            sd = np.sqrt(cvar[None, :] * ts[:, None])  # (n, d)
            p = np.zeros((n, d))
            dl = np.zeros((n, d, d))
            for j in range(d):
                others = terminal.copy()
                others[..., j] = -np.inf
                best = others.argmax(-1)
                top = np.take_along_axis(others, best[..., None], -1)[..., 0]
                m = mean[:, None, j] + z @ coef[j]
                u = (m - top) / sd[:, None, j]
                p[:, j] = ndtr(u).mean(1)
                dens = np.exp(-(u**2) / 2) / (SQRT_2PI * sd[:, None, j])  # (n, k)
                dl[:, j] = (dens[..., None] * (eye[j] - eye[best])).mean(1)
            prices[s : s + step], deltas[s : s + step] = p, dl
        return prices, deltas

    def likelihood_ratio_mc(self, x, tau, draws, seed):
        """Plain antithetic Monte Carlo prices and likelihood-ratio dollar deltas.

        The terminal log return is x + mean + eps with eps ~ N(0, tau Sigma), so the score of a
        shift in x is Sigma^{-1} eps / tau and D_ji = E[1{j wins} (Sigma^{-1} eps)_i] / tau.
        """
        rng = np.random.default_rng(seed)
        x, tau = np.atleast_2d(x), np.atleast_1d(tau)
        d, cov = self.dimension, self.cov_rate
        half = max(1, draws // 2)
        chol = np.linalg.cholesky(cov)
        inv = np.linalg.inv(cov)
        prices, deltas = np.empty((len(x), d)), np.empty((len(x), d, d))
        step = self._chunks(len(x), 2 * half)
        for s in range(0, len(x), step):
            xs, ts = x[s : s + step], np.maximum(tau[s : s + step], 1e-9)
            z = rng.standard_normal((len(xs), half, d)) @ chol.T
            z = np.concatenate((z, -z), axis=1)  # per unit time
            mean = xs - self.vol**2 / 2 * ts[:, None]
            terminal = mean[:, None] + z * np.sqrt(ts)[:, None, None]
            win = self.payoff(terminal)  # (n, k, d)
            score = (z @ inv) / np.sqrt(ts)[:, None, None]  # Sigma^{-1} eps / tau
            prices[s : s + step] = win.mean(1)
            deltas[s : s + step] = np.einsum("nkj,nki->nji", win, score) / win.shape[1]
        return prices, deltas


class RankingSolver:
    """Price network p(t, x) = softmax(logits) and a hedge network for the dollar deltas.

    Inputs are the time, each coin's return relative to the cross-sectional mean (standardised
    by its weekly volatility) and each coin's standardised gap to its best competitor,
    (x_i - max_{k != i} x_k) / (s sqrt(T - t)). Both are unchanged when every return moves by
    the same amount, as is the ranking. The hedge head outputs a d x d matrix that is
    double-centred: each outcome's deltas sum to zero over coins (a common move does not
    change the ranking) and each coin's deltas sum to zero over outcomes (the prices sum
    to one). With grad=True the hedge is instead the network's own gradient dp/dx, which
    satisfies both identities exactly. The hedge head is scaled by the natural size of a
    digital's delta, 1 / (s sqrt(T - t)), which grows towards expiry.

    Loss as in solver.Solver: the terminal error of the hourly self-financing hedge of every
    outcome (global) plus the one-step martingale consistency of the prices (local).
    """

    def __init__(self, market: RankingMarket, kind, seed, grad=False):
        torch.manual_seed(seed)
        self.market, self.kind, self.seed, self.grad = market, kind, seed, grad
        d = market.dimension
        self.value_net = build(kind, 2 * d + 1, d)
        self.delta_net = None if grad else build(kind, 2 * d + 1, d * d)
        week_vol = market.vol * math.sqrt(market.maturity)
        self.week_vol = torch.as_tensor(week_vol, dtype=torch.float32)
        cov = market.cov_rate
        # Typical volatility of a pairwise gap, to standardise the gap feature.
        pair = np.diag(cov)[:, None] + np.diag(cov)[None] - 2 * cov
        self.gap_vol = float(np.sqrt(pair[~np.eye(d, dtype=bool)].mean()))
        self.fit_seconds = 0.0
        self.history: list[tuple[int, float]] = []

    def modules(self):
        return [m for m in (self.value_net, self.delta_net) if m is not None]

    @property
    def parameters(self):
        return sum(parameter_count(m) for m in self.modules())

    def features(self, t, x):
        m = self.market
        clock = 2 * t / m.maturity - 1
        remaining = torch.clamp(m.maturity - t, min=m.dt / 2)
        centred = (x - x.mean(-1, keepdim=True)) / self.week_vol
        d = m.dimension
        others = x.unsqueeze(-2).expand(*x.shape[:-1], d, d)
        mask = torch.eye(d, dtype=torch.bool)
        best = others.masked_fill(mask, -torch.inf).amax(-1)
        gap = (x - best) / (self.gap_vol * remaining.sqrt()[..., None])
        return torch.cat((clock[..., None], centred, gap.clamp(-4, 4)), dim=-1)

    def prices(self, t, x):
        return torch.softmax(self.value_net(self.features(t, x)), dim=-1)

    def delta_scale(self, t):
        """Natural size of a digital's delta, 1 / (gap volatility * sqrt(T - t))."""
        m = self.market
        return 1 / (self.gap_vol * torch.clamp(m.maturity - t, min=m.dt / 2).sqrt())

    def heads(self, t, x):
        d = self.market.dimension
        if self.grad:
            params = dict(self.value_net.named_parameters())

            def logits(xi, ti):
                f = self.features(ti[None], xi[None])
                return functional_call(self.value_net, params, (f,))[0]

            jac = vmap(jacfwd(logits))(x, t)  # d logits / dx, (n, d, d)
            p = self.prices(t, x)
            # Softmax Jacobian: dp_j = p_j (dl_j - sum_k p_k dl_k).
            mixed = jac - (p[:, :, None] * jac).sum(1, keepdim=True)
            return p, p[:, :, None] * mixed
        f = self.features(t, x)
        p = torch.softmax(self.value_net(f), dim=-1)
        raw = self.delta_net(f).view(-1, d, d)
        raw = raw - raw.mean(-1, keepdim=True)
        raw = raw - raw.mean(-2, keepdim=True)
        return p, raw * self.delta_scale(t)[:, None, None] / d

    def loss(self, paths):
        m = self.market
        count, n1, d = paths.shape
        n = n1 - 1
        t = (torch.arange(n, dtype=torch.float32) * m.dt).expand(count, n).reshape(-1)
        x = paths[:, :-1].reshape(-1, d)
        p, delta = self.heads(t, x)
        p, delta = p.view(count, n, d), delta.view(count, n, d, d)
        simple = paths.exp().diff(dim=1) / paths[:, :-1].exp()  # simple return of each coin
        gains = (delta * simple[:, :, None, :]).sum(-1)  # (count, n, outcomes)
        terminal = m.payoff(paths[:, -1])
        following = torch.cat((p[:, 1:], terminal[:, None]), dim=1)
        local = (following - p - gains).square().sum((1, 2)).mean()
        global_ = (p[:, 0] + gains.sum(1) - terminal).square().sum(-1).mean()
        return local + global_

    def fit(self, iterations=3000, batch=256, lr=2e-3, log_every=0):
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
                print(f"  [{self.kind}] it {i} loss {value:.5f}", flush=True)
        self.fit_seconds = time.perf_counter() - start
        return self

    def evaluate(self, t, x, chunk=20_000):
        """Prices (n, d) and dollar deltas (n, d outcomes, d coins) at numpy nodes."""
        for module in self.modules():
            module.eval()
        prices, deltas = [], []
        for s in range(0, len(t), chunk):
            tt = torch.as_tensor(t[s : s + chunk], dtype=torch.float32)
            xx = torch.as_tensor(x[s : s + chunk], dtype=torch.float32)
            with torch.no_grad():
                p, dl = self.heads(tt, xx)
            prices.append(p.detach().numpy())
            deltas.append(dl.detach().numpy())
        return np.concatenate(prices).astype(float), np.concatenate(deltas).astype(float)
