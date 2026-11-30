"""Dynamic delta hedging of digitals with the underlying forward (futures or perpetuals).

This is the alternative to the static call-spread hedge. At each observation before
expiry the position holds h_i = -q * Delta_i units of the forward, where Delta_i is the
model delta of the target. Between observations the hedge earns h_i (F_{i+1} - F_i);
every change in position pays ``cost_per_unit`` per unit traded.

Delta comes from the entry-time smile held fixed in log-moneyness ("sticky moneyness"):
implied vol at strike K and forward F is sigma(ln(K / F)), whatever the remaining time.
A digital's delta grows like 1 / sqrt(tau) near the strike as expiry approaches, so
discrete rebalancing leaves a large hedging error there. That is the reason the static
spread is the default hedge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from derivkit.calibrate.svi import SVI
from derivkit.core.payoffs import Digital, Payoff, Range

MIN_TAU = 1e-7  # years (about 3 seconds)
_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def _cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / _SQRT2)


def _pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT2PI


@dataclass(frozen=True)
class SmileModel:
    """Entry-time smile, frozen in log-moneyness, for valuing digitals at later (F, tau)."""

    svi: SVI
    df_rate: float  # continuously compounded rate implied by the entry discount factor

    @classmethod
    def from_state(cls, svi: SVI, df: float, t: float) -> SmileModel:
        rate = -math.log(df) / t if t > 0 and df > 0 else 0.0
        return cls(svi, rate)

    def digital_above(self, strike: float, forward: float, tau: float) -> float:
        tau = max(tau, MIN_TAU)
        k = math.log(strike / forward)
        s = self.svi
        x = k - s.m
        root = math.sqrt(x * x + s.s * s.s)
        w = s.a + s.b * (s.rho * x + root)
        if w <= 0:
            return float(forward > strike)
        sigma = math.sqrt(w / s.t)
        dsigma_dk = s.b * (s.rho + x / root) / (2.0 * sigma * s.t)  # d sigma / d ln K
        vol_t = sigma * math.sqrt(tau)
        d1 = (math.log(forward / strike) + 0.5 * vol_t * vol_t) / vol_t
        d2 = d1 - vol_t
        df = math.exp(-self.df_rate * tau)
        vega = df * forward * _pdf(d1) * math.sqrt(tau)
        return df * _cdf(d2) - vega * dsigma_dk / strike

    def value(self, payoff: Payoff, forward: float, tau: float) -> float:
        match payoff:
            case Digital(strike=k, above=True):
                return self.digital_above(k, forward, tau)
            case Digital(strike=k, above=False):
                return math.exp(-self.df_rate * max(tau, 0.0)) - self.digital_above(k, forward, tau)
            case Range(lower=lo, upper=hi):
                df = math.exp(-self.df_rate * max(tau, 0.0))
                up_lo = df if lo is None else self.digital_above(lo, forward, tau)
                up_hi = 0.0 if hi is None else self.digital_above(hi, forward, tau)
                return up_lo - up_hi
        raise TypeError(f"No delta rule for {payoff!r}")

    def delta(self, payoff: Payoff, forward: float, tau: float, rel_bump: float = 1e-6) -> float:
        h = forward * rel_bump
        return (self.value(payoff, forward + h, tau) - self.value(payoff, forward - h, tau)) / (
            2 * h
        )


@dataclass(frozen=True)
class DeltaHedgeResult:
    hedge_pnl_to_target: float  # hedge P&L if the last step settles at the target's price
    final_position: float  # units held into settlement
    trading_cost: float
    n_rebalances: int

    def hedge_pnl(self, last_target: float, last_hedge: float) -> float:
        """Hedge P&L when the hedge instrument settles at ``last_hedge`` instead."""
        return self.hedge_pnl_to_target + self.final_position * (last_hedge - last_target)


def simulate(
    model: SmileModel,
    payoff: Payoff,
    qty: float,
    times_to_expiry: np.ndarray,
    forwards: np.ndarray,
    settle_price: float,
    cost_per_unit: float = 0.0,
) -> DeltaHedgeResult:
    """Delta hedge ``qty`` target contracts along an observed forward path.

    ``times_to_expiry[i]`` and ``forwards[i]`` are the observations from entry (index 0)
    up to the last one before expiry; the hedge is then held into ``settle_price``.
    """
    taus = np.asarray(times_to_expiry, float)
    fwd = np.asarray(forwards, float)
    if taus.size == 0 or taus.size != fwd.size:
        raise ValueError("need at least one observation, with matching times and forwards")
    if np.any(np.diff(taus) >= 0):
        raise ValueError("times_to_expiry must be strictly decreasing")

    marks = np.append(fwd, settle_price)
    position = 0.0
    pnl = cost = 0.0
    for i, (tau, f) in enumerate(zip(taus, fwd, strict=True)):
        target = -qty * model.delta(payoff, float(f), float(tau))
        cost += cost_per_unit * abs(target - position)
        position = target
        pnl += position * (marks[i + 1] - marks[i])
    return DeltaHedgeResult(pnl, position, cost, int(taus.size))
