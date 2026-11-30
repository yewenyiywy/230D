"""Dynamic delta hedging, settlement-basis estimation and XSP scaling."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from derivkit.adapters import OptionMetricsAdapter
from derivkit.backtest import ATTRIBUTION, Settings, run
from derivkit.calibrate.svi import SVI
from derivkit.cli import main
from derivkit.config import load_pair
from derivkit.core.payoffs import Digital, Range
from derivkit.evaluate import estimate_basis, matched_settlements
from derivkit.hedge.delta import SmileModel, simulate
from derivkit.price.smile_digital import svi_digital
from tests import synthetic

ROOT = Path(__file__).parents[1]
FIX = Path(__file__).parent / "fixtures"
SPX = ROOT / "configs/pairs/spx_daily_digitals.yaml"


def flat(sigma: float, t: float) -> SVI:
    return SVI(a=sigma**2 * t, b=1e-12, rho=0.0, m=0.0, s=0.1, t=t)


# ----------------------------------------------------------------------------- delta


def test_flat_smile_delta_matches_black_digital_delta():
    t, sigma, f, k = 30 / 365, 0.2, 100.0, 102.0
    model = SmileModel.from_state(flat(sigma, t), df=1.0, t=t)
    for tau in (t, t / 4, 1 / 365):
        d2 = (math.log(f / k) - 0.5 * sigma**2 * tau) / (sigma * math.sqrt(tau))
        analytic = norm.pdf(d2) / (f * sigma * math.sqrt(tau))
        assert model.delta(Digital(k), f, tau) == pytest.approx(analytic, rel=1e-5)


def test_skewed_delta_is_sticky_moneyness(skewed_svi: SVI):
    from tests.conftest import DF, FORWARD

    model = SmileModel.from_state(skewed_svi, DF, skewed_svi.t)
    h = 0.01
    for k in (7380.0, 7400.0, 7425.0):
        fd = (
            svi_digital(k, FORWARD + h, skewed_svi, DF)
            - svi_digital(k, FORWARD - h, skewed_svi, DF)
        ) / (2 * h)
        assert model.delta(Digital(k), FORWARD, skewed_svi.t) == pytest.approx(float(fd), rel=1e-4)
        # Value at entry equals the smile-consistent digital.
        assert model.value(Digital(k), FORWARD, skewed_svi.t) == pytest.approx(
            float(svi_digital(k, FORWARD, skewed_svi, DF)), abs=1e-12
        )


def test_delta_hedging_removes_most_of_the_variance():
    """Monte Carlo under the pricing measure: hedged P&L is centred and far less volatile."""
    t, sigma, f0, k, steps, paths = 30 / 365, 0.2, 100.0, 100.0, 120, 1500
    model = SmileModel.from_state(flat(sigma, t), df=1.0, t=t)
    payoff = Digital(k)
    v0 = model.value(payoff, f0, t)
    rng = np.random.default_rng(1)
    dt = t / steps
    taus = t - dt * np.arange(steps)
    unhedged, hedged = [], []
    for _ in range(paths):
        z = rng.standard_normal(steps)
        logf = math.log(f0) + np.cumsum(-0.5 * sigma**2 * dt + sigma * math.sqrt(dt) * z)
        fwd = np.concatenate([[f0], np.exp(logf[:-1])])
        s_t = float(np.exp(logf[-1]))
        x_t = float(s_t > k)
        res = simulate(model, payoff, 1.0, taus, fwd, s_t)
        unhedged.append(x_t - v0)
        hedged.append(x_t - v0 + res.hedge_pnl_to_target)
    hedged_arr = np.array(hedged)
    assert abs(hedged_arr.mean()) < 3 * hedged_arr.std() / math.sqrt(paths)
    assert hedged_arr.std() < 0.35 * np.std(unhedged)


def test_trading_cost_and_basis_bookkeeping():
    model = SmileModel.from_state(flat(0.2, 0.1), df=1.0, t=0.1)
    taus, fwd = np.array([0.1, 0.05, 0.01]), np.array([100.0, 101.0, 99.0])
    res = simulate(model, Range(95.0, 105.0), -2.0, taus, fwd, 100.0, cost_per_unit=0.5)
    positions = [
        2.0 * model.delta(Range(95.0, 105.0), f, tau) for tau, f in zip(taus, fwd, strict=True)
    ]
    traded = abs(positions[0]) + abs(positions[1] - positions[0]) + abs(positions[2] - positions[1])
    assert res.trading_cost == pytest.approx(0.5 * traded)
    assert res.final_position == pytest.approx(positions[-1])
    assert res.hedge_pnl(100.0, 103.0) - res.hedge_pnl_to_target == pytest.approx(3 * positions[-1])
    with pytest.raises(ValueError):
        simulate(model, Digital(100.0), 1.0, np.array([0.1, 0.2]), np.array([1.0, 1.0]), 1.0)


def _underlyings(market: synthetic.Market, n: int = 10) -> pd.DataFrame:
    """Forward observations between each decision and expiry, drifting to the settlement."""
    rows = []
    tgt = market.instruments[market.instruments["venue"] == "kalshi"]
    settle = market.settlements.set_index("instrument_id")["underlying_settlement_price"]
    for expiry, grp in tgt.groupby("expiry_utc"):
        s_t = float(settle[grp["instrument_id"].iloc[0]])
        start = expiry - pd.Timedelta(days=1)
        f0 = float(grp["strike"].iloc[len(grp) // 2] + 0.0001)
        for i in range(1, n + 1):
            ts = start + (expiry - start) * i / (n + 1)
            rows.append(
                {
                    "ts_utc": ts,
                    "underlying_id": "SPX",
                    "spot": np.nan,
                    "forward": f0 + (s_t - f0) * i / (n + 1),
                    "index_value": np.nan,
                    "source": "synthetic",
                }
            )
    return pd.DataFrame(rows)


def test_engine_delta_mode():
    m = synthetic.build()
    settings = Settings.from_config(load_pair(SPX), hedge_mode="delta")
    assert settings.allowed_tiers == frozenset({2})
    res = run(m.instruments, m.quotes, m.settlements, settings, underlyings=_underlyings(m))
    t = res.settled
    assert set(t["instrument_id"]) == set(m.cheap)
    assert (t["tier"] == 2).all() and (t["hedge_mode"] == "delta").all()
    assert (t["hedge"] == "delta, 11 rebalances").all()
    np.testing.assert_allclose(t[ATTRIBUTION].sum(axis=1), t["pnl"], atol=1e-12)
    assert (t["hedge_spread"] < 0).all()  # paid to trade the forward


def test_basis_allowance_blocks_trades_it_cannot_cover():
    m = synthetic.build()
    base = Settings.from_config(load_pair(SPX))
    assert not run(m.instruments, m.quotes, m.settlements, base).trades.empty
    wide = Settings.from_config(load_pair(SPX), basis_price=2.0)  # 2 points on a 5-point spread
    res = run(m.instruments, m.quotes, m.settlements, wide)
    assert res.trades.empty


def test_cli_delta_mode(tmp_path: Path):
    m = synthetic.build()
    data = tmp_path / "data"
    data.mkdir()
    m.instruments.to_csv(data / "instruments.csv", index=False)
    m.quotes.to_csv(data / "quotes.csv", index=False)
    m.settlements.to_csv(data / "settlements.csv", index=False)
    _underlyings(m).to_csv(data / "underlyings.csv", index=False)
    out = tmp_path / "out"
    assert (
        main(["backtest", str(SPX), "--data", str(data), "--out", str(out), "--hedge", "delta"])
        == 0
    )
    report = json.loads((out / "summary_development_delta.json").read_text())
    assert report["hedge_mode"] == "delta"


# ----------------------------------------------------------------------------- basis


def _basis_tables(diffs: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    inst, settles = [], []
    for i, d in enumerate(diffs):
        expiry = pd.Timestamp("2026-10-01T08:00Z") + pd.Timedelta(days=i)
        s = 90000.0 + 100 * i
        for venue, iid, price in (
            ("kalshi", f"kalshi:KXBTCD-{i}-T{s:.2f}", s + d),
            ("deribit", f"deribit:BTC-{i}-C", s),
        ):
            inst.append(
                {
                    "instrument_id": iid,
                    "venue": venue,
                    "expiry_utc": expiry,
                    "underlying_id": "BTC",
                }
            )
            settles.append(
                {
                    "instrument_id": iid,
                    "settlement_value": 1.0,
                    "underlying_settlement_price": price,
                    "source": "test",
                }
            )
    return pd.DataFrame(settles), pd.DataFrame(inst)


def test_estimate_basis_uses_only_earlier_expiries():
    diffs = [float(x) for x in range(-10, 10)]  # |diff| = 10, 9, ..., 0, ..., 9
    settles, inst = _basis_tables(diffs)
    m = matched_settlements(settles, inst, "kalshi", "deribit")
    assert len(m) == 20
    est = estimate_basis(settles, inst, "kalshi", "deribit")
    assert est.n_expiries == 20 and est.max == 10.0
    assert est.value == pytest.approx(np.quantile(np.abs(diffs), 0.95))
    cutoff = pd.Timestamp("2026-10-11T08:00Z")
    early = estimate_basis(settles, inst, "kalshi", "deribit", before=cutoff)
    assert early.n_expiries == 10 and early.max == 10.0
    with pytest.raises(ValueError, match="only 3"):
        estimate_basis(settles, inst, "kalshi", "deribit", before=cutoff - pd.Timedelta(days=7))


# ----------------------------------------------------------------------------- XSP


def test_xsp_strikes_are_scaled_to_spx_points():
    t = OptionMetricsAdapter().normalize({"opprcd": str(FIX / "opprcd.csv")})
    inst = t.instruments.set_index("instrument_id")
    xsp = inst.loc["om:XSP:9101"]
    assert xsp["strike"] == 7400.0 and xsp["multiplier"] == 10.0
    assert xsp["underlying_id"] == "SPX"
    spxw = inst.loc["om:SPXW:9001"]
    # Same strike in S&P points; one XSP contract carries a tenth of the exposure.
    assert spxw["strike"] == xsp["strike"] and spxw["multiplier"] == 10 * xsp["multiplier"]
