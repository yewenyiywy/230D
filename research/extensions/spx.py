"""Price Kalshi closing digitals and range contracts using same-expiry SPXW."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from derivkit.calibrate.svi import fit_svi
from derivkit.core.payoffs import Digital, Range
from derivkit.market import SECONDS_PER_YEAR
from derivkit.price.implied_vol import implied_vol
from derivkit.price.smile_digital import svi_digital
from derivkit.replicate import OptionChain, payoff_bounds
from research.collect import canonical_write
from research.empirical import quote_close, sample_metric

HOLDOUT = "2026-11-09"


def calibrate(panel):
    quote = datetime.fromisoformat(panel["quote_utc"])
    expiry = datetime.fromisoformat(panel["expiry"])
    tau = (expiry - quote).total_seconds() / SECONDS_PER_YEAR
    if tau <= 0:
        raise ValueError("nonpositive time remaining")
    spot = panel["source"]["archive_underlying"]
    df = pd.DataFrame(panel["book"])
    df["payoff_type"] = df["right"].map({"C": "call", "P": "put"})
    crossed = (df["ask"] <= 0) | (df["bid"] < 0) | (df["bid"] > df["ask"])
    df = df[~crossed & df["strike"].between(spot * 0.975, spot * 1.025)]
    chain = OptionChain.from_frame(df)
    if chain.put_bid is None or chain.put_ask is None:
        raise ValueError("no puts to infer the forward")
    k = chain.strikes
    c = (chain.call_bid + chain.call_ask) / 2
    p = (chain.put_bid + chain.put_ask) / 2
    parity = k + c - p
    common = np.flatnonzero(np.isfinite(parity) & (chain.call_bid > 0) & (chain.put_bid > 0))
    near = common[np.argsort(np.abs(k[common] - spot))[:11]]
    if len(near) < 5:
        raise ValueError("insufficient paired options for parity")
    forward = float(np.median(parity[near]))
    call = k >= forward
    mid = np.where(call, c, p)
    bid = np.where(call, chain.call_bid, chain.put_bid)
    iv = implied_vol(mid, forward, k, tau, 1.0, call=call)
    idx = np.flatnonzero(np.isfinite(iv) & np.isfinite(bid) & (bid > 0))
    if len(idx) < 5:
        raise ValueError("insufficient OTM mids for implied vol")
    moneyness = np.log(k / forward)
    atm = float(np.median(iv[idx[np.argsort(np.abs(moneyness[idx]))[:5]]]))
    try:
        smile = fit_svi(moneyness[idx], iv[idx], tau)
        points = np.linspace(k[idx[0]], k[idx[-1]], 201)
        digitals = svi_digital(points, forward, smile)
        if np.any(~np.isfinite(digitals)) or np.any(np.diff(digitals) > 1e-6):
            smile = None
    except (RuntimeError, FloatingPointError, ValueError):
        smile = None
    return chain, tau, forward, atm, smile, (float(k[idx[0]]), float(k[idx[-1]]))


def evaluate(panel, item, fitted, curve):
    chain, tau, forward, atm, smile, support = fitted
    contract = item["market"]
    lo = float(contract["floor_strike"])
    hi = float(contract["cap_strike"]) if contract["strike_type"] == "between" else None
    payoff = Digital(lo) if hi is None else Range(lo, hi)
    width = atm * math.sqrt(tau)

    def flat(strike):
        return float(ndtr((math.log(forward / strike) - width**2 / 2) / width))

    fair = flat(lo) if hi is None else flat(lo) - flat(hi)

    def neural_at(strike):
        coordinate = (math.log(forward / strike) - width**2 / 2) / width
        return float(np.interp(coordinate, *curve))

    neural = neural_at(lo) if hi is None else neural_at(lo) - neural_at(hi)
    svi = math.nan
    if smile is not None and support[0] <= lo and (hi if hi is not None else lo) <= support[1]:
        svi = float(svi_digital(lo, forward, smile)) - (
            0 if hi is None else float(svi_digital(hi, forward, smile))
        )
        if not 0 <= svi <= 1:
            svi = math.nan
    band = payoff_bounds(chain, payoff, tick=0.01)
    bid, ask = [quote_close(item["candle"], f"yes_{side}") for side in ("bid", "ask")]
    two_sided = bid is not None and ask is not None and 0 <= bid <= ask <= 1 and ask > 0 and bid < 1
    active = two_sided and bid > 0 and ask < 1
    close = panel["fred_official_close"]
    venue_close = float(contract["expiration_value"].replace(",", ""))
    yes = int(contract["result"] == "yes")
    verdict = close > lo if hi is None else lo <= close <= hi
    rule_time = datetime.fromisoformat(panel["kalshi_candle_cutoff_utc"])
    lag = math.nan
    if item["candle"] is not None:
        published = item["candle"]["end_period_ts"]
        if not 0 <= rule_time.timestamp() - published <= 1800:
            raise ValueError("candle timestamp outside pre-decision window")
        lag = datetime.fromisoformat(panel["quote_utc"]).timestamp() - published
    settlement_match = abs(close - venue_close) < 0.005 and int(verdict) == yes
    return {
        "date": panel["date"],
        "split": "holdout" if panel["date"] >= HOLDOUT else "development",
        "type": "digital" if hi is None else "range",
        "ticker": contract["ticker"],
        "quote_utc": panel["quote_utc"],
        "candle_utc": (
            datetime.fromtimestamp(published, tz=rule_time.tzinfo).isoformat()
            if item["candle"] is not None
            else None
        ),
        "quote_lag_seconds": lag,
        "lower_strike": lo,
        "upper_strike": hi,
        "yes": yes,
        "fred_close": close,
        "kalshi_close": venue_close,
        "settlement_match": settlement_match,
        "forward": forward,
        "atm_iv": atm,
        "hours_to_close": tau * 365 * 24,
        "flat": fair,
        "neural": neural,
        "svi": svi,
        "lower": band.lower.value,
        "upper": band.upper.value,
        "band_width": band.width,
        "bid": bid,
        "ask": ask,
        "mid": (bid + ask) / 2 if active else math.nan,
        "two_sided": active,
        "screen_outside_bounds": bool(
            active and band.width >= 0 and (ask < band.lower.value or bid > band.upper.value)
        ),
    }


def scores(rows):
    comparable = rows[rows["two_sided"] & rows["settlement_match"]]
    result = {
        "days": int(rows["date"].nunique()),
        "markets": len(rows),
        "matched_settlement": int(rows["settlement_match"].sum()),
        "comparable_quotes": len(comparable),
        "comparable_dates": int(comparable["date"].nunique()),
        "indicative_disjoint_quotes": int(comparable["screen_outside_bounds"].sum()),
        "quotes_within_five_minutes": int((comparable["quote_lag_seconds"] <= 300).sum()),
        "median_quote_lag_seconds": float(comparable["quote_lag_seconds"].median())
        if len(comparable)
        else None,
        "median_band_width_cents": float(100 * comparable["band_width"].median())
        if len(comparable)
        else None,
        "models": {},
    }
    for name in ("flat", "svi", "neural"):
        pairs = comparable[comparable[name].notna()]
        result["models"][name] = {
            "mae_cents": sample_metric(pairs, (pairs[name] - pairs["mid"]).abs() * 100),
            "brier": sample_metric(pairs, (pairs[name] - pairs["yes"]) ** 2),
            "kalshi_brier": sample_metric(pairs, (pairs["mid"] - pairs["yes"]) ** 2),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/extensions/spx"))
    parser.add_argument("--out", type=Path, default=Path("empirical_results/extensions"))
    parser.add_argument(
        "--neural-curve", type=Path, default=Path("empirical_results/digital_bsde_curve.csv")
    )
    args = parser.parse_args()
    columns = ["standardized_moneyness", "bsde_price"]
    curve = pd.read_csv(args.neural_curve)[columns].to_numpy(dtype=float).T
    rows, skips = [], {}
    for file in sorted(args.data.glob("20*.json")):
        panel = json.loads(file.read_text())
        try:
            fitted = calibrate(panel)
            rows.extend([evaluate(panel, item, fitted, curve) for item in panel["contracts"]])
        except ValueError as exc:
            skips[panel["date"]] = str(exc)
    if not rows:
        parser.error(f"no matched contracts: {skips}")
    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "spx_prices.csv", index=False)
    summary = {"holdout_start": HOLDOUT, "skipped": skips, "results": {}}
    for (split, product), pool in df.groupby(["split", "type"]):
        summary["results"][f"{split}_{product}"] = scores(pool)
    canonical_write(args.out / "spx_summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
