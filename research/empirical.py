"""Price an independent, date-split panel of Kalshi BTC threshold markets."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from derivkit.adapters.deribit import parse_name
from derivkit.calibrate.svi import SVI, fit_svi
from derivkit.costs.fees import DeribitOptionFee
from derivkit.market import SECONDS_PER_YEAR
from derivkit.price.implied_vol import implied_vol
from derivkit.price.smile_digital import svi_digital
from derivkit.replicate import OptionChain, digital_above_bounds
from research.collect_basis import rule_name

TIME = 1800 / SECONDS_PER_YEAR
MIN_BASIS = 8
BASIS_LOOKBACK = 180
# Two decimal places are documented in the threshold contract and settlement prints.
TICK = 0.01


@dataclass(frozen=True)
class State:
    chain: OptionChain
    spot: float
    forward: float
    atm_iv: float
    smile: SVI | None
    support: tuple[float, float]
    quotes_used: int
    max_age_seconds: float
    quote_atm_iv: float = math.nan

    def standardized_moneyness(self, strikes, volatility=None):
        std = (self.atm_iv if volatility is None else volatility) * math.sqrt(TIME)
        return (np.log(self.forward / np.asarray(strikes)) - std**2 / 2) / std

    def flat_digital(self, strikes):
        return ndtr(self.standardized_moneyness(strikes))

    def smile_digital(self, strike):
        if self.smile is None or not self.support[0] <= strike <= self.support[1]:
            return math.nan
        value = float(svi_digital(strike, self.forward, self.smile))
        return value if 0 <= value <= 1 else math.nan


def positive(value):
    return value is not None and math.isfinite(value) and value > 0


def state_for(panel, asset):
    """Normalize inverse option premiums using one contemporaneous index per chain."""
    decision = datetime.fromisoformat(panel["decision_utc"])
    expiry = datetime.fromisoformat(panel["expiry_utc"])
    valid = []
    for entry in panel["options"]:
        row = entry["data"]
        if not row["instrument_name"].startswith(asset + "-"):
            continue
        parsed = parse_name(row["instrument_name"])
        if parsed["linear"] or parsed["expiry"] != expiry or row.get("state") != "open":
            continue
        received = datetime.fromisoformat(entry["received_utc"])
        age = decision.timestamp() - row["timestamp"] / 1000
        if received >= decision or not 0 < age <= 75:
            continue
        if not positive(row.get("index_price")) or not positive(row.get("underlying_price")):
            continue
        valid.append((row, parsed, age))
    if not valid:
        raise ValueError("no valid option observations")
    spot = float(np.median([row["index_price"] for row, _, _ in valid]))
    forward = float(np.median([row["underlying_price"] for row, _, _ in valid]))
    normalized = []
    for row, parsed, _ in valid:
        bid, ask = row.get("best_bid_price"), row.get("best_ask_price")
        bid = bid * spot if positive(bid) and positive(row.get("best_bid_amount")) else math.nan
        ask = ask * spot if positive(ask) and positive(row.get("best_ask_amount")) else math.nan
        if bid > ask:
            continue
        normalized.append(
            dict(strike=parsed["strike"], payoff_type=parsed["option_type"], bid=bid, ask=ask)
        )
    if not normalized:
        raise ValueError("no option quotes survived cleaning")
    chain = OptionChain.from_frame(pd.DataFrame(normalized))
    k = chain.strikes
    call = k >= forward
    if chain.put_bid is None or chain.put_ask is None:
        raise ValueError("no quotes for puts")
    bid = np.where(call, chain.call_bid, chain.put_bid)
    ask = np.where(call, chain.call_ask, chain.put_ask)
    iv = implied_vol((bid + ask) / 2, forward, k, TIME, 1.0, call=call)
    moneyness = np.log(k / forward)
    idx = np.flatnonzero(np.isfinite(iv) & (iv > 0) & (np.abs(moneyness) <= 0.0075))
    quote_atm = math.nan
    if len(idx):
        near = idx[np.argsort(np.abs(moneyness[idx]))[:3]]
        quote_atm = float(np.median(iv[near]))

    # Venue marks give model inputs consistently across dates with zero OTM bids.
    # They are not used as bids or asks in the call-spread calculation.
    mark_nodes = {}
    for row, parsed, _ in valid:
        strike, mark_iv = parsed["strike"], row.get("mark_iv")
        if positive(mark_iv) and 5 < mark_iv < 300 and abs(math.log(strike / forward)) <= 0.03:
            mark_nodes.setdefault(strike, []).append(mark_iv / 100)
    mark_strikes = np.array(sorted(mark_nodes))
    marks = np.array([np.median(mark_nodes[strike]) for strike in mark_strikes])
    if len(marks) < 2 or not mark_strikes[0] < forward < mark_strikes[-1]:
        raise ValueError("insufficient volatility marks bracketing the forward")
    atm = float(np.interp(forward, mark_strikes, marks))
    smile = None
    support = float(mark_strikes[0]), float(mark_strikes[-1])
    if len(marks) >= 5:
        try:
            candidate = fit_svi(np.log(mark_strikes / forward), marks, TIME)
            grid = np.linspace(*support, 101)
            digitals = svi_digital(grid, forward, candidate)
            if np.isfinite(digitals).all() and np.all(np.diff(digitals) <= 1e-6):
                smile = candidate
        except (RuntimeError, ValueError, FloatingPointError):
            pass
    return State(
        chain, spot, forward, atm, smile, support, len(idx), max(row[2] for row in valid), quote_atm
    )


def prior_basis(history, decision, rule):
    shifts = []
    for row in history:
        if row.get("rule") != rule or rule == "unspecified":
            continue
        published = datetime.fromisoformat(row["settled_utc"])
        age = (decision - published).total_seconds() / 86400.0
        if 0 < age <= BASIS_LOOKBACK:
            shifts.append(row["kalshi_settlement"] / row["deribit_delivery"] - 1)
    return np.array(shifts)


def quote_close(candle, name):
    if candle is None:
        return None
    dollars = candle.get(name + "_dollars") or candle.get(name) or {}
    if dollars.get("close_dollars") is not None:
        return float(dollars["close_dollars"])
    value = dollars.get("close")
    if isinstance(value, str):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value) / 100
    return None


def paper_hedge(row, chain):
    """One normalized vertical and event contract, with idealized entry fees."""
    if not row["disjoint_quote_band"] or not row["deribit_delivery"]:
        return None, math.nan, math.nan, math.nan
    if row["bid"] > row["call_spread_upper"]:
        side, sign, entry, hedge = "sell_yes", 1, row["bid"], row["call_spread_upper"]
        k1, k2 = row["upper_k1"], row["upper_k2"]
        buy, sell = chain.call_ask, chain.call_bid
        fee_benchmark = 1 - entry
        edge = entry - hedge
    else:
        side, sign, entry, hedge = "buy_yes", -1, row["ask"], row["call_spread_lower"]
        k1, k2 = row["lower_k1"], row["lower_k2"]
        buy, sell = chain.call_bid, chain.call_ask
        fee_benchmark = entry
        edge = hedge - entry
    if k1 is None or k2 is None:
        return None, math.nan, math.nan, math.nan
    width = k2 - k1
    ramp = float(np.clip((row["deribit_delivery"] - k1) / width, 0, 1))
    gross = edge + sign * (ramp - row["yes"])
    fees = DeribitOptionFee(date(2026, 12, 1))
    left = float(buy[np.searchsorted(chain.strikes, k1)])
    right = float(sell[np.searchsorted(chain.strikes, k2)])
    costs = sum(fees.fee(1 / width, premium, row["spot"]) for premium in (left, right))
    costs += 0.07 * fee_benchmark * (1 - fee_benchmark)
    return side, edge - costs, gross, gross - costs


def output_row(panel, entry, state, history, delivery, split, bsde):
    target, candle = entry["market"], entry["candle"]
    decision = datetime.fromisoformat(panel["decision_utc"])
    if candle and candle["end_period_ts"] != decision.timestamp():
        raise ValueError("target candle does not end at decision time")
    strike = float(target["floor_strike"])
    rule = rule_name(target.get("rules_primary", "") + " " + target.get("rules_secondary", ""))
    basis = prior_basis(history, decision, rule)
    adjusted = math.nan
    if len(basis) >= MIN_BASIS:
        adjusted = float(state.flat_digital(strike / (1 + basis)).mean())
    bounds = digital_above_bounds(state.chain, strike, tick=TICK)
    lower, upper = bounds.lower.value, bounds.upper.value
    # Central empirical basis band. This is a sensitivity scenario with tails,
    # so it cannot turn the cross-venue bounds into arbitrage bounds.
    basis_lo = basis_hi = math.nan
    if len(basis) >= MIN_BASIS:
        low_shift, high_shift = np.quantile(basis, [0.05, 0.95])
        basis_lo = digital_above_bounds(state.chain, strike / (1 + low_shift)).lower.value
        basis_hi = digital_above_bounds(state.chain, strike / (1 + high_shift)).upper.value
    bid, ask = quote_close(candle, "yes_bid"), quote_close(candle, "yes_ask")
    target_spot = float(target["expiration_value"].replace(",", ""))
    yes = int(target["result"] == "yes")
    if int(target_spot > strike) != yes:
        raise ValueError(f"published payout fails threshold check: {target['ticker']}")
    row = {
        "date": panel["date"],
        "split": split,
        "decision_utc": panel["decision_utc"],
        "ticker": target["ticker"],
        "strike": strike,
        "settlement_rule": rule,
        "yes": yes,
        "kalshi_settlement": target_spot,
        "deribit_delivery": delivery,
        "spot": state.spot,
        "forward": state.forward,
        "atm_iv": state.atm_iv,
        "otm_iv_count": state.quotes_used,
        "option_max_age_seconds": state.max_age_seconds,
        "bid": bid,
        "ask": ask,
        "flat_price": float(state.flat_digital(strike)),
        "quote_flat_price": float(ndtr(state.standardized_moneyness(strike, state.quote_atm_iv))),
        "neural_flat_price": float(np.interp(state.standardized_moneyness(strike), *bsde)),
        "smile_price": state.smile_digital(strike),
        "basis_flat_price": adjusted,
        "basis_observations": len(basis),
        "call_spread_lower": lower,
        "call_spread_upper": upper,
        "lower_k1": bounds.lower.k1,
        "lower_k2": bounds.lower.k2,
        "upper_k1": bounds.upper.k1,
        "upper_k2": bounds.upper.k2,
        "basis_band_lower": basis_lo,
        "basis_band_upper": basis_hi,
    }
    row["nontrivial_two_sided_bounds"] = bool(0 < lower <= upper < 1)
    row["two_sided_target"] = bid is not None and ask is not None and 0 < bid <= ask < 1
    row["eligible_bounds_comparison"] = row["two_sided_target"] and lower <= upper
    row["mid"] = (bid + ask) / 2 if row["two_sided_target"] else math.nan
    row["disjoint_quote_band"] = bool(
        row["eligible_bounds_comparison"] and (ask < lower or bid > upper)
    )
    row["settlement_disagreement"] = bool(yes != int(delivery > strike)) if delivery else None
    row["disjoint_stressed_band"] = bool(
        row["two_sided_target"] and basis_lo <= basis_hi and (ask < basis_lo or bid > basis_hi)
    )
    (
        row["indicative_hedge_side"],
        row["indicative_edge_after_fees"],
        row["indicative_hedge_gross"],
        row["indicative_hedge_after_fees"],
    ) = paper_hedge(row, state.chain)
    return row


def sample_metric(frame, values):
    pairs = pd.DataFrame({"date": frame["date"], "value": values}).dropna()
    observations = pairs.groupby("date")["value"].mean().to_numpy()
    if len(observations) == 0:
        return {"n": 0, "dates": 0, "mean": None, "date_bootstrap_95": None}
    rng = np.random.default_rng(230)
    boot = rng.choice(observations, (5000, len(observations)), replace=True).mean(axis=1)
    return {
        "n": len(pairs),
        "dates": len(observations),
        "mean": float(observations.mean()),
        "date_bootstrap_95": [float(x) for x in np.quantile(boot, [0.025, 0.975])]
        if len(observations) >= 3
        else None,
    }


def summarize(frame):
    with_quotes = frame[frame["two_sided_target"]]
    with_bounds = frame[frame["eligible_bounds_comparison"]]
    summary = {
        "markets": len(frame),
        "dates": frame["date"].nunique(),
        "two_sided_kalshi": len(with_quotes),
        "covered_bounds": len(with_bounds),
        "two_sided_nontrivial_bounds": int(frame["nontrivial_two_sided_bounds"].sum()),
        "disjoint_band_count": int(with_bounds["disjoint_quote_band"].sum()),
        "disjoint_stressed_band_count": int(with_quotes["disjoint_stressed_band"].sum()),
        "indicated_positive_edge_after_fees": int((frame["indicative_edge_after_fees"] > 0).sum()),
        "paper_hedges": int(frame["indicative_hedge_side"].notna().sum()),
        "paper_hedges_negative_after_fees": int((frame["indicative_hedge_after_fees"] < 0).sum()),
        "shared_settlement_binary_disagreement_count": int(
            frame["settlement_disagreement"].eq(True).sum()
        ),
        "shared_settlement_binary_covered": int(frame["settlement_disagreement"].notna().sum()),
        "models": {},
    }
    columns = [
        "flat_price",
        "neural_flat_price",
        "quote_flat_price",
        "smile_price",
        "basis_flat_price",
    ]
    for name in columns:
        comparable = with_quotes[with_quotes[name].notna()]
        probability = comparable[name]
        summary["models"][name] = {
            "mid_mae_cents": sample_metric(
                comparable, 100 * (probability - comparable["mid"]).abs()
            ),
            "brier": sample_metric(comparable, (probability - comparable["yes"]) ** 2),
            "kalshi_mid_brier_on_same_rows": sample_metric(
                comparable, (comparable["mid"] - comparable["yes"]) ** 2
            ),
            "flat_mid_mae_cents_on_same_rows": sample_metric(
                comparable, 100 * (comparable["flat_price"] - comparable["mid"]).abs()
            ),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/market_study"))
    parser.add_argument("--out", type=Path, default=Path("empirical_results"))
    parser.add_argument("--holdout-start", default="2026-09-01")
    args = parser.parse_args()
    bsde = (
        pd.read_csv(args.out / "digital_bsde_curve.csv")[["standardized_moneyness", "bsde_price"]]
        .to_numpy()
        .T
    )
    deliveries = json.loads((args.data / "deribit_delivery.json").read_text())["BTC"]
    history = json.loads((args.data / "basis_history.json").read_text())["rows"]
    results, states, coverage = [], [], {}
    for source in sorted((args.data / "panels").glob("*.json")):
        panel = json.loads(source.read_text())
        label = panel["date"]
        detail = coverage[label] = dict(selected_targets=len(panel["targets"]))
        asset_states = {}
        for asset in ("BTC", "ETH"):
            try:
                state = state_for(panel, asset)
            except ValueError as exc:
                detail[asset] = str(exc)
                continue
            detail[asset] = {"otm_iv_count": state.quotes_used, "smile": state.smile is not None}
            asset_states[asset] = state
            states.append(
                {
                    "date": label,
                    "asset": asset,
                    "decision_utc": panel["decision_utc"],
                    "spot": state.spot,
                    "forward": state.forward,
                    "atm_iv": state.atm_iv,
                }
            )
        if "BTC" not in asset_states:
            continue
        split = "holdout" if label >= args.holdout_start else "development"
        results.extend(
            output_row(
                panel, entry, asset_states["BTC"], history, deliveries.get(label), split, bsde
            )
            for entry in panel["targets"]
        )
    if not results:
        parser.error("no eligible target quotes or option panels")
    frame = pd.DataFrame(results)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "btc_prices.csv", index=False)
    pd.DataFrame(states).to_csv(args.out / "marginals.csv", index=False)
    study = {
        "holdout_start": args.holdout_start,
        "coverage": coverage,
        "settlement_rule_counts": dict(Counter(frame["settlement_rule"])),
        "prior_basis_pairs": sum("settled_utc" in row for row in history),
        "results": {split: summarize(group) for split, group in frame.groupby("split")},
    }
    (args.out / "btc_summary.json").write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")
    print(json.dumps({split: item["markets"] for split, item in study["results"].items()}))


if __name__ == "__main__":
    main()
