"""Check the frozen sampling and result invariants without using the network."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


def read(path):
    return json.loads(path.read_text())


def verify_hashes(data):
    checksums = {}
    for line in (data / "SHA256SUMS").read_text().splitlines():
        checksum, relative = line.split("  ", 1)
        checksums[relative] = checksum
    actual = {p.relative_to(data).as_posix() for p in data.rglob("*.json")}
    assert set(checksums) == actual
    for relative, checksum in checksums.items():
        assert sha256((data / relative).read_bytes()).hexdigest() == checksum, relative
    print(f"Frozen inputs: {len(checksums)} JSON file checksums verified")


def verify_monthly(data, results):
    summary = read(results / "btc_summary.json")
    panel_files = sorted((data / "panels").glob("*.json"))
    prices = pd.read_csv(results / "btc_prices.csv")
    tickers, dates = set(), set()
    quote_count = 0
    for file in panel_files:
        panel = read(file)
        decision = datetime.fromisoformat(panel["decision_utc"])
        expiry = datetime.fromisoformat(panel["expiry_utc"])
        dates.add(panel["date"])
        assert (expiry - decision).total_seconds() == 1800
        assert len(panel["tardis_decoded_slice_sha256"]) == 64
        for entry in panel["options"]:
            stamp = entry["data"]["timestamp"]
            assert datetime.fromisoformat(entry["received_utc"]) < decision
            assert 0 < decision.timestamp() - stamp / 1000 <= 75
            quote_count += 1
        for entry in panel["targets"]:
            listing, candle = entry["market"], entry["candle"]
            assert listing["ticker"] not in tickers
            assert datetime.fromisoformat(listing["open_time"]) <= decision
            assert datetime.fromisoformat(listing["close_time"]) == expiry
            assert datetime.fromisoformat(listing["settlement_ts"]) > decision
            if candle:
                assert candle["end_period_ts"] == decision.timestamp()
            tickers.add(listing["ticker"])
    assert set(prices["date"]) == dates
    assert set(prices["ticker"]) == tickers
    assert (
        prices["split"]
        .eq(np.where(prices["date"] >= summary["holdout_start"], "holdout", "development"))
        .all()
    )
    assert prices["yes"].eq((prices["kalshi_settlement"] > prices["strike"]).astype(int)).all()
    assert prices.loc[prices["two_sided_target"], "mid"].between(0, 1).all()
    for key in ("flat_price", "neural_flat_price", "smile_price", "basis_flat_price"):
        assert prices[key].dropna().between(0, 1).all()
    assert prices["flat_price"].notna().all()
    assert prices["neural_flat_price"].notna().all()
    assert {"development", "holdout"} == set(summary["results"])
    assert prices.loc[prices["split"] == "holdout", "date"].nunique() >= 3
    matches = read(data / "basis_history.json")["rows"]
    assert summary["prior_basis_pairs"] == sum("settled_utc" in row for row in matches)
    print(
        f"Monthly study: {len(prices)} verified markets, {len(dates)} dates, "
        f"{quote_count} option observations"
    )
    return dates


def verify_other(data, results, monthly_dates):
    trade_files = sorted((data / "trade_panels").glob("20*.json"))
    for file in trade_files:
        panel = read(file)
        assert panel["date"] not in monthly_dates
        decision = datetime.fromisoformat(panel["decision_utc"]).timestamp()
        assert all(0 < decision - row["timestamp"] / 1000 <= 901 for row in panel["option_trades"])
    trades = pd.read_csv(results / "trade_based_prices.csv")
    assert trades["indicative_price"].between(0, 1).all()
    assert set(trades["date"]) <= {file.stem for file in trade_files}
    assert set(trades["date"]).isdisjoint(monthly_dates)
    assert len(trades.query("split == 'holdout'")) > 0
    synth = read(results / "synthetic.json")["results"]
    combinations = {(row["payoff"], row["dimension"], row["seed"]) for row in synth}
    assert combinations == {
        (payoff, dim, seed)
        for payoff in ("binary", "call")
        for dim in (1, 10, 100)
        for seed in (230, 231, 232)
    }
    assert len(synth) == len(combinations)
    assert all(math.isfinite(row["learned_price"]) for row in synth)
    basket = pd.read_csv(results / "basket_scenarios.csv")
    assert set(basket["date"]) == monthly_dates
    assert basket["basket_price"].between(0, 1).all()
    independent = basket[basket["rho"] == 0]
    assert (
        independent["joint_event_price"] - independent["independence_analytic_joint"]
    ).abs().max() < 0.005
    print(
        f"Trade study: {len(trades)} verified markets "
        f"across {trades['date'].nunique()} separate dates"
    )
    print(
        f"Synthetic study: {len(synth)} fitted runs; "
        f"basket extension: {len(basket)} verified scenarios"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/market_study"))
    parser.add_argument("--results", type=Path, default=Path("empirical_results"))
    parser.add_argument(
        "--refetched",
        action="store_true",
        help="check data invariants for a new download without comparing frozen input hashes",
    )
    args = parser.parse_args()
    if not args.refetched:
        verify_hashes(args.data)
    dates = verify_monthly(args.data, args.results)
    verify_other(args.data, args.results, dates)


if __name__ == "__main__":
    main()
