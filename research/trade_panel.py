"""Collect and evaluate a wider, indicative sample using Deribit option trades.

This complementary sample has no Deribit bid/ask, so it cannot support a
replication or execution claim.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from derivkit.adapters.deribit import HISTORY_URL, parse_name
from research.collect import (
    KALSHI,
    NY,
    at_decision,
    canonical_write,
    decision_and_expiry,
    get_json,
    market_pages,
)
from research.collect_basis import rule_name
from research.empirical import TIME, quote_close, sample_metric

HOLDOUT_START = "2026-09-01"


def same_expiry_trades(decision, expiry):
    end = int(decision.timestamp() * 1000) - 1
    start = end - 15 * 60 * 1000 + 1
    result = get_json(
        HISTORY_URL + "/public/get_last_trades_by_currency_and_time",
        currency="BTC",
        kind="option",
        start_timestamp=start,
        end_timestamp=end,
        count=1000,
        sorting="desc",
    )["result"]
    trades = result["trades"]
    if result["has_more"]:
        # Never silently treat a truncated archive window as complete.
        raise ValueError("trade history exceeded the 1,000-record limit for this slice")
    valid = []
    for row in trades:
        if not start <= row["timestamp"] <= end or not row["instrument_name"].startswith("BTC-"):
            continue
        parsed = parse_name(row["instrument_name"])
        if parsed["expiry"] != expiry or not row.get("iv") or not row.get("index_price"):
            continue
        if 5 < row["iv"] < 300 and abs(parsed["strike"] / row["index_price"] - 1) < 0.01:
            valid.append(row)
    return valid


def trade_inputs(trades, decision):
    recent = [row for row in trades if decision.timestamp() - row["timestamp"] / 1000 <= 300]
    if not recent:
        return None
    snapshot = max(recent, key=lambda row: row["timestamp"])
    nearest_per_symbol = {}
    for row in sorted(trades, key=lambda row: row["timestamp"]):
        nearest_per_symbol[row["instrument_name"]] = row
    if len(nearest_per_symbol) < 2:
        return None
    iv = np.median([row["iv"] for row in nearest_per_symbol.values()]) / 100
    return (
        float(snapshot["index_price"]),
        float(iv),
        float(decision.timestamp() - snapshot["timestamp"] / 1000),
    )


def collect_day(day, cutoff, output):
    label = day.isoformat()
    path = output / f"{label}.json"
    if path.exists():
        return label, "cached"
    decision, expiry = decision_and_expiry(day)
    trades = same_expiry_trades(decision, expiry)
    inputs = trade_inputs(trades, decision)
    if inputs is None:
        return label, "insufficient timely trades"
    spot, vol, age = inputs
    event = "KXBTCD-" + expiry.astimezone(NY).strftime("%y%b%d%H").upper()
    archived = expiry < cutoff
    markets = market_pages(event, archived)
    if not markets:
        markets = market_pages(event, not archived)
        archived = not archived
    if not markets:
        return label, "no Kalshi event"
    candidates = [
        row
        for row in markets
        if row.get("strike_type") == "greater"
        and row.get("floor_strike") is not None
        and datetime.fromisoformat(row["close_time"]) == expiry
        and datetime.fromisoformat(row["open_time"]) <= decision
        and row.get("result") in {"yes", "no"}
        and abs(float(row["floor_strike"]) / spot - 1) <= 0.0125
    ]
    targets = sorted(
        candidates, key=lambda row: (abs(row["floor_strike"] - spot), row["floor_strike"])
    )[:3]
    canonical_write(
        path,
        {
            "date": label,
            "decision_utc": decision.isoformat(),
            "expiry_utc": expiry.isoformat(),
            "event": event,
            "archive": archived,
            "spot_proxy": spot,
            "trade_iv": vol,
            "spot_proxy_age_seconds": age,
            "option_trades": trades,
            "targets": [
                {"market": row, "candle": at_decision(row, archived, decision)} for row in targets
            ],
        },
    )
    return label, f"{len(trades)} options prints, {len(targets)} target markets"


def analysis(data, out):
    rows = []
    for file in sorted(data.glob("20*.json")):
        panel = json.loads(file.read_text())
        label = panel["date"]
        spot, iv = panel["spot_proxy"], panel["trade_iv"]
        std = iv * math.sqrt(TIME)
        for item in panel["targets"]:
            market = item["market"]
            bid, ask = (quote_close(item["candle"], f"yes_{side}") for side in ("bid", "ask"))
            if bid is None or ask is None or not 0 < bid <= ask < 1:
                continue
            strike = market["floor_strike"]
            yes = int(market["result"] == "yes")
            if yes != int(float(market["expiration_value"].replace(",", "")) > strike):
                raise ValueError(f"payout does not match threshold for {market['ticker']}")
            rows.append(
                {
                    "date": label,
                    "split": "holdout" if label >= HOLDOUT_START else "development",
                    "ticker": market["ticker"],
                    "strike": strike,
                    "spot_proxy": spot,
                    "trade_iv": iv,
                    "spot_proxy_age_seconds": panel["spot_proxy_age_seconds"],
                    "mid": (bid + ask) / 2,
                    "bid": bid,
                    "ask": ask,
                    "indicative_price": float(ndtr((math.log(spot / strike) - std**2 / 2) / std)),
                    "yes": yes,
                    "rule": rule_name(
                        market.get("rules_primary", "") + " " + market.get("rules_secondary", "")
                    ),
                }
            )
    if not rows:
        raise ValueError("no matched trade panels to analyze")
    frame = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "trade_based_prices.csv", index=False)
    metrics = {}
    for split, group in frame.groupby("split"):
        metrics[split] = {
            "markets": len(group),
            "dates": group["date"].nunique(),
            "mid_mae_cents": sample_metric(
                group, (group["indicative_price"] - group["mid"]).abs() * 100
            ),
            "model_brier": sample_metric(group, (group["indicative_price"] - group["yes"]) ** 2),
            "kalshi_mid_brier": sample_metric(group, (group["mid"] - group["yes"]) ** 2),
            "median_index_age_seconds": float(group["spot_proxy_age_seconds"].median()),
        }
    (out / "trade_based_summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({split: row["dates"] for split, row in metrics.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/market_study/trade_panels"))
    parser.add_argument("--out", type=Path, default=Path("empirical_results"))
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        first = date(2026, 2, 2)
        dates = [first + timedelta(days=i) for i in range(0, 301, 4)]
        dates = [day for day in dates if day.day != 1]
        cutoff = datetime.fromisoformat(
            get_json(KALSHI + "/historical/cutoff")["market_settled_ts"]
        )

        def run(day):
            try:
                status = collect_day(day, cutoff, args.data)
            except (OSError, KeyError, ValueError) as exc:
                status = day.isoformat(), f"ERROR: {exc}"
            print(*status, flush=True)
            return status

        with ThreadPoolExecutor(max_workers=3) as pool:
            status = dict(pool.map(run, dates))
        canonical_write(
            args.data / "manifest.json",
            {
                "date_grid": "Every fourth day from 2026-02-02, omitting first days of month",
                "sample_status": status,
                "sources": {"kalshi": KALSHI, "deribit_trades": HISTORY_URL},
            },
        )
    analysis(args.data, args.out)


if __name__ == "__main__":
    main()
