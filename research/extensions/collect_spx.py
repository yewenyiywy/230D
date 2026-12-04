"""Match public archived Cboe SPXW books to Kalshi closing events and FRED closes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd

from research.collect import KALSHI, NY, canonical_write, get_json, request

REPO = "navnoorthapar/vol-system-dashboard"
REV = "52cffed502939ec22099d2f9eb00a226773ccd72"
TREE = f"https://api.github.com/repos/{REPO}/git/trees/{REV}"
RAW = f"https://raw.githubusercontent.com/{REPO}/{REV}"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
DIGITAL_SERIES = "KXINXU"
RANGE_SERIES = "KXINX"


def history():
    with request(FRED, {"id": "SP500", "cosd": "2026-10-01", "coed": "2026-11-30"}) as f:
        frame = pd.read_csv(f)
    return {row.observation_date: float(row.SP500) for row in frame.dropna().itertuples()}


def archived_files():
    return [
        entry["path"]
        for entry in get_json(TREE, recursive=1)["tree"]
        if entry["path"].startswith("data_store/options/cboe/spx_")
        and entry["path"].endswith(".parquet")
    ]


def snapshot(path, closes):
    with request(f"{RAW}/{path}") as f:
        raw = f.read()
    chain = pd.read_parquet(io.BytesIO(raw))
    stamps = chain["quote_time"].dropna().unique()
    if len(stamps) != 1:
        raise ValueError("expected one archive quote timestamp")
    quote = datetime.fromisoformat(stamps[0])
    local = quote.astimezone(NY)
    day = local.date()
    expiry = local.replace(hour=16, minute=0, second=0, microsecond=0)
    if day.weekday() >= 5 or not 1 <= local.hour < 12:
        raise ValueError("snapshot falls outside premarket study window")
    row = chain[
        chain["root"].eq("SPXW")
        & chain["settlement"].eq("PM")
        & chain["expiry"].eq(day.isoformat())
    ]
    if row.empty:
        raise ValueError("no same-day PM SPXW contracts")
    idx = float(row["underlying_price"].median())
    prior_days = [key for key in closes if key < day.isoformat()]
    prior_key = max(prior_days)
    prior_close = closes[prior_key]
    if abs(idx - prior_close) > 0.05:
        raise ValueError("archive underlying does not reconcile to previous official close")
    rows = row[row["strike"].between(idx * 0.95, idx * 1.05)][
        ["strike", "right", "bid", "ask", "implied_vol", "contract_symbol"]
    ].drop_duplicates(["strike", "right"])
    return (
        quote,
        expiry,
        idx,
        json.loads(rows.to_json(orient="records")),
        {
            "archive_path": path,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "archive_underlying": idx,
            "previous_close_date": prior_key,
            "previous_fred_close": prior_close,
        },
    )


def event_markets(series, local_day, archived):
    ticker = f"{series}-{local_day:%y%b%d}H1600".upper()
    out, cursor = [], None
    while True:
        q = {"event_ticker": ticker, "limit": 100}
        if cursor:
            q["cursor"] = cursor
        resource = "/historical/markets" if archived else "/markets"
        batch = get_json(KALSHI + resource, **q)
        out.extend(batch["markets"])
        cursor = batch.get("cursor")
        if not cursor:
            return out


def collect_panel(path, closes, out, refresh, archive_cutoff):
    quote_time, expiry, spot, book, source = snapshot(path, closes)
    day = expiry.date()
    target = out / f"{day.isoformat()}.json"
    if target.exists() and not refresh:
        return f"{day} cached"
    previous_minute = quote_time.replace(second=0, microsecond=0)
    tick = int(previous_minute.timestamp())
    markets = []
    archived = expiry < archive_cutoff
    for series, keep, strike_type in (
        (DIGITAL_SERIES, 11, "greater"),
        (RANGE_SERIES, 5, "between"),
    ):
        candidates = []
        for market in event_markets(series, day, archived):
            floor, cap = market.get("floor_strike"), market.get("cap_strike")
            allowed = (
                {strike_type, "greater_or_equal"} if strike_type == "greater" else {strike_type}
            )
            if market.get("strike_type") not in allowed or floor is None:
                continue
            if cap is None and strike_type == "between":
                continue
            if datetime.fromisoformat(market["close_time"]) != expiry or market.get(
                "result"
            ) not in {"yes", "no"}:
                continue
            if datetime.fromisoformat(market["open_time"]) > previous_minute:
                continue
            if "end-of-day" not in market.get("rules_primary", "").lower():
                continue
            center = (float(floor) + float(cap)) / 2 if strike_type == "between" else float(floor)
            if abs(center / spot - 1) <= 0.02:
                candidates.append((abs(center - spot), market))
        for _, market in sorted(candidates, key=lambda entry: (entry[0], entry[1]["ticker"]))[
            :keep
        ]:
            ticker = market["ticker"]
            resource = (
                f"/historical/markets/{ticker}/candlesticks"
                if archived
                else f"/series/{series}/markets/{ticker}/candlesticks"
            )
            url = KALSHI + resource
            candles = get_json(url, start_ts=tick - 30 * 60, end_ts=tick, period_interval=1)[
                "candlesticks"
            ]
            timely = [row for row in candles if 0 <= tick - row["end_period_ts"] <= 30 * 60]
            at_cutoff = max(timely, key=lambda row: row["end_period_ts"], default=None)
            markets.append({"market": market, "series": series, "candle": at_cutoff})
    if not markets:
        return f"{day}: no matching end-of-day Kalshi markets"
    canonical_write(
        target,
        {
            "date": day.isoformat(),
            "quote_utc": quote_time.isoformat(),
            "kalshi_candle_cutoff_utc": previous_minute.isoformat(),
            "expiry": expiry.isoformat(),
            "fred_official_close": closes[day.isoformat()],
            "source": source,
            "book": book,
            "contracts": markets,
        },
    )
    return f"{day}: {len(book)} SPXW quote rows, {len(markets)} Kalshi contracts"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/extensions/spx"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    closes = history()
    cutoff = get_json(KALSHI + "/historical/cutoff")
    archive_cutoff = datetime.fromisoformat(cutoff["market_settled_ts"])

    def collect(path):
        try:
            result = collect_panel(path, closes, args.out, args.refresh, archive_cutoff)
        except (ValueError, KeyError, OSError) as exc:
            result = f"{Path(path).name}: {exc}"
        print(result, flush=True)
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        attempts = list(pool.map(collect, archived_files()))
    canonical_write(
        args.out / "manifest.json",
        {
            "snapshot_repository": REPO,
            "revision": REV,
            "sources": [FRED, KALSHI],
            "attempts": attempts,
        },
    )


if __name__ == "__main__":
    main()
