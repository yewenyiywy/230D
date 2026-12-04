"""Collect a reproducible first-of-month panel of Kalshi and Deribit quotes."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from datetime import time as utc_time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
DERIBIT = "https://www.deribit.com/api/v2/public/get_delivery_prices"
TARDIS = "https://api.tardis.dev/v1/data-feeds/deribit"
DATES = [f"{year}-{month:02d}-01" for year in (2025, 2026) for month in range(1, 13)]
WINDOW = 0.0125
NY = ZoneInfo("America/New_York")


def request(url, params=None, headers=None):
    if params:
        url += "?" + urlencode(params)
    for attempt in range(5):
        try:
            return urlopen(Request(url, headers=headers or {}), timeout=45)
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 4:
                raise
            delay = exc.headers.get("Retry-After")
            time.sleep(float(delay) if delay and delay.isnumeric() else 2**attempt)
        except (URLError, TimeoutError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("request retries exhausted")


def get_json(url, **params):
    with request(url, params) as response:
        return json.load(response)


def canonical_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def decision_and_expiry(day):
    decision = datetime.combine(day, utc_time(7, 30), tzinfo=UTC)
    return decision, decision + timedelta(minutes=30)


def option_rows(day, decision):
    option_pattern = re.compile(rf"^(BTC|ETH)-{day.day}{day:%b%y}-[\dd]+-[CP]$", re.I)
    raw_rows, newest = {}, {}
    digest = hashlib.sha256()
    params = {
        "from": day.isoformat(),
        "offset": 449,
        "filters": json.dumps([{"channel": "ticker"}]),
        "sliceSize": 1,
    }
    cutoff_ms = int(decision.timestamp() * 1000)
    decision_text = decision.strftime("%Y-%m-%dT%H:%M:%S")
    with request(TARDIS, params, {"Accept-Encoding": "gzip"}) as response:
        stream = (
            gzip.GzipFile(fileobj=response)
            if response.headers.get("Content-Encoding") == "gzip"
            else response
        )
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            received, _, raw = line.partition(b" ")
            if not received or received.decode()[:19] >= decision_text:
                continue
            message = json.loads(raw)
            row = message.get("params", {}).get("data", {})
            name = row.get("instrument_name", "")
            if not option_pattern.fullmatch(name):
                continue
            stamp = row.get("timestamp")
            if not isinstance(stamp, int) or not cutoff_ms - 75_000 <= stamp < cutoff_ms:
                continue
            if (stamp, received) >= newest.get(name, (0, b"")):
                newest[name] = stamp, received
                raw_rows[name] = {"received_utc": received.decode(), "data": row}
    return [raw_rows[symbol] for symbol in sorted(raw_rows)], digest.hexdigest()


def market_pages(event, archive):
    url = KALSHI + ("/historical/markets" if archive else "/markets")
    rows = []
    params = {"event_ticker": event, "limit": 100}
    while True:
        page = get_json(url, **params)
        rows.extend(page["markets"])
        if not page.get("cursor"):
            return rows
        params["cursor"] = page["cursor"]


def at_decision(row, archive, decision):
    ticker = row["ticker"]
    path = (
        f"/historical/markets/{ticker}/candlesticks"
        if archive
        else f"/series/KXBTCD/markets/{ticker}/candlesticks"
    )
    end = int(decision.timestamp())
    data = get_json(KALSHI + path, start_ts=end - 60, end_ts=end, period_interval=1)
    return next((c for c in data["candlesticks"] if c["end_period_ts"] == end), None)


def collect_day(label, observed_cutoff, dest, refresh):
    path = dest / "panels" / f"{label}.json"
    if path.exists() and not refresh:
        return label, "cached"
    day = date.fromisoformat(label)
    decision, expiry = decision_and_expiry(day)
    event = "KXBTCD-" + expiry.astimezone(NY).strftime("%y%b%d%H").upper()
    archive = expiry < observed_cutoff
    markets = market_pages(event, archive)
    if not markets:
        markets = market_pages(event, not archive)
        if markets:
            archive = not archive
    if not markets:
        return label, "no Kalshi event"
    options, digest = option_rows(day, decision)
    spots = [
        entry["data"]["index_price"]
        for entry in options
        if entry["data"]["instrument_name"].startswith("BTC-") and entry["data"].get("index_price")
    ]
    if not spots:
        return label, "no same-expiry BTC option quotes"
    spot = statistics.median(spots)
    candidates = [
        row
        for row in markets
        if row.get("strike_type") == "greater"
        and row.get("floor_strike") is not None
        and abs(float(row["floor_strike"]) / spot - 1) <= WINDOW
        and datetime.fromisoformat(row["close_time"]) == expiry
        and datetime.fromisoformat(row["open_time"]) <= decision
        and row.get("result") in {"yes", "no"}
    ]
    target = []
    for row in sorted(candidates, key=lambda row: row["floor_strike"]):
        target.append(
            {
                "market": row,
                "candle": at_decision(row, archive, decision),
            }
        )
    canonical_write(
        path,
        {
            "date": label,
            "event": event,
            "kalshi_archive": archive,
            "event_markets": len(markets),
            "decision_utc": decision.isoformat(),
            "expiry_utc": expiry.isoformat(),
            "tardis_decoded_slice_sha256": digest,
            "tardis_ticker_offset_minutes": 449,
            "strike_window_fraction": WINDOW,
            "strike_window_reference": spot,
            "options": options,
            "targets": target,
        },
    )
    return label, f"{len(options)} option tickers, {len(target)} target markets"


def delivery_prices(currency, first, last):
    found = {}
    offset = 0
    while True:
        payload = get_json(DERIBIT, index_name=f"{currency.lower()}_usd", count=100, offset=offset)
        rows = payload["result"]["data"]
        for row in rows:
            if first <= row["date"] <= last:
                found[row["date"]] = row["delivery_price"]
        if not rows or rows[-1]["date"] < first:
            return found
        offset += len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/market_study"))
    parser.add_argument("--dates", nargs="+", default=DATES)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    dates = sorted(set(args.dates))
    if any(date.fromisoformat(label).day != 1 for label in dates):
        parser.error("public replay is limited to the first UTC day of each month")
    cutoff = get_json(KALSHI + "/historical/cutoff")
    observed = datetime.now(UTC)
    dates = [
        label for label in dates if decision_and_expiry(date.fromisoformat(label))[1] < observed
    ]
    if not dates:
        parser.error("no requested expiries have elapsed")
    archive_at = datetime.fromisoformat(cutoff["market_settled_ts"])
    base = args.out
    deliveries = base / "deribit_delivery.json"
    if args.refresh or not deliveries.exists():
        canonical_write(
            deliveries,
            {
                currency: delivery_prices(currency, dates[0], dates[-1])
                for currency in ("BTC", "ETH")
            },
        )

    def run(label):
        try:
            outcome = collect_day(label, archive_at, base, args.refresh)
        except (OSError, KeyError, ValueError) as exc:
            outcome = label, f"ERROR: {exc}"
        print(*outcome, flush=True)
        return outcome

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        status = dict(pool.map(run, dates))
    canonical_write(
        base / "manifest.json",
        {
            "cutoff_response": cutoff,
            "requested_dates": dates,
            "observed_utc": observed.isoformat(),
            "status": status,
            "sources": {"kalshi": KALSHI, "deribit_delivery": DERIBIT, "deribit_replay": TARDIS},
        },
    )
    if any(result.startswith("ERROR:") for result in status.values()):
        raise SystemExit("One or more downloads failed. The completed panels are cached.")


if __name__ == "__main__":
    main()
