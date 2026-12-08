"""Collect settled Polymarket rankings, Binance candles, and Deribit option prints."""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError

from derivkit.adapters.deribit import HISTORY_URL, parse_name
from research.collect import canonical_write, get_json, request

GAMMA = "https://gamma-api.polymarket.com/events"
CLOB = "https://clob.polymarket.com/prices-history"
TRADES = "https://data-api.polymarket.com/v2/trades"
JSON_HEADERS = {"User-Agent": "curl/8.7.1", "Accept": "application/json"}
BINANCE = "https://data-api.binance.vision/api/v3/klines"
VISION = "https://data.binance.vision/data/futures/um"
ASSETS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "HYPE", "ZEC")
START = date(2026, 9, 7)
END = date(2026, 11, 30)
HOUR = 3_600_000


@lru_cache
def hype_archive(period, label):
    url = f"{VISION}/{period}/klines/HYPEUSDT/1h/HYPEUSDT-1h-{label}.zip"
    with request(url) as response:
        payload = response.read()
    with (
        zipfile.ZipFile(io.BytesIO(payload)) as archive,
        archive.open(archive.namelist()[0]) as stream,
    ):
        rows = csv.reader(io.TextIOWrapper(stream, encoding="utf-8"))
        return [row for row in rows if row and row[0].isdigit()]


def candles(asset, begin, finish):
    first, last = int(begin.timestamp() * 1000), int(finish.timestamp() * 1000)
    if asset == "HYPE":
        dates = {
            datetime.fromtimestamp((first + i * HOUR) / 1000, UTC).date()
            for i in range((last - first) // HOUR)
        }
        data = []
        for month in sorted({day.strftime("%Y-%m") for day in dates}):
            try:
                data.extend(hype_archive("monthly", month))
            except HTTPError as exc:
                if exc.code != 404:
                    raise
                for day in sorted(d for d in dates if d.strftime("%Y-%m") == month):
                    data.extend(hype_archive("daily", day.isoformat()))
    else:
        data = get_json(
            BINANCE,
            symbol=f"{asset}USDT",
            interval="1h",
            startTime=first,
            endTime=last - 1,
            limit=1000,
        )
    return [
        [int(row[0]), row[1], row[4], int(row[6])]
        for row in data
        if first <= int(row[0]) and int(row[6]) < last
    ]


def option_trades(asset, cutoff, expiry):
    end = int(cutoff.timestamp() * 1000) - 1
    start = end - 30 * 60 * 1000 + 1
    payload = get_json(
        HISTORY_URL + "/public/get_last_trades_by_currency_and_time",
        currency=asset,
        kind="option",
        count=1000,
        sorting="desc",
        start_timestamp=start,
        end_timestamp=end,
    )["result"]
    selected = []
    for row in payload["trades"]:
        if not start <= row["timestamp"] <= end or not row.get("iv") or not row.get("index_price"):
            continue
        try:
            option = parse_name(row["instrument_name"])
        except ValueError:
            continue
        distance = abs((option["expiry"] - expiry).total_seconds()) / 86400
        near_money = abs(option["strike"] / row["index_price"] - 1) <= 0.05
        if distance <= 4 and near_money and 5 <= row["iv"] <= 250:
            selected.append({**row, "expiry_distance_days": distance})
    return {"truncated": payload["has_more"], "matches": selected}


def trade_prices(products, start, asof):
    """Retain only prices, sizes and timestamps from the publicly reported fills."""
    conditions = {product["condition_id"]: asset for asset, product in products.items()}
    output = {asset: [] for asset in products}
    params = {"condition": ",".join(conditions), "limit": 200}
    for _ in range(25):
        with request(TRADES, params, JSON_HEADERS) as response:
            batch = json.load(response)
        for row in batch["data"]:
            asset = conditions.get(row["condition_id"])
            if asset and start.timestamp() <= row["timestamp"] <= asof.timestamp():
                output[asset].append(
                    {key: row[key] for key in ("outcome", "price", "size", "timestamp")}
                )
        cursor = (batch.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return output
        params["cursor"] = cursor
    raise ValueError("Polymarket trade pagination ceiling hit")


def price_history(token, start, cutoff):
    params = {
        "market": token,
        "startTs": int(start.timestamp()),
        "endTs": int(cutoff.timestamp()),
        "fidelity": 60,
    }
    with request(CLOB, params, JSON_HEADERS) as response:
        public = json.load(response).get("history", [])
    return [row for row in public if row["t"] <= cutoff.timestamp()]


def store_late_check(event, path):
    start, expiry = (datetime.fromisoformat(event[key]) for key in ("start", "end"))
    late = expiry - timedelta(hours=6)
    event["late_asof"] = late.isoformat()
    event["predecision_trades"] = trade_prices(event["products"], start, late)
    for asset, product in event["products"].items():
        event["market_prices"][asset]["history"] = price_history(product["token"], start, late)
    event["late_option_trades"] = {
        asset: option_trades(asset, late, expiry) for asset in ("BTC", "ETH")
    }
    canonical_write(path, event)


def collect_week(day, root):
    file = root / f"{day.isoformat()}.json"
    if file.exists():
        panel = json.loads(file.read_text())
        if "late_option_trades" not in panel:
            store_late_check(panel, file)
            return f"{day} six-hour comparison added"
        return f"{day} cached"
    label = day.strftime("%B").lower() + f"-{day.day}-{day.year}"
    slug = f"best-performing-coin-week-of-{label}"
    events = get_json(GAMMA, slug=slug)
    if not events:
        return f"{day} no event"
    event = events[0]
    market_assets = {m["groupItemTitle"].split("(")[-1].rstrip(")"): m for m in event["markets"]}
    if set(market_assets) != set(ASSETS):
        return f"{day} unexpected coin list"
    if any(not m.get("closed") for m in market_assets.values()):
        return f"{day} unresolved"
    start = datetime.combine(day, datetime.min.time(), tzinfo=UTC)
    asof, expiry = start + timedelta(days=2), start + timedelta(days=7)
    begin = asof - timedelta(days=28)
    products, prices, candles_by_asset, vols = {}, {}, {}, {}
    for asset, market in market_assets.items():
        pair = json.loads(market["outcomes"])
        yes_token = json.loads(market["clobTokenIds"])[pair.index("Yes")]
        products[asset] = {
            "ticker": market["slug"],
            "label": market["groupItemTitle"],
            "condition_id": market["conditionId"],
            "token": yes_token,
            "outcome_prices": json.loads(market["outcomePrices"]),
            "outcomes": pair,
            "volume": market.get("volume"),
            "rules": market.get("description"),
        }
        prices[asset] = {"history": []}
        candles_by_asset[asset] = candles(asset, begin, expiry)
        if asset in {"BTC", "ETH"}:
            vols[asset] = option_trades(asset, asof, expiry)
    canonical_write(
        file,
        {
            "market": event["slug"],
            "rules": event["description"],
            "week": day.isoformat(),
            "start": start.isoformat(),
            "asof": asof.isoformat(),
            "end": expiry.isoformat(),
            "products": products,
            "candles": candles_by_asset,
            "market_prices": prices,
            "option_trades": vols,
        },
    )
    store_late_check(json.loads(file.read_text()), file)
    return f"{day} downloaded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/extensions/ranking"))
    args = parser.parse_args()
    days = [START + timedelta(days=n) for n in range(0, (END - START).days + 1, 7)]

    def collect(day):
        try:
            result = collect_week(day, args.out)
        except (KeyError, OSError, ValueError) as exc:
            result = f"{day} ERROR {exc} {getattr(exc, 'url', '')}"
        print(result, flush=True)
        return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        manifest = list(pool.map(collect, days))
    canonical_write(
        args.out / "manifest.json",
        {
            "attempts": manifest,
            "sources": [GAMMA, CLOB, TRADES, BINANCE, VISION, HISTORY_URL],
        },
    )
    if any(" ERROR " in result for result in manifest):
        raise SystemExit("Some weeks failed. Successful responses have been cached.")


if __name__ == "__main__":
    main()
