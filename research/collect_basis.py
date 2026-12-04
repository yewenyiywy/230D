"""Sample prior matched BTC settlement prints, independently of the quote sample."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from research.collect import (
    KALSHI,
    NY,
    canonical_write,
    decision_and_expiry,
    delivery_prices,
    get_json,
)


def rule_name(text):
    text = text.lower()
    if "trimmed" in text or ("highest" in text and "lowest" in text):
        return "trimmed-mean"
    if "simple average" in text or "arithmetic average" in text:
        return "simple-mean"
    return "unspecified"


def basis_row(day, cutoff, delivery):
    label = day.isoformat()
    _, expiry = decision_and_expiry(day)
    event = "KXBTCD-" + expiry.astimezone(NY).strftime("%y%b%d%H").upper()
    archive = expiry < cutoff
    for archived in (archive, not archive):
        endpoint = KALSHI + ("/historical/markets" if archived else "/markets")
        result = get_json(endpoint, event_ticker=event, limit=5)["markets"]
        for row in result:
            if row.get("result") not in {"yes", "no"}:
                continue
            try:
                settle_name = row.get("settlement_ts") or row["expected_expiration_time"]
                target = float(row["expiration_value"].replace(",", ""))
                observed = datetime.fromisoformat(settle_name)
                if datetime.fromisoformat(row["close_time"]) != expiry or target <= 0:
                    continue
            except (TypeError, ValueError, KeyError, AttributeError):
                continue
            return {
                "date": label,
                "settled_utc": observed.isoformat(),
                "ticker": row["ticker"],
                "rule": rule_name(
                    row.get("rules_primary", "") + " " + row.get("rules_secondary", "")
                ),
                "kalshi_settlement": target,
                "deribit_delivery": delivery,
                "archive": archived,
            }
    return {"date": label, "status": "no verified matching settlement"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/market_study/basis_history.json"))
    parser.add_argument("--start", type=date.fromisoformat, default=date(2024, 10, 7))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 1))
    parser.add_argument("--step-days", type=int, default=7)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.step_days < 1:
        parser.error("--step-days must be positive")
    cutoff = datetime.fromisoformat(get_json(KALSHI + "/historical/cutoff")["market_settled_ts"])
    dates = [
        args.start + timedelta(days=offset)
        for offset in range(0, (args.end - args.start).days + 1, args.step_days)
    ]
    deliveries = delivery_prices("BTC", args.start.isoformat(), args.end.isoformat())
    cache = {}
    if args.out.exists():
        cache = {
            row["date"]: row
            for row in json.loads(args.out.read_text())["rows"]
            if "status" not in row
        }

    def run(day):
        label = day.isoformat()
        if label in cache:
            return cache[label]
        if label not in deliveries:
            return {"date": label, "status": "no Deribit delivery"}
        try:
            return basis_row(day, cutoff, deliveries[label])
        except (OSError, KeyError, ValueError) as exc:
            return {"date": label, "status": f"ERROR: {exc}"}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, dates))
    canonical_write(
        args.out,
        {
            "observed_utc": datetime.now(UTC).isoformat(),
            "sampling_step_days": args.step_days,
            "rows": rows,
        },
    )
    failed = sum(row.get("status", "").startswith("ERROR:") for row in rows)
    print(
        f"{sum('settled_utc' in row for row in rows)} matched observations, {failed} request errors"
    )
    if failed:
        raise SystemExit("Some settlement requests failed. Successful responses have been cached.")


if __name__ == "__main__":
    main()
