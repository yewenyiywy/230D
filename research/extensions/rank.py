"""Price each $1 outcome of a Polymarket weekly best-performing-coin event."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from research.collect import canonical_write

HOLDOUT = "2026-11-02"
HOURS_YEAR = 365 * 24


def winner_from_candles(values, names):
    returns = {
        asset: (100 * (Decimal(rows[-1][2]) / Decimal(rows[0][1]) - 1)).quantize(
            Decimal(".01"), rounding=ROUND_HALF_UP
        )
        for asset, rows in values.items()
    }
    return min(returns, key=lambda asset: (-returns[asset], names[asset])), returns


def event_features(event, assets, horizon):
    start, asof, end = (
        int(datetime.fromisoformat(event[key]).timestamp() * 1000)
        for key in ("start", "asof" if horizon == "5d" else "late_asof", "end")
    )
    rows = event["candles"]
    weekly = {k: [obs for obs in rows[k] if start <= obs[0] < end] for k in assets}
    if any(len(values) != 168 for values in weekly.values()):
        raise ValueError("settlement source does not cover all 168 hourly candles")
    if any(values[0][0] != start or values[-1][3] != end - 1 for values in weekly.values()):
        raise ValueError("week boundaries are incomplete")
    names = {asset: event["products"][asset]["label"] for asset in assets}
    actual, returns = winner_from_candles(weekly, names)
    resolved = [
        asset
        for asset in assets
        if float(
            event["products"][asset]["outcome_prices"][
                event["products"][asset]["outcomes"].index("Yes")
            ]
        )
        == 1
    ]
    if resolved != [actual]:
        raise ValueError(f"Binance winner {actual} differs from Polymarket payout {resolved}")
    closes = (
        pd.DataFrame(
            {
                k: pd.Series(
                    {v[3]: float(v[2]) for v in rows[k] if asof - 28 * 86_400_000 <= v[3] < asof}
                )
                for k in assets
            }
        )
        .sort_index()
        .dropna()
    )
    if len(closes) < 24 * 24 or closes.index[-1] != asof - 1:
        raise ValueError("insufficient aligned Binance observations at cutoff")
    log_returns = np.log(closes).diff()
    log_returns = log_returns.loc[closes.index.to_series().diff() == 3_600_000]
    if len(log_returns) < 24 * 24:
        raise ValueError("insufficient uninterrupted one-hour returns")
    week_open = np.array([float(weekly[k][0][1]) for k in assets])
    running = np.log(closes.iloc[-1].to_numpy() / week_open)
    hist_vol = log_returns.std().to_numpy() * np.sqrt(HOURS_YEAR)
    vols = hist_vol.copy()
    sources = {}
    for i, asset in enumerate(assets):
        option_records = event["option_trades" if horizon == "5d" else "late_option_trades"]
        option = option_records.get(asset) or {}
        prints = [row for row in option.get("matches", []) if row["timestamp"] < asof]
        for_deribit = [row for row in prints if row.get("iv")]
        if len(for_deribit) >= 2 and not option.get("truncated", False):
            best = min(row["expiry_distance_days"] for row in for_deribit)
            nearby = {
                row["instrument_name"]: row["iv"]
                for row in sorted(for_deribit, key=lambda row: row["timestamp"])
                if row["expiry_distance_days"] == best
            }
            if len(nearby) >= 2:
                vols[i] = np.median(list(nearby.values())) / 100
                sources[asset] = f"Deribit trade IV ({len(nearby)} symbols)"
                continue
        sources[asset] = "Binance realized volatility"
    return actual, returns, running, hist_vol, vols, log_returns.corr().to_numpy(), sources


def simulate(running, vol, correlation, normal, weight, days):
    shrunk = weight * correlation + (1 - weight) * np.eye(len(vol))
    shocks = normal @ np.linalg.cholesky(shrunk).T
    stdev = vol * np.sqrt(days / 365)
    value = np.round(100 * np.expm1(running - stdev**2 / 2 + shocks * stdev), 2)
    return np.bincount(np.argmax(value, axis=1), minlength=len(vol)) / len(normal)


def market_mark(record, cutoff):
    eligible = [row for row in record["history"] if 0 <= cutoff - row["t"] <= 3 * 3600]
    if not eligible:
        return np.nan
    return float(max(eligible, key=lambda row: row["t"])["p"])


def last_trade(rows, cutoff):
    eligible = [
        row
        for row in rows
        if row["outcome"] in {"Yes", "No"} and 0 <= cutoff - row["timestamp"] <= 24 * 3600
    ]
    if not eligible:
        return np.nan
    print_ = max(eligible, key=lambda row: row["timestamp"])
    p = float(print_["price"])
    return p if print_["outcome"] == "Yes" else 1 - p


def score(rows):
    sums = rows.groupby("week")["sampled_clob_price"].agg(["sum", "count"])
    coherent = sums[(sums["count"] == 8) & sums["sum"].between(0.8, 1.2)]["sum"]
    comparison = rows[rows["week"].isin(coherent.index)].copy()
    total = comparison["week"].map(coherent.to_dict()).to_numpy(dtype=float)
    comparison["market_p"] = comparison["sampled_clob_price"].to_numpy(dtype=float) / total
    trade_rows = rows[rows["recent_trade"].notna()]
    results = {
        "weeks": int(rows["week"].nunique()),
        "options_anchored_coin_weeks": int(rows["vol_source"].str.startswith("Deribit").sum()),
        "archived_price_count": int(rows["sampled_clob_price"].notna().sum()),
        "coherent_comparison_weeks": len(coherent),
        "trade_matched_outcomes": len(trade_rows),
        "trade_matched_weeks": trade_rows["week"].nunique(),
        "market_total_by_week": {k: float(v) for k, v in sums["sum"].items()},
    }
    for model in ("hybrid", "historical", "uniform"):
        p = rows[model]
        model_report = {
            "multiclass_brier": float(((p - rows["yes"]) ** 2).groupby(rows["week"]).sum().mean()),
            "log_loss": float(-np.log(p[rows["yes"] == 1].clip(1e-6)).mean()),
        }
        if model != "uniform":
            leaders = rows.loc[rows.groupby("week")[model].idxmax()]
            model_report["winners_called"] = int(leaders["yes"].sum())
        model_report["coherent_clob_mae_cents"] = (
            float(100 * (comparison[model] - comparison["market_p"]).abs().mean())
            if not comparison.empty
            else None
        )
        model_report["actual_trade_mae_cents"] = (
            float(100 * (trade_rows[model] - trade_rows["recent_trade"]).abs().mean())
            if not trade_rows.empty
            else None
        )
        results[model] = model_report
    results["current_leader_winners_called"] = int(
        rows.loc[rows.groupby("week")["running_return"].idxmax(), "yes"].sum()
    )
    return results


def price_week(event, horizon, normal):
    assets = sorted(event["products"], key=lambda asset: event["products"][asset]["label"])
    actual, returns, running, historical_vol, hybrid_vol, corr, sources = event_features(
        event, assets, horizon
    )
    cutoff = datetime.fromisoformat(event["asof" if horizon == "5d" else "late_asof"]).timestamp()
    end = datetime.fromisoformat(event["end"]).timestamp()
    days = (end - cutoff) / 86400
    hybrid = simulate(running, hybrid_vol, corr, normal, 0.75, days)
    historical = simulate(running, historical_vol, corr, normal, 0.75, days)
    low = simulate(running, hybrid_vol, corr, normal, 0.0, days)
    full = simulate(running, hybrid_vol, corr, normal, 1.0, days)
    for i, asset in enumerate(assets):
        yield {
            "week": event["week"],
            "split": "holdout" if event["week"] >= HOLDOUT else "development",
            "horizon": horizon,
            "asof_utc": datetime.fromtimestamp(cutoff, UTC).isoformat(),
            "market": event["market"],
            "asset": asset,
            "yes": int(asset == actual),
            "running_return": float(np.expm1(running[i])),
            "final_pct": float(returns[asset]),
            "vol_source": sources[asset],
            "hybrid_vol": hybrid_vol[i],
            "historical_vol": historical_vol[i],
            "hybrid": hybrid[i],
            "historical": historical[i],
            "uniform": 1 / len(assets),
            "zero_correlation": low[i],
            "full_historical_correlation": full[i],
            "sampled_clob_price": market_mark(event["market_prices"][asset], cutoff),
            "recent_trade": last_trade(event.get("predecision_trades", {}).get(asset, []), cutoff),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/extensions/ranking"))
    parser.add_argument("--out", type=Path, default=Path("empirical_results/extensions"))
    args = parser.parse_args()
    rows, skipped = [], {}
    normal = np.random.default_rng(230).standard_normal((160_000, 8))
    for file in sorted(args.data.glob("20*.json")):
        event = json.loads(file.read_text())
        for horizon in ("5d", "6h"):
            try:
                rows.extend(price_week(event, horizon, normal))
            except (ValueError, KeyError) as exc:
                skipped[f"{event['week']}_{horizon}"] = str(exc)
    if not rows:
        parser.error(f"no complete settled events: {skipped}")
    frame = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "ranking_prices.csv", index=False)
    result = {
        "holdout_start": HOLDOUT,
        "paths": len(normal),
        "skipped": skipped,
        "results": {
            f"{split}_{horizon}": score(group)
            for (split, horizon), group in frame.groupby(["split", "horizon"])
        },
    }
    canonical_write(args.out / "ranking_summary.json", result)
    print(json.dumps({key: row["weeks"] for key, row in result["results"].items()}))


if __name__ == "__main__":
    main()
