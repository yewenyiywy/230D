"""Audit the extended studies' settlement, timing and payoff invariants."""

import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from research.extensions import collect_spx
from research.extensions.rank import event_features, last_trade, market_mark, simulate

ROOT = Path("data/extensions")
RESULTS = Path("empirical_results/extensions")


def test_rank_payoff_and_public_quotes_only_look_backward():
    scores = simulate(np.zeros(3), np.zeros(3), np.eye(3), np.zeros((100, 3)), weight=0.75, days=5)
    np.testing.assert_array_equal(scores, [1, 0, 0])
    rows = [{"t": 9, "p": 0.3}, {"t": 11, "p": 0.9}]
    assert market_mark({"history": rows}, 10) == 0.3
    prints = [
        {"outcome": "No", "timestamp": 9, "price": 0.7},
        {"outcome": "Yes", "timestamp": 11, "price": 0.9},
    ]
    assert last_trade(prints, 10) == pytest.approx(0.3)


@pytest.mark.parametrize("archived, prefix", [(False, "/markets"), (True, "/historical/markets")])
def test_spx_market_discovery_follows_archive_cutoff(monkeypatch, archived, prefix):
    def fake_response(url, **params):
        assert url == collect_spx.KALSHI + prefix
        assert params["event_ticker"] == "KXINXU-26NOV19H1600"
        return {"markets": [{"ticker": "example"}]}

    monkeypatch.setattr(collect_spx, "get_json", fake_response)
    assert collect_spx.event_markets("KXINXU", date(2026, 11, 19), archived) == [
        {"ticker": "example"}
    ]


@pytest.mark.skipif(not ROOT.exists(), reason="no frozen extension inputs")
def test_spx_settlements_and_quote_clock():
    quotes = pd.read_csv(RESULTS / "spx_prices.csv")
    assert quotes["settlement_match"].all()
    assert set(quotes["type"]) == {"digital", "range"}
    assert len(quotes) == sum(
        len(json.loads(p.read_text())["contracts"]) for p in (ROOT / "spx").glob("20*.json")
    )
    pre_decision = quotes[quotes["candle_utc"].notna()]
    assert pre_decision["quote_lag_seconds"].between(0, 1859).all()
    for col in ("flat", "svi", "neural", "lower", "upper"):
        assert quotes[col].dropna().between(0, 1).all()
    assert quotes[quotes["split"].eq("holdout")]["two_sided"].any()
    for panel in (ROOT / "spx").glob("20*.json"):
        row = json.loads(panel.read_text())
        assert datetime.fromisoformat(row["quote_utc"]) < datetime.fromisoformat(row["expiry"])
        day = datetime.fromisoformat(row["expiry"]).strftime("%y%m%d")
        assert all(entry["contract_symbol"].startswith(f"SPXW{day}") for entry in row["book"])


@pytest.mark.skipif(not ROOT.exists(), reason="no frozen extension inputs")
def test_rank_probabilities_and_settled_payouts():
    quotes = pd.read_csv(RESULTS / "ranking_prices.csv")
    assert len(quotes) == 16 * len(list((ROOT / "ranking").glob("20*.json")))
    assert set(quotes["horizon"]) == {"5d", "6h"}
    assert quotes.groupby(["week", "horizon"])["yes"].sum().eq(1).all()
    p = quotes.groupby(["week", "horizon"])[
        ["hybrid", "historical", "zero_correlation", "full_historical_correlation"]
    ].sum()
    np.testing.assert_allclose(p, 1.0)
    for file in (ROOT / "ranking").glob("20*.json"):
        event = json.loads(file.read_text())
        keys = sorted(event["products"])
        for horizon in ("5d", "6h"):
            actual = event_features(event, keys, horizon)[0]
            hit = quotes[(quotes["week"] == event["week"]) & (quotes["horizon"] == horizon)]
            assert hit.loc[hit["yes"].eq(1), "asset"].item() == actual
