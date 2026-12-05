from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from research.basket import scenario
from research.collect import decision_and_expiry
from research.collect_basis import rule_name
from research.digital_bsde import train
from research.empirical import State, paper_hedge, prior_basis, quote_close
from research.synthetic import CASES, analytic_1d, monte_carlo
from scipy.special import ndtr

from derivkit.replicate import OptionChain


def test_monte_carlo_1d_exact_prices():
    for binary in (True, False):
        estimate, se = monte_carlo(CASES[1], binary, 120_000, 12)
        assert abs(estimate - analytic_1d(binary)) <= 4 * se
    assert CASES[100].variance(1) == pytest.approx(0.04125)


def test_cash_or_nothing_curve_and_independent_joint_event():
    chain = OptionChain(np.array([100.0]), np.array([1.0]), np.array([2.0]))
    state = State(chain, 100, 100, 0.4, None, (90, 110), 5, 1.0)
    np.testing.assert_array_equal(
        state.flat_digital([80, 100, 120]), ndtr(state.standardized_moneyness([80, 100, 120]))
    )
    normals = np.random.default_rng(32).standard_normal((2, 120_000))
    basket = scenario(np.array([100, 100]), np.array([100, 100]), [0.4, 0.5], normals, 0, 0)
    assert basket["joint_event_price"] == pytest.approx(
        basket["independence_analytic_joint"], abs=0.005
    )


def test_basis_only_uses_earlier_matching_rule():
    decision, _ = decision_and_expiry(datetime(2026, 9, 1, tzinfo=UTC).date())
    prior = [
        ("2026-08-01T08:06:00+00:00", "simple-mean"),
        ("2026-06-01T08:06:00+00:00", "trimmed-mean"),
        ("2026-09-01T07:30:00+00:00", "simple-mean"),
        ("2026-09-01T08:06:00+00:00", "simple-mean"),
        ("2026-01-01T08:06:00+00:00", "simple-mean"),
    ]
    history = [
        dict(settled_utc=timestamp, rule=rule, kalshi_settlement=101, deribit_delivery=100)
        for timestamp, rule in prior
    ]
    np.testing.assert_allclose(prior_basis(history, decision, "simple-mean"), [0.01])
    assert rule_name("Simple average of sixty seconds") == "simple-mean"
    assert (
        rule_name("Discard the highest and lowest observations before averaging") == "trimmed-mean"
    )
    assert len(prior_basis(history, decision, "unspecified")) == 0


def test_archived_and_live_candle_units():
    for candle in (
        {"yes_bid": {"close": "0.3100"}},
        {"yes_bid_dollars": {"close_dollars": "0.3100"}},
        {"yes_bid": {"close": 31}},
    ):
        assert quote_close(candle, "yes_bid") == 0.31
    assert quote_close(None, "yes_bid") is None


def test_sell_yes_paper_hedge_payout_accounting():
    chain = OptionChain(np.array([90, 100]), np.array([3.5, 1.0]), np.array([4.0, 1.5]))
    row = {
        "disjoint_quote_band": True,
        "deribit_delivery": 95.0,
        "call_spread_upper": 0.3,
        "upper_k1": 90.0,
        "upper_k2": 100.0,
        "bid": 0.5,
        "spot": 95.0,
        "yes": 1,
    }
    side, edge, gross, net = paper_hedge(row, chain)
    assert side == "sell_yes"
    assert edge > 0
    assert gross == pytest.approx(-0.3)
    assert net < gross


def test_neural_digital_is_monotone_and_bounded():
    import torch

    net = train(4, 3, 8, 230)
    with torch.no_grad():
        values = net.price(torch.linspace(-8, 8, 300))
    assert torch.all(values.diff() >= 0)
    assert torch.all((values >= 0) & (values <= 1))


@pytest.mark.skipif(
    not Path("data/market_study/panels/2026-09-01.json").exists(),
    reason="bundled real panel absent",
)
def test_collected_quotes_and_labels_are_point_in_time():
    import json

    panel = json.loads(Path("data/market_study/panels/2026-09-01.json").read_text())
    decision = datetime.fromisoformat(panel["decision_utc"])
    expiry = datetime.fromisoformat(panel["expiry_utc"])
    assert decision < expiry
    for entry in panel["options"]:
        assert datetime.fromisoformat(entry["received_utc"]) < decision
        assert entry["data"]["timestamp"] < 1000 * decision.timestamp()
    for entry in panel["targets"]:
        assert entry["candle"]["end_period_ts"] == decision.timestamp()
        assert datetime.fromisoformat(entry["market"]["close_time"]) == expiry
        assert quote_close(entry["candle"], "yes_ask") is not None
