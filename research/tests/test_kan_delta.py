import math

import numpy as np
import pytest
import torch
from research.kan import KANLayer, kan_features, parameter_count
from research.kan_delta import analytic_delta_1d, conditional_reference, summarise
from research.synthetic import CASES, DISCOUNT, RATE, Integrand, analytic_1d, fit, monte_carlo
from scipy.special import ndtr


def test_spline_basis_is_a_partition_of_unity_inside_the_span_and_zero_outside():
    layer = KANLayer(2, 3)
    inside = layer.basis(torch.linspace(-1.99, 1.99, 200)[:, None].expand(-1, 2))
    assert inside.shape == (200, 2, 8)
    np.testing.assert_allclose(inside.sum(-1).numpy(), 1.0, atol=1e-6)
    assert (inside >= 0).all()
    assert float(layer.basis(torch.tensor([[-2.5, 2.5]])).abs().sum()) == 0.0


def test_kan_layer_trains_on_a_smooth_target():
    torch.manual_seed(0)
    net = torch.nn.Sequential(kan_features(1, 6), torch.nn.Linear(6, 1))
    x = torch.linspace(-1.5, 1.5, 256)[:, None]
    y = torch.sin(3 * x)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.02)
    for _ in range(400):
        optimizer.zero_grad()
        loss = (net(x) - y).square().mean()
        loss.backward()
        optimizer.step()
    assert loss.item() < 1e-3


def test_architectures_have_matched_parameter_counts():
    counts = {arch: parameter_count(Integrand(CASES[10], True, arch)) for arch in ("mlp", "kan")}
    assert abs(counts["kan"] - counts["mlp"]) / counts["mlp"] < 0.05
    with pytest.raises(ValueError):
        Integrand(CASES[10], True, "cnn")


def test_reference_deltas():
    # One dimension: closed forms agree with a finite difference of the Black-Scholes price.
    def price(s0, binary):
        d2 = (math.log(s0 / 100) + RATE - 0.02) / 0.2
        return DISCOUNT * ndtr(d2) if binary else s0 * ndtr(d2 + 0.2) - 100 * DISCOUNT * ndtr(d2)

    for binary in (False, True):
        fd = (price(100.01, binary) - price(99.99, binary)) / 0.02
        assert analytic_delta_1d(binary) == pytest.approx(fd, rel=1e-6)
        assert price(100, binary) == pytest.approx(analytic_1d(binary))

    # Baskets: the conditional estimator agrees with plain Monte Carlo on price.
    for binary in (False, True):
        ref, ref_se, delta, _ = conditional_reference(CASES[10], binary, 40_000, 3)
        plain, plain_se = monte_carlo(CASES[10], binary, 60_000, 4)
        assert abs(ref - plain) < 4 * math.hypot(ref_se, plain_se)
        assert delta > 0
        assert ref_se < plain_se  # conditioning removes the common-shock noise


@pytest.mark.parametrize("arch", ["mlp", "kan"])
def test_fit_reports_a_delta_for_each_architecture(arch):
    out = fit(CASES[1], False, 150, 128, 512, 230, arch=arch, with_delta=True)
    assert out["delta_common"] is None  # no common factor in one dimension
    assert out["delta_private"] == pytest.approx(analytic_delta_1d(False), abs=0.15)
    assert abs(out["learned_price"] - analytic_1d(False)) < 0.5
    baseline = fit(CASES[1], False, 5, 32, 64, 230)
    assert "delta_private" not in baseline  # default output is unchanged


def test_summary_groups_by_case_and_architecture():
    rows = [
        {
            "dimension": 1,
            "payoff": "call",
            "arch": arch,
            "parameters": 1,
            "reference_price": 10.0,
            "reference_delta": 0.5,
            "price_abs_error": err,
            "delta_abs_error": err / 10,
            "delta_from_common": None,
            "hedged_to_unhedged_sd": 0.2,
            "fit_seconds": 1.0,
        }
        for arch in ("mlp", "kan")
        for err in (0.1, 0.3)
    ]
    summary = summarise(rows)
    assert [s["arch"] for s in summary] == ["kan", "mlp"]
    assert summary[0]["price_mae"] == pytest.approx(0.2)
    assert summary[0]["delta_relative_mae"] == pytest.approx(0.04)
    assert summary[0]["delta_common_mae"] is None


def test_time_dependent_references_and_delta_readout():
    from research.kan_interpret import black_scholes_delta

    for binary in (False, True):
        assert black_scholes_delta(100.0, 0.0, binary) == pytest.approx(analytic_delta_1d(binary))
    at_zero = conditional_reference(CASES[10], False, 20_000, 3)
    assert conditional_reference(CASES[10], False, 20_000, 3, start=0.0) == at_zero
    later = conditional_reference(CASES[10], False, 20_000, 3, start=0.9)
    assert later[0] < at_zero[0]  # less time value
    assert 0.5 < later[2] < at_zero[2]  # at-the-money delta falls towards one half

    net = Integrand(CASES[10], False, "kan")
    with torch.no_grad():
        assert net.total_delta(0) == net.initial_delta()
        assert net.total_delta(25, 0.1) != net.total_delta(0)
