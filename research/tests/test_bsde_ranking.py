"""Checks for the ranking-contract Deep BSDE code (fast, no training to convergence)."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from research.bsde.ranking import RankingMarket, RankingSolver  # noqa: E402


def two_coins(rho=0.5):
    corr = np.array([[1.0, rho], [rho, 1.0]])
    return RankingMarket(("A", "B"), np.array([0.6, 0.9]), corr, steps=12, hours=24.0)


def exact_two_coin(m, x, tau):
    """P(coin A beats coin B) and its derivative in x_A: a Gaussian difference."""
    va, vb = m.vol
    rho = m.corr[0, 1]
    mean = x[0] - x[1] - (va**2 - vb**2) / 2 * tau
    sd = math.sqrt((va**2 + vb**2 - 2 * rho * va * vb) * tau)
    p = 0.5 * (1 + math.erf(mean / sd / math.sqrt(2)))
    dens = math.exp(-((mean / sd) ** 2) / 2) / (math.sqrt(2 * math.pi) * sd)
    return p, dens


def three_coins():
    corr = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    return RankingMarket(("A", "B", "C"), np.array([0.5, 0.7, 1.0]), corr, steps=12, hours=24.0)


@pytest.mark.parametrize("method", ["conditional_mc", "likelihood_ratio_mc"])
def test_monte_carlo_matches_the_two_coin_closed_form(method):
    m = two_coins()
    x, tau = np.array([0.01, -0.005]), 0.5 * m.maturity
    p, d = getattr(m, method)(x[None], np.array([tau]), 200_000, seed=3)
    exact, dens = exact_two_coin(m, x, tau)
    assert p[0, 0] == pytest.approx(exact, abs=4e-3)
    assert p[0].sum() == pytest.approx(1.0, abs=5e-3)
    # Outcome A gains dens per unit of x_A and loses the same per unit of x_B.
    assert d[0, 0, 0] == pytest.approx(dens, rel=0.05)
    assert d[0, 0, 1] == pytest.approx(-dens, rel=0.05)


def test_conditional_delta_matches_a_finite_difference_of_its_price():
    m = three_coins()
    x, tau = np.array([[0.004, -0.002, 0.001]]), np.array([0.3 * m.maturity])
    _, d = m.conditional_mc(x, tau, 50_000, seed=1)
    h = 1e-4
    for i in range(3):
        bump = h * np.eye(3)[i]
        up, _ = m.conditional_mc(x + bump, tau, 50_000, seed=1)
        down, _ = m.conditional_mc(x - bump, tau, 50_000, seed=1)
        np.testing.assert_allclose((up - down)[0] / (2 * h), d[0, :, i], atol=2e-3)


@pytest.mark.parametrize("grad", [False, True])
def test_solver_prices_and_deltas_respect_the_ranking_identities(grad):
    m = three_coins()
    solver = RankingSolver(m, "mlp", seed=0, grad=grad)
    t = np.array([0.0, 0.4, 0.9]) * m.maturity
    x = np.array([[0.0, 0.0, 0.0], [0.01, -0.02, 0.005], [-0.03, 0.02, 0.01]])
    p, d = solver.evaluate(t, x)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
    # A common move does not change the ranking, and the prices sum to one.
    np.testing.assert_allclose(d.sum(2), 0.0, atol=1e-5)
    np.testing.assert_allclose(d.sum(1), 0.0, atol=1e-5)
    if grad:
        h = 1e-3
        up, _ = solver.evaluate(t, x + h * np.eye(3)[1])
        down, _ = solver.evaluate(t, x - h * np.eye(3)[1])
        np.testing.assert_allclose((up - down) / (2 * h), d[:, :, 1], atol=2e-3)


def test_short_training_moves_prices_towards_the_reference():
    m = three_coins()
    ref, _ = m.conditional_mc(np.zeros((1, 3)), np.array([m.maturity]), 100_000, seed=2)
    solver = RankingSolver(m, "mlp", seed=0)
    before = np.abs(solver.evaluate(np.zeros(1), np.zeros((1, 3)))[0] - ref).sum()
    solver.fit(iterations=150, batch=256, lr=3e-3)
    after = np.abs(solver.evaluate(np.zeros(1), np.zeros((1, 3)))[0] - ref).sum()
    assert after < before
    assert after < 0.05
