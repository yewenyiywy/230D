"""Checks for the static/dynamic Deep BSDE experiment code (fast, no training to convergence)."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from research.bsde.market import Basket  # noqa: E402
from research.bsde.nets import KAN  # noqa: E402
from research.bsde.solver import Solver  # noqa: E402


def black_scholes_call(s, k, r, sigma, t):
    d1 = (math.log(s / k) + (r + sigma**2 / 2) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    n = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))  # noqa: E731
    return s * n(d1) - k * math.exp(-r * t) * n(d2), n(d1)


def test_geometric_exact_reduces_to_black_scholes_in_one_dimension():
    m = Basket(1, payoff="geometric")
    value, delta = m.geometric_exact(np.zeros(1), np.array(1.0))
    bs, bs_delta = black_scholes_call(100, 100, 0.05, 0.2, 1.0)
    assert value == pytest.approx(bs, abs=1e-10)
    assert delta[0] == pytest.approx(bs_delta, abs=1e-10)


@pytest.mark.parametrize("d", [5, 20])
def test_monte_carlo_matches_exact_geometric_price_and_delta(d):
    m = Basket(d, payoff="geometric")
    r = m.monte_carlo(200_000, seed=1)
    value, delta = m.geometric_exact(np.zeros(d), np.array(1.0))
    assert abs(r["price"] - value) < 4 * r["price_se"]
    assert abs(r["delta"] - delta.mean()) < 4 * r["delta_se"] + 1e-6


@pytest.mark.parametrize("stepped", [False, True])
def test_nested_monte_carlo_is_unbiased_at_future_nodes(stepped):
    m = Basket(10, payoff="geometric")
    paths = m.paths_numpy(50, np.random.default_rng(0))
    times = np.tile(np.arange(m.steps) * m.dt, 50)
    states = paths[:, :-1].reshape(-1, 10)
    v, dl = m.nested_monte_carlo(states, m.maturity - times, 2000, seed=3, stepped=stepped)
    ev, ed = m.geometric_exact(states, m.maturity - times)
    assert abs((v - ev).mean()) < 0.02
    assert np.sqrt(((dl - ed) ** 2).sum() / (ed**2).sum()) < 0.03


def test_kan_is_differentiable_in_its_inputs():
    net = KAN(4)
    z = torch.randn(32, 4, requires_grad=True)
    (g,) = torch.autograd.grad(net(z).sum(), z, create_graph=True)
    assert torch.isfinite(g).all() and g.abs().sum() > 0
    (h,) = torch.autograd.grad(g.sum(), z)
    assert torch.isfinite(h).all()


@pytest.mark.parametrize("kind", ["mlp", "kan"])
def test_short_training_moves_price_towards_the_exact_value(kind):
    m = Basket(2, payoff="geometric")
    exact = float(m.geometric_exact(np.zeros(2), np.array(1.0))[0])
    solver = Solver(m, kind, seed=0)
    before = abs(solver.price_today()[0] - exact)
    solver.fit(iterations=150, batch=128)
    after = abs(solver.price_today()[0] - exact)
    assert after < before and after < 1.5

