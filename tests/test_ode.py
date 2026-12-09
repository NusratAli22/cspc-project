"""Tests for src/ode_model.py: the numerical ODE solution must match the
exact sqrt solution, and fitting must recover known parameters."""
import numpy as np
import pytest

from ode_model import capacity_model, exact_sei, fit_ode, solve_sei


@pytest.mark.parametrize("k, L0", [(0.5, 1.0), (2.0, 0.1), (0.01, 3.0)])
def test_numerical_solution_matches_exact_solution(k, L0):
    n = np.linspace(0, 200, 101)
    assert solve_sei(n, k, L0) == pytest.approx(exact_sei(n, k, L0), rel=1e-6)


def test_sei_only_grows():
    L = solve_sei(np.linspace(0, 100, 51), k=0.5, L0=1.0)
    assert np.all(np.diff(L) > 0)


def test_capacity_starts_at_c0_and_falls():
    n = np.linspace(0, 150, 76)
    c = capacity_model(n, 1.9, 0.02, 5.0)
    assert c[0] == pytest.approx(1.9)
    assert np.all(np.diff(c) < 0)


def test_fit_recovers_known_parameters():
    rng = np.random.default_rng(1)
    n = np.arange(0, 160, dtype=float)
    true = (1.85, 0.03, 10.0)
    c = capacity_model(n, *true) + rng.normal(0, 0.002, n.size)  # small noise
    (c0, beta, n0), aic, rmse = fit_ode(n, c)
    assert c0 == pytest.approx(true[0], abs=0.01)
    assert beta == pytest.approx(true[1], rel=0.2)
    assert rmse < 0.005
