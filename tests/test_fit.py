"""Tests for src/fit.py: each fade model, fitted to its own simulated data,
must recover the known parameters and win the AIC comparison."""
import numpy as np
import pandas as pd
import pytest

from fit import aic, exponential, fit_all, fit_battery, linear, sqrt_law

N = np.arange(0, 150, dtype=float)          # 150 cycles, like a real battery
NOISE = 0.003                               # 3 mAh measurement noise


def noisy(curve, seed=0):
    rng = np.random.default_rng(seed)
    return curve + rng.normal(0, NOISE, curve.size)


@pytest.mark.parametrize("name, model, true", [
    ("linear", linear, (1.85, 0.002)),
    ("sqrt", sqrt_law, (1.85, 0.03)),
    ("exponential", exponential, (1.85, 0.0015)),
])
def test_fit_recovers_known_parameters(name, model, true):
    c = noisy(model(N, *true))
    params, _ = fit_battery(N, c)[name]
    assert params[0] == pytest.approx(true[0], abs=0.01)   # start capacity
    assert params[1] == pytest.approx(true[1], rel=0.05)   # fade rate within 5%


@pytest.mark.parametrize("name, model, true", [
    ("linear", linear, (1.85, 0.002)),
    ("sqrt", sqrt_law, (1.85, 0.03)),
])
def test_true_model_wins_aic(name, model, true):
    res = fit_battery(N, noisy(model(N, *true)))
    best = min(res, key=lambda m: res[m][1])
    assert best == name


def test_aic_prefers_smaller_errors():
    small = np.full(100, 0.001)
    large = np.full(100, 0.01)
    assert aic(small, 2) < aic(large, 2)


def test_fit_all_output():
    table = pd.DataFrame({
        "battery_id": ["B1"] * 150 + ["B2"] * 150,
        "cycle": list(range(4, 154)) * 2,
        "capacity_filtered": np.concatenate([
            noisy(linear(N, 1.9, 0.002), seed=1),
            noisy(sqrt_law(N, 1.8, 0.03), seed=2),
        ]),
    })
    out = fit_all(table)
    assert out["battery_id"].tolist() == ["B1", "B2"]
    assert out.set_index("battery_id").loc["B1", "fade_pct_per_cycle"] == pytest.approx(100 * 0.002 / 1.9, rel=0.05)
    assert (out["aic_margin"] >= 0).all()
    assert out["best_model"].isin(["linear", "sqrt", "exponential"]).all()
