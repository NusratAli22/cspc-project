"""Tests for src/stats.py and src/pair_stats.py, and for the matched-pair design."""
import numpy as np
import pandas as pd
import pytest

from pair_stats import compare_pairs, fade_pct, residual_normality
from stats import resistance_correlation, spearman_or_nan

CONDITIONS = pd.read_csv("data/conditions.csv").set_index("battery_id")
PAIRS = pd.read_csv("data/pairs.csv")
COLUMN = {"temperature_C": "ambient_temp_C", "current_A": "discharge_current_A"}


def test_every_cell_in_pairs_exists():
    cells = set(PAIRS["cell_a"]) | set(PAIRS["cell_b"])
    assert cells <= set(CONDITIONS.index)


@pytest.mark.parametrize("i", range(len(PAIRS)))
def test_each_pair_differs_in_exactly_one_condition(i):
    p = PAIRS.iloc[i]
    a, b = CONDITIONS.loc[p["cell_a"]], CONDITIONS.loc[p["cell_b"]]
    tested = COLUMN[p["factor"]]
    assert a[tested] == p["level_a"] and b[tested] == p["level_b"]
    for col in ["ambient_temp_C", "discharge_current_A", "cutoff_voltage_V"]:
        if col != tested:
            assert a[col] == b[col], f"{p['pair_id']}: {col} differs too"


def test_spearman_perfect_and_too_few_points():
    x = np.arange(10)
    rho, p = spearman_or_nan(x, -x ** 2)      # always decreasing -> rho = -1
    assert rho == pytest.approx(-1.0)
    assert np.isnan(spearman_or_nan(x[:3], x[:3])[0])   # 3 points: no answer


def test_resistance_correlation_negative_when_rct_rises():
    n = np.arange(20)
    table = pd.DataFrame({
        "battery_id": "B1", "cycle": n, "capacity_filtered": 2.0 - 0.01 * n,
        "Re": 0.05 + 0.0001 * n, "Rct": 0.07 + 0.001 * n,
        "ambient_temp_C": 24, "discharge_current_A": 2, "cutoff_voltage_V": 2.7,
    })
    out = resistance_correlation(table)
    assert out.loc[0, "rho_Rct"] == pytest.approx(-1.0)


def make_battery(name, rate_pct, cycles=100, seed=0):
    rng = np.random.default_rng(seed)
    n = np.arange(cycles)
    c = 2.0 * (1 - rate_pct / 100 * n) + rng.normal(0, 0.003, cycles)
    return pd.DataFrame({"battery_id": name, "cycle": n + 4, "capacity_filtered": c})


def test_fade_pct_recovers_known_rate():
    n = np.arange(100.0)
    assert fade_pct(n, 2.0 * (1 - 0.002 * n), 2.0) == pytest.approx(0.2)


def test_pair_difference_and_ci():
    table = pd.concat([make_battery("A", 0.10, seed=1), make_battery("B", 0.30, seed=2)])
    pairs = pd.DataFrame([{"pair_id": "X", "factor": "temperature_C", "cell_a": "A",
                           "cell_b": "B", "level_a": 24, "level_b": 43, "cycle_window": 80}])
    row = compare_pairs(table, pairs, n_boot=300).iloc[0]
    assert row["diff_pct"] == pytest.approx(0.20, abs=0.01)
    assert row["diff_ci_low"] < row["diff_pct"] < row["diff_ci_high"]
    assert row["clear_difference"]
    assert row["n_cycles_a"] == 80          # only the first 80 cycles are compared


def test_identical_batteries_show_no_clear_difference():
    table = pd.concat([make_battery("A", 0.2, seed=3), make_battery("B", 0.2, seed=4)])
    pairs = pd.DataFrame([{"pair_id": "Y", "factor": "current_A", "cell_a": "A",
                           "cell_b": "B", "level_a": 1, "level_b": 2, "cycle_window": 100}])
    assert not compare_pairs(table, pairs, n_boot=300).iloc[0]["clear_difference"]


def test_shapiro_on_clean_noise_looks_normal():
    out = residual_normality(make_battery("A", 0.2, cycles=150, seed=5))
    assert out.loc[0, "residuals_normal"]
