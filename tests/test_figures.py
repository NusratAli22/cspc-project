"""Tests for Fig 3 and Table 3: they run on small inputs and contain what they should."""
import pandas as pd

from fig3_rates import fig3_rates
from plots import apply_style
from table3_models import model_table


def small_rates():
    return pd.DataFrame({
        "battery_id": ["B1", "B2", "B3"], "ambient_temp_C": [24, 24, 4],
        "discharge_current_A": [2, 2, 1], "cutoff_voltage_V": [2.7, 2.5, 2.0],
        "fade_pct_per_cycle": [0.2, 0.25, 0.3],
        "fade_ci_low": [0.18, 0.22, 0.25], "fade_ci_high": [0.22, 0.28, 0.35],
    })


def test_fig3_writes_a_pdf(tmp_path):
    apply_style()
    out = tmp_path / "fig3.pdf"
    fig3_rates(small_rates(), out)
    assert out.exists() and out.stat().st_size > 1000


def test_table3_rows_and_best_model_has_zero():
    fits = pd.DataFrame({
        "battery_id": ["B1", "B2"],
        "linear_aic": [-500.0, -300.0], "sqrt_aic": [-480.0, -301.5],
        "exponential_aic": [-490.0, -290.0],
        "best_model": ["linear", "sqrt"], "aic_margin": [10.0, 1.5],
    })
    cond = pd.DataFrame({"battery_id": ["B1", "B2"], "ambient_temp_C": [24, 4],
                         "discharge_current_A": [2, 1]})
    tex = model_table(fits, cond)
    rows = [line for line in tex.splitlines() if line.strip().startswith("B")]
    assert len(rows) == 2
    b1 = next(r for r in rows if r.strip().startswith("B1"))
    assert "0.0" in b1 and "Linear" in b1
    b2 = next(r for r in rows if r.strip().startswith("B2"))
    assert r"$^\ast$" in b2          # margin 1.5 < 2 is marked as a tie
