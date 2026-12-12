"""Tests for Table 2 (matched pairs) and Fig 4 (resistance and Q-Q plot)."""
import numpy as np
import pandas as pd

from fig4_resistance import fig4_resistance, residuals
from plots import apply_style
from table2_pairs import pairs_table, signed


def small_comparison():
    return pd.DataFrame({
        "pair_id": ["T1", "C1"], "factor": ["temperature_C", "current_A"],
        "cell_a": ["B0033", "B0045"], "cell_b": ["B0029", "B0053"],
        "level_a": [24, 1], "level_b": [43, 2],
        "fade_a_pct": [0.09, 0.42], "fade_b_pct": [0.30, 0.10],
        "diff_pct": [0.21, -0.33], "diff_ci_low": [0.10, -0.40], "diff_ci_high": [0.31, 0.05],
        "clear_difference": [True, False],
    })


def test_signed_format():
    assert signed(0.207) == "+0.21"
    assert signed(-0.126) == "$-$0.13"


def test_table2_one_row_per_pair_and_bold_only_when_clear():
    tex = pairs_table(small_comparison())
    rows = [line for line in tex.splitlines() if line.strip()[:1] in ("T", "C")]
    assert len(rows) == 2
    assert r"\textbf{" in rows[0]          # T1: CI excludes zero
    assert r"\textbf{" not in rows[1]      # C1: CI includes zero
    assert "33/29" in rows[0]


def synthetic_table():
    rng = np.random.default_rng(0)
    parts = []
    for b in ["A", "B", "C", "D"]:
        n = np.arange(80)
        cap = 1.9 - 0.004 * n + rng.normal(0, 0.003, n.size)
        parts.append(pd.DataFrame({
            "battery_id": b, "cycle": n + 4, "capacity_filtered": cap,
            "Rct": 0.07 + 0.0005 * n, "ambient_temp_C": 24, "discharge_current_A": 2}))
    return pd.concat(parts)


def test_residuals_are_small_for_a_clean_line():
    r = residuals(synthetic_table(), "A")
    assert np.abs(r).max() < 0.02 and abs(r.mean()) < 1e-3


def test_fig4_writes_a_pdf(tmp_path):
    apply_style()
    out = tmp_path / "fig4.pdf"
    normality = pd.DataFrame({"battery_id": ["A", "B"], "shapiro_p": [0.4, 0.001]})
    fig4_resistance(synthetic_table(), normality, out,
                    rct_examples=[("A", "#257de0", "o"), ("B", "#f47230", "s")],
                    qq_examples=[("A", "#257de0", "o"), ("B", "#f47230", "s")])
    assert out.exists() and out.stat().st_size > 1000
