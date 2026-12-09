"""Test for Fig 5: it is drawn from a small synthetic battery and its fit."""
import numpy as np
import pandas as pd

from fig5_ode import fig5_ode
from ode_model import capacity_model
from plots import apply_style


def test_fig5_writes_a_pdf(tmp_path):
    apply_style()
    n = np.arange(60, dtype=float)
    rows, fits = [], []
    for b in ["A", "B", "C", "D"]:
        c = capacity_model(n, 1.9, 0.03, 5.0)
        rows.append(pd.DataFrame({"battery_id": b, "cycle": n + 4, "capacity_filtered": c,
                                  "ambient_temp_C": 24, "discharge_current_A": 2}))
        fits.append({"battery_id": b, "c0": 1.9, "beta": 0.03, "n0": 5.0, "rmse_Ah": 0.0})
    out = tmp_path / "fig5.pdf"
    fig5_ode(pd.concat(rows), pd.DataFrame(fits), out, examples=("A", "B", "C", "D"))
    assert out.exists() and out.stat().st_size > 1000
