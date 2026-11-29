"""Statistics on the cleaned battery data.

Part 1: does internal resistance track capacity fade?
For every battery, the Spearman rank correlation between capacity and
each resistance (Re = electrolyte resistance, Rct = charge-transfer
resistance). Spearman only assumes "when one goes up, the other goes
down", not a straight line, so it suits curved fade.

Usage:
    python src/stats.py results/filtered_cycles.csv results/resistance_correlation.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CONDITIONS = ["ambient_temp_C", "discharge_current_A", "cutoff_voltage_V"]


def spearman_or_nan(x, y, min_points=5):
    """Spearman rho and p-value, or NaN when there are too few points to trust."""
    if len(x) < min_points:
        return np.nan, np.nan
    result = spearmanr(x, y)
    return result.statistic, result.pvalue


def resistance_correlation(table, min_points=5):
    """One row per battery: how strongly Re and Rct move with capacity."""
    rows = []
    for battery, s in table.groupby("battery_id"):
        row = {"battery_id": battery}
        row.update(s[CONDITIONS].iloc[0].to_dict())   # test conditions, for context
        for r in ["Re", "Rct"]:
            # only cycles that have an impedance measurement
            both = s[[r, "capacity_filtered"]].dropna()
            rho, p = spearman_or_nan(both[r], both["capacity_filtered"], min_points)
            row[f"n_{r}"] = len(both)
            row[f"rho_{r}"] = rho
            row[f"p_{r}"] = p
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    in_path, out_path = sys.argv[1:3]
    table = pd.read_csv(in_path)
    out = resistance_correlation(table)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    strong = (out["rho_Rct"] < -0.5).sum()
    print(f"Saved correlations for {len(out)} batteries; "
          f"{strong} show a strong negative capacity-Rct correlation (rho < -0.5)")
