"""Fade and resistance-growth rates per battery, with bootstrap confidence intervals.

For each battery a straight line is fitted to
    capacity vs cycle   -> fade rate, as % of the starting capacity per cycle
    Re vs cycle         -> electrolyte-resistance growth, in milliohm per cycle
    Rct vs cycle        -> charge-transfer-resistance growth, in milliohm per cycle

The 95% confidence interval comes from a bootstrap: resample the (cycle, value)
points with replacement 1000 times, refit the slope each time, and take the
2.5th and 97.5th percentiles of those slopes. A fixed random seed keeps the
numbers identical on every run.

Usage:
    python src/rates.py results/filtered_cycles.csv results/fade_rates.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = ["ambient_temp_C", "discharge_current_A", "cutoff_voltage_V"]


def slope(x, y):
    """Least-squares slope of y against x."""
    return np.polyfit(x, y, 1)[0]


def bootstrap_slope(x, y, n_boot=1000, seed=0, ci=95):
    """Slope of y vs x and its bootstrap confidence interval (lo, hi)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    # each row of idx is one resample: len(x) points drawn with replacement
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    xs, ys = x[idx], y[idx]
    xc = xs - xs.mean(axis=1, keepdims=True)
    yc = ys - ys.mean(axis=1, keepdims=True)
    denom = (xc ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (xc * yc).sum(axis=1) / denom   # slope of every resample at once
    tail = (100 - ci) / 2
    lo, hi = np.nanpercentile(boot, [tail, 100 - tail])
    return slope(x, y), lo, hi


def battery_rates(s, n_boot=1000, seed=0, min_points=5):
    """All rates for one battery (rows of one battery, any order)."""
    s = s.sort_values("cycle")
    n = (s["cycle"] - s["cycle"].iloc[0]).to_numpy(dtype=float)
    c = s["capacity_filtered"].to_numpy(dtype=float)
    c_start = np.median(c[:5])               # reference capacity at the start
    row = {}
    k, lo, hi = bootstrap_slope(n, c, n_boot, seed)
    # capacity falls, so the slope is negative; report fade as a positive %
    row["fade_pct_per_cycle"] = -100 * k / c_start
    row["fade_ci_low"] = -100 * hi / c_start
    row["fade_ci_high"] = -100 * lo / c_start
    for r in ["Re", "Rct"]:
        ok = s[["cycle", r]].dropna()
        row[f"n_{r}"] = len(ok)
        if len(ok) >= min_points:
            x = (ok["cycle"] - s["cycle"].iloc[0]).to_numpy(dtype=float)
            k, lo, hi = bootstrap_slope(x, ok[r].to_numpy(dtype=float), n_boot, seed)
            row[f"{r}_mohm_per_cycle"] = 1000 * k
            row[f"{r}_ci_low"], row[f"{r}_ci_high"] = 1000 * lo, 1000 * hi
        else:
            row[f"{r}_mohm_per_cycle"] = np.nan
            row[f"{r}_ci_low"] = row[f"{r}_ci_high"] = np.nan
    return row


def all_rates(table, n_boot=1000, seed=0):
    """One row per battery with its test conditions and all rates."""
    rows = []
    for battery, s in table.groupby("battery_id"):
        row = {"battery_id": battery}
        row.update(s[CONDITIONS].iloc[0].to_dict())
        row["n_cycles"] = len(s)
        row.update(battery_rates(s, n_boot, seed))
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    in_path, out_path = sys.argv[1:3]
    table = pd.read_csv(in_path)
    out = all_rates(table)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    sure = (out["fade_ci_low"] > 0).sum()
    print(f"Saved rates for {len(out)} batteries; "
          f"fade clearly above zero (95% CI) for {sure}")
