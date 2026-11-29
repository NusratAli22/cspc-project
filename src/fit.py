"""Fit capacity-fade models to every battery and compare them.

Three two-parameter models of capacity C (Ah) against cycle n
(n counted from the first clean cycle, so n = 0 at the start):

    linear       C = C0 - a*n            constant loss per cycle
    sqrt         C = C0 - b*sqrt(n)      SEI growth (diffusion through the film)
    exponential  C = C0 * exp(-c*n)      loss proportional to what is left

Each model has 2 parameters, so they are compared fairly with AIC
(lower AIC = better balance of fit quality and simplicity).

Usage:
    python src/fit.py results/filtered_cycles.csv results/fade_fits.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


def linear(n, c0, a):
    return c0 - a * n


def sqrt_law(n, c0, b):
    return c0 - b * np.sqrt(n)


def exponential(n, c0, c):
    return c0 * np.exp(-c * n)


MODELS = {"linear": linear, "sqrt": sqrt_law, "exponential": exponential}


def aic(residuals, n_params):
    """Akaike information criterion for a least-squares fit."""
    n = len(residuals)
    rss = np.sum(residuals ** 2)
    return n * np.log(rss / n) + 2 * n_params


def initial_guess(name, n, c):
    """Rough starting values so curve_fit converges quickly."""
    c0, c_end, n_end = c[0], c[-1], max(n[-1], 1)
    if name == "linear":
        return [c0, (c0 - c_end) / n_end]
    if name == "sqrt":
        return [c0, (c0 - c_end) / np.sqrt(n_end)]
    return [c0, np.log(c0 / c_end) / n_end]


def fit_battery(n, c):
    """Fit all models to one battery; returns {model: (params, aic)}."""
    results = {}
    for name, f in MODELS.items():
        params, _ = curve_fit(f, n, c, p0=initial_guess(name, n, c), maxfev=10000)
        results[name] = (params, aic(c - f(n, *params), n_params=2))
    return results


def fit_all(table):
    """One row per battery: parameters and AIC of each model, plus the best model."""
    rows = []
    for battery, s in table.groupby("battery_id"):
        s = s.sort_values("cycle")
        n = (s["cycle"] - s["cycle"].iloc[0]).to_numpy(dtype=float)
        c = s["capacity_filtered"].to_numpy(dtype=float)
        res = fit_battery(n, c)
        (lin_c0, lin_a), _ = res["linear"]
        row = {
            "battery_id": battery,
            "n_cycles": len(c),
            # linear fade rate as % of the fitted starting capacity per cycle
            "fade_pct_per_cycle": 100 * lin_a / lin_c0,
        }
        for name, (params, model_aic) in res.items():
            row[f"{name}_c0"] = params[0]
            row[f"{name}_rate"] = params[1]
            row[f"{name}_aic"] = model_aic
        ranked = sorted(MODELS, key=lambda m: row[f"{m}_aic"])
        row["best_model"] = ranked[0]
        # how much better the best model is than the runner-up;
        # a margin below 2 means the two models are practically a tie
        row["aic_margin"] = row[f"{ranked[1]}_aic"] - row[f"{ranked[0]}_aic"]
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    in_path, out_path = sys.argv[1:3]
    table = pd.read_csv(in_path)
    out = fit_all(table)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    counts = out["best_model"].value_counts().to_dict()
    clear = (out["aic_margin"] >= 2).sum()
    print(f"Fitted {len(out)} batteries; best model counts: {counts}; "
          f"clear winner (AIC margin >= 2) for {clear}")
