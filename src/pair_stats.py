"""Statistics part 2: matched-pair comparisons and residual checks.

1. For every matched pair in data/pairs.csv (two batteries that differ in ONE
   test condition), compare their fade rates over the same number of cycles.
   The difference (cell_b - cell_a) gets a bootstrap 95% confidence interval:
   both batteries are resampled 1000 times and the difference recomputed.
   If the interval does not contain 0, the condition clearly changed the fade.
2. Shapiro-Wilk test on the residuals of each battery's best fade model
   (from src/fit.py): are the leftover errors roughly normal, as the
   least-squares fit assumes?

Usage:
    python src/pair_stats.py results/filtered_cycles.csv data/pairs.csv \
        results/pair_comparison.csv results/residual_normality.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import shapiro

from fit import MODELS, fit_battery


def cycles_and_capacity(table, battery, window=None):
    """Cycle numbers (from 0) and filtered capacity, optionally only the first `window`."""
    s = table[table["battery_id"] == battery].sort_values("cycle")
    n = (s["cycle"] - s["cycle"].iloc[0]).to_numpy(dtype=float)
    c = s["capacity_filtered"].to_numpy(dtype=float)
    if window is not None:
        keep = n < window
        n, c = n[keep], c[keep]
    return n, c


def start_capacity(c):
    """Reference capacity: median of the first 5 cycles (robust to one bad cycle)."""
    return np.median(c[:5])


def fade_pct(n, c, c_ref):
    """Linear fade rate as % of the reference capacity per cycle (positive = losing)."""
    slope = np.polyfit(n, c, 1)[0]
    return -100 * slope / c_ref


def bootstrap_fade(n, c, n_boot=1000, seed=0):
    """Fade rate of 1000 resampled versions of one battery's data.

    The reference capacity is taken from the original (time-ordered) data,
    so only the slope varies between resamples.
    """
    c_ref = start_capacity(c)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(n), len(n))
        out[i] = fade_pct(n[idx], c[idx], c_ref) if np.ptp(n[idx]) > 0 else np.nan
    return out


def compare_pairs(table, pairs, n_boot=1000):
    """One row per pair: both fade rates, their difference and its 95% CI."""
    rows = []
    for _, p in pairs.iterrows():
        na, ca = cycles_and_capacity(table, p["cell_a"], p["cycle_window"])
        nb, cb = cycles_and_capacity(table, p["cell_b"], p["cycle_window"])
        fade_a = fade_pct(na, ca, start_capacity(ca))
        fade_b = fade_pct(nb, cb, start_capacity(cb))
        diff = fade_b - fade_a
        boot = (bootstrap_fade(nb, cb, n_boot, seed=1)
                - bootstrap_fade(na, ca, n_boot, seed=2))
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append({
            "pair_id": p["pair_id"], "factor": p["factor"],
            "cell_a": p["cell_a"], "cell_b": p["cell_b"],
            "level_a": p["level_a"], "level_b": p["level_b"],
            "n_cycles_a": len(na), "n_cycles_b": len(nb),
            "fade_a_pct": fade_a, "fade_b_pct": fade_b,
            "diff_pct": diff, "diff_ci_low": lo, "diff_ci_high": hi,
            # the condition clearly matters if the CI does not include 0
            "clear_difference": bool(lo > 0 or hi < 0),
        })
    return pd.DataFrame(rows)


def residual_normality(table):
    """Shapiro-Wilk p-value of the best fade model's residuals, per battery."""
    rows = []
    for battery in sorted(table["battery_id"].unique()):
        n, c = cycles_and_capacity(table, battery)
        res = fit_battery(n, c)
        best = min(res, key=lambda m: res[m][1])
        params, _ = res[best]
        resid = c - MODELS[best](n, *params)
        w, p = shapiro(resid)
        rows.append({"battery_id": battery, "best_model": best,
                     "shapiro_W": w, "shapiro_p": p,
                     "residuals_normal": bool(p > 0.05)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data_path, pairs_path, pairs_out, normal_out = sys.argv[1:5]
    table = pd.read_csv(data_path)
    pairs = pd.read_csv(pairs_path)
    comp = compare_pairs(table, pairs)
    norm = residual_normality(table)
    for path, df in [(pairs_out, comp), (normal_out, norm)]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    print(f"Compared {len(comp)} pairs ({comp['clear_difference'].sum()} clear differences); "
          f"residuals look normal for {norm['residuals_normal'].sum()} of {len(norm)} batteries")
