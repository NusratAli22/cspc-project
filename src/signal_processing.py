"""Signal processing for capacity-vs-cycle series.

- hampel_filter: removes single-cycle spikes and dips (measurement glitches)
- detect_regeneration: flags cycles where capacity jumps up (real recovery after rest)

Usage:
    python src/signal_processing.py results/clean_cycles.csv results/filtered_cycles.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def hampel_filter(x, window=5, n_sigmas=3):
    """Replace outliers by the median of their neighbours.

    A point is an outlier if it is more than n_sigmas robust standard
    deviations away from the median of the window around it.
    """
    x = np.asarray(x, dtype=float)
    y = x.copy()
    k = window // 2  # number of neighbours on each side
    for i in range(len(x)):
        # the point itself plus up to k neighbours on each side
        win = x[max(0, i - k): i + k + 1]
        m = np.median(win)
        # MAD = median absolute deviation: a spread measure that ignores outliers
        mad = np.median(np.abs(win - m))
        # 1.4826 * MAD equals the standard deviation for normally distributed data
        sigma = 1.4826 * mad
        # sigma == 0 means the window is flat: nothing to compare against, keep the point
        if sigma > 0 and abs(x[i] - m) > n_sigmas * sigma:
            y[i] = m
    return y


def detect_regeneration(x, threshold=0.02):
    """Positions where capacity rises by more than threshold vs the previous cycle."""
    x = np.asarray(x, dtype=float)
    jumps = np.diff(x)  # jumps[j] = x[j+1] - x[j]
    # +1 because a jump between j and j+1 belongs to the later cycle j+1
    return np.where(jumps > threshold)[0] + 1


def filter_table(table, window=5, n_sigmas=3, threshold=0.02):
    """Apply both functions to each battery separately."""
    parts = []
    for battery, s in table.groupby("battery_id"):
        s = s.sort_values("cycle").copy()
        s["capacity_filtered"] = hampel_filter(s["capacity_Ah"], window, n_sigmas)
        s["is_regeneration"] = False
        regen_pos = detect_regeneration(s["capacity_filtered"], threshold)
        s.iloc[regen_pos, s.columns.get_loc("is_regeneration")] = True
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    in_path, out_path = sys.argv[1:3]
    table = pd.read_csv(in_path)
    out = filter_table(table)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    changed = (out["capacity_filtered"] != out["capacity_Ah"]).sum()
    print(f"Filtered {changed} points, flagged {out['is_regeneration'].sum()} regenerations")
