"""Fig 5: the fitted SEI-growth ODE model against the measured capacity
for four example batteries - one from each kind of behaviour we found.

Usage:
    python src/fig5_ode.py results/filtered_cycles.csv results/ode_fits.csv results/fig5_ode.pdf
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ode_model import capacity_model
from plots import BLUE, GRAY, SINGLE_COLUMN, apply_style

# 24 C nearly linear, 24 C where the ODE fits best, and two 4 C cells (pure sqrt fade)
EXAMPLES = ("B0005", "B0006", "B0045", "B0055")


def fig5_ode(table, fits, out_path, examples=EXAMPLES):
    """2 x 2 panels: measured (grey dots) and SEI model fit (blue line)."""
    fits = fits.set_index("battery_id")
    fig, axes = plt.subplots(2, 2, figsize=(SINGLE_COLUMN, 3.4))
    for ax, b in zip(axes.ravel(), examples):
        s = table[table["battery_id"] == b].sort_values("cycle")
        n = (s["cycle"] - s["cycle"].iloc[0]).to_numpy(dtype=float)
        f = fits.loc[b]
        n_smooth = np.linspace(0, n.max(), 200)
        ax.plot(s["cycle"], s["capacity_filtered"], "o", ms=2, color=GRAY, label="measured")
        ax.plot(n_smooth + s["cycle"].iloc[0],
                capacity_model(n_smooth, f["c0"], f["beta"], f["n0"]),
                "-", color=BLUE, label="SEI model")
        cond = s.iloc[0]
        ax.set_title(f"{b}: {cond['ambient_temp_C']:g} °C, {cond['discharge_current_A']:g} A\n"
                     f"RMSE {1000 * f['rmse_Ah']:.0f} mAh", loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("Capacity (Ah)")
    for ax in axes[1, :]:
        ax.set_xlabel("Cycle")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    data_path, fits_path, out_path = sys.argv[1:4]
    apply_style()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig5_ode(pd.read_csv(data_path), pd.read_csv(fits_path), out_path)
    print(f"Saved {out_path}")
