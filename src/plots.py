"""Figures for the paper, in one shared style.

Fig 1: what the cleaning does - raw capacity vs the Hampel-filtered curve
       for three example batteries, with the glitches that were fixed marked.
Fig 2: normalised capacity of the two batteries in every matched pair, over
       the same cycle window, so the effect of one condition can be seen.

Usage:
    python src/plots.py results/filtered_cycles.csv data/pairs.csv \
        results/fig1_cleaning.pdf results/fig2_pairs.pdf
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# shared palette (colour-blind checked): reference battery / compared battery
BLUE, ORANGE = "#257de0", "#f47230"
GRAY, TEXT, MUTED = "#b5b5b5", "#191919", "#666666"
SINGLE_COLUMN, DOUBLE_COLUMN = 3.4, 7.0   # inches, two-column paper

UNITS = {"temperature_C": "°C", "current_A": "A"}


def apply_style():
    """One look for every figure: small serif-free text, light grid, no top/right frame."""
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "lines.linewidth": 1.5, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42,   # editable text in the PDF
    })


def battery(table, battery_id):
    return table[table["battery_id"] == battery_id].sort_values("cycle")


def fig1_cleaning(table, out_path, examples=("B0005", "B0033", "B0047")):
    """Raw vs filtered capacity for a few example batteries."""
    fig, axes = plt.subplots(len(examples), 1, figsize=(SINGLE_COLUMN, 1.6 * len(examples)),
                             sharex=False)
    for ax, b in zip(axes, examples):
        s = battery(table, b)
        fixed = s["capacity_filtered"] != s["capacity_Ah"]
        ax.plot(s["cycle"], s["capacity_Ah"], "o", ms=2.5, color=GRAY, label="measured")
        ax.plot(s["cycle"], s["capacity_filtered"], "-", color=BLUE, label="filtered")
        ax.plot(s.loc[fixed, "cycle"], s.loc[fixed, "capacity_Ah"], "x", ms=5,
                mew=1.2, color=ORANGE, label="glitch removed")
        cond = s.iloc[0]
        ax.set_title(f"{b}: {cond['ambient_temp_C']:g} °C, {cond['discharge_current_A']:g} A, "
                     f"cut-off {cond['cutoff_voltage_V']:g} V", loc="left")
        ax.set_ylabel("Capacity (Ah)")
    axes[-1].set_xlabel("Cycle")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))   # leave room for the legend on top
    fig.savefig(out_path)
    plt.close(fig)


def normalised(table, battery_id, window):
    """Cycles from 0 and capacity divided by the median of the first 5 cycles."""
    s = battery(table, battery_id)
    n = (s["cycle"] - s["cycle"].iloc[0]).to_numpy()
    c = s["capacity_filtered"].to_numpy()
    keep = n < window
    return n[keep], c[keep] / np.median(c[:5])


def fig2_pairs(table, pairs, out_path):
    """Small multiples: one panel per matched pair, reference (blue) vs compared (orange, dashed)."""
    n_cols = 5
    n_rows = int(np.ceil(len(pairs) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(DOUBLE_COLUMN, 1.7 * n_rows + 0.4),
                             sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (_, p) in zip(axes, pairs.iterrows()):
        unit = UNITS[p["factor"]]
        for cell, level, color, style in [(p["cell_a"], p["level_a"], BLUE, "-"),
                                          (p["cell_b"], p["level_b"], ORANGE, "--")]:
            n, q = normalised(table, cell, p["cycle_window"])
            ax.plot(n, q, style, color=color)
        # title names both levels and both cells, so colour is never the only key
        ax.set_title(f"{p['pair_id']}: {p['level_a']:g} vs {p['level_b']:g} {unit}\n"
                     f"{p['cell_a']} vs {p['cell_b']}", loc="left")
    for ax in axes[len(pairs):]:
        ax.set_visible(False)
    for ax in axes[::n_cols]:
        ax.set_ylabel("Capacity / start")
    for ax in axes[-n_cols:]:
        ax.set_xlabel("Cycle")
    key = [plt.Line2D([], [], color=BLUE, ls="-"), plt.Line2D([], [], color=ORANGE, ls="--")]
    fig.legend(key, ["first level (reference cell)", "second level (compared cell)"],
               loc="upper center", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    data_path, pairs_path, fig1_path, fig2_path = sys.argv[1:5]
    apply_style()
    table = pd.read_csv(data_path)
    pairs = pd.read_csv(pairs_path)
    for path in (fig1_path, fig2_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig1_cleaning(table, fig1_path)
    fig2_pairs(table, pairs, fig2_path)
    print(f"Saved {fig1_path} and {fig2_path}")
