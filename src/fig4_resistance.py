"""Fig 4: (a) charge-transfer resistance against capacity for four example
batteries, (b) normal Q-Q plot of the fade-model residuals for one battery
whose residuals pass Shapiro-Wilk and one that clearly fails.

Usage:
    python src/fig4_resistance.py results/filtered_cycles.csv results/residual_normality.csv \
        results/fig4_resistance.pdf
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import probplot

from fit import MODELS, fit_battery
from plots import BLUE, GRAY, ORANGE, SINGLE_COLUMN, apply_style

AQUA, YELLOW = "#00b894", "#f2a600"
# one battery per behaviour: 24 C / 2 A, 24 C / 4 A, 4 C / 1 A, and 4 C / 2 A (Rct falls)
RCT_EXAMPLES = [("B0006", BLUE, "o"), ("B0034", ORANGE, "s"),
                ("B0047", AQUA, "^"), ("B0055", YELLOW, "D")]
QQ_EXAMPLES = [("B0046", BLUE, "o"), ("B0033", ORANGE, "s")]


def residuals(table, battery):
    """Residuals of the best (lowest-AIC) fade model for one battery."""
    s = table[table["battery_id"] == battery].sort_values("cycle")
    n = (s["cycle"] - s["cycle"].iloc[0]).to_numpy(dtype=float)
    c = s["capacity_filtered"].to_numpy(dtype=float)
    res = fit_battery(n, c)
    best = min(res, key=lambda m: res[m][1])
    return c - MODELS[best](n, *res[best][0])


def fig4_resistance(table, normality, out_path,
                    rct_examples=RCT_EXAMPLES, qq_examples=QQ_EXAMPLES):
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(SINGLE_COLUMN, 1.9))
    for battery, color, marker in rct_examples:
        s = table[(table["battery_id"] == battery)].dropna(subset=["Rct"])
        cond = s.iloc[0]
        ax_a.plot(s["capacity_filtered"], 1000 * s["Rct"], marker, ms=2.5, color=color,
                  label=f"{battery} ({cond['ambient_temp_C']:g} °C, {cond['discharge_current_A']:g} A)")
    ax_a.set_xlabel("Capacity (Ah)")
    ax_a.set_ylabel(r"$R_{ct}$ (m$\Omega$)")
    ax_a.set_title("(a)", loc="left")

    p = normality.set_index("battery_id")["shapiro_p"]
    for battery, color, marker in qq_examples:
        (theo, ordered), _ = probplot(residuals(table, battery), dist="norm")
        z = (ordered - ordered.mean()) / ordered.std()       # standardise for one scale
        ax_b.plot(theo, z, marker, ms=2.5, color=color,
                  label=f"{battery} (p = {p.get(battery, np.nan):.2g})")
    lim = [-3.2, 3.2]
    ax_b.plot(lim, lim, "-", color=GRAY, lw=1)
    ax_b.set_xlim(lim)
    ax_b.set_xlabel("Normal quantile")
    ax_b.set_ylabel("Std. residual")
    ax_b.set_title("(b)", loc="left")

    fig.tight_layout(rect=(0, 0.2, 1, 1))
    for ax, ncols in [(ax_a, 1), (ax_b, 1)]:
        handles, labels = ax.get_legend_handles_labels()
        box = ax.get_position()
        fig.legend(handles, labels, loc="upper left", ncols=ncols, frameon=False,
                   bbox_to_anchor=(box.x0 - 0.06, 0.2), fontsize=6, handletextpad=0.2,
                   borderaxespad=0)
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    data_path, normality_path, out_path = sys.argv[1:4]
    apply_style()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig4_resistance(pd.read_csv(data_path), pd.read_csv(normality_path), out_path)
    print(f"Saved {out_path}")
