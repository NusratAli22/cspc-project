"""Fig 3: fade rate of every battery with its 95% confidence interval,
grouped by test condition, so the effect of temperature and current is
visible at a glance.

Usage:
    python src/fig3_rates.py results/fade_rates.csv results/fig3_rates.pdf
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plots import BLUE, MUTED, SINGLE_COLUMN, apply_style

GROUP_ORDER = ["ambient_temp_C", "discharge_current_A"]


def group_label(temp, current):
    return f"{temp:g} °C, {current:g} A"


def fig3_rates(rates, out_path):
    """Horizontal dot plot: one row per battery, grouped by temperature and current."""
    rates = rates.sort_values(GROUP_ORDER + ["battery_id"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN, 0.22 * len(rates) + 0.9))
    y, ticks, labels, y_pos, separators = 0.0, [], [], {}, []
    for (temp, current), g in rates.groupby(GROUP_ORDER, sort=False):
        top = y
        for _, r in g.iterrows():
            y_pos[r["battery_id"]] = y
            ticks.append(y)
            labels.append(f"{r['battery_id']} ({r['cutoff_voltage_V']:g} V)")
            y += 1
        # group name on the right, centred on its rows
        ax.text(1.02, (top + y - 1) / 2, group_label(temp, current),
                transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=7, color=MUTED)
        separators.append(y - 0.2)
        y += 0.6   # small gap between groups
    for sep in separators[:-1]:          # thin line between groups, none after the last
        ax.axhline(sep, color="#e6e6e6", lw=0.8)
    ys = rates["battery_id"].map(y_pos)
    err = [rates["fade_pct_per_cycle"] - rates["fade_ci_low"],
           rates["fade_ci_high"] - rates["fade_pct_per_cycle"]]
    ax.errorbar(rates["fade_pct_per_cycle"], ys, xerr=err, fmt="o", ms=4,
                color=BLUE, ecolor=BLUE, elinewidth=1.2, capsize=0)
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    ax.set_xlabel("Fade rate (% of start capacity per cycle), 95% CI")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    in_path, out_path = sys.argv[1:3]
    apply_style()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig3_rates(pd.read_csv(in_path), out_path)
    print(f"Saved {out_path}")
