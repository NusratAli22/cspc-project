"""Table 3: which fade law fits each battery best (AIC comparison).

For every battery the table shows Delta-AIC of each model relative to the
best one (0 = best; a difference above 2 means the worse model is clearly
worse), so the reader sees both the winner and how clear the win is.

Usage:
    python src/table3_models.py results/fade_fits.csv data/conditions.csv results/table3_models.tex
"""
import sys
from pathlib import Path

import pandas as pd

MODELS = [("linear", "Linear"), ("sqrt", r"$\sqrt{n}$"), ("exponential", "Exp.")]


def model_table(fits, conditions):
    """LaTeX code of Table 3, one row per battery, sorted by test condition."""
    df = fits.merge(conditions[["battery_id", "ambient_temp_C", "discharge_current_A"]],
                    on="battery_id")
    df = df.sort_values(["ambient_temp_C", "discharge_current_A", "battery_id"])
    lines = [
        r"\begin{table}[t]",
        r"  \caption{Fade-model comparison: $\Delta$AIC of each model relative to the best "
        r"(0 = best; $>2$ = clearly worse). $^\ast$\,runner-up within 2 (practically a tie).}",
        r"  \label{tab:models}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \begin{tabular}{@{}lccrrrl@{}}",
        r"    \toprule",
        r"    Cell & $T$ (\textdegree C) & $I$ (A) & Linear & $\sqrt{n}$ & Exp. & Best \\",
        r"    \midrule",
    ]
    for _, r in df.iterrows():
        best_aic = min(r[f"{m}_aic"] for m, _ in MODELS)
        deltas = [f"{r[f'{m}_aic'] - best_aic:.1f}" for m, _ in MODELS]
        best_name = dict(MODELS)[r["best_model"]]
        if r["aic_margin"] < 2:
            best_name += r"$^\ast$"          # tie: margin to runner-up below 2
        lines.append(f"    {r['battery_id']} & {r['ambient_temp_C']:g} & "
                     f"{r['discharge_current_A']:g} & " + " & ".join(deltas) +
                     f" & {best_name} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    fits_path, cond_path, out_path = sys.argv[1:4]
    tex = model_table(pd.read_csv(fits_path), pd.read_csv(cond_path))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(tex)
    print(f"Wrote Table 3 to {out_path}")
