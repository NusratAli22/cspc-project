"""Table 2: fade-rate comparison of the matched battery pairs.

Each row is one pair of batteries that differ in a single test condition.
It shows both fade rates over the same cycle window and their difference
with the bootstrap 95% confidence interval from src/pair_stats.py.

Usage:
    python src/table2_pairs.py results/pair_comparison.csv results/table2_pairs.tex
"""
import sys
from pathlib import Path

import pandas as pd

UNITS = {"temperature_C": r"\textdegree C", "current_A": "A"}


def signed(x):
    """Format a difference with an explicit sign, e.g. +0.21 or -0.13."""
    return f"{x:+.2f}".replace("-", "$-$")


def plain(x):
    return f"{x:.2f}".replace("-", "$-$")


def pairs_table(comparison):
    """LaTeX code of Table 2, one row per matched pair."""
    lines = [
        r"\begin{table}[t]",
        r"  \caption{Matched-pair comparison of fade rates (\% of start capacity per cycle) "
        r"over a common cycle window. Levels and Cells are first/second; cells are given "
        r"by the last two digits of their IDs (33/29 = B0033/B0029). $\Delta$ = second "
        r"cell minus first cell, with bootstrap 95\% CI; bold = CI excludes zero.}",
        r"  \label{tab:pairs}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{2.5pt}",
        r"  \begin{tabular}{@{}llcccc@{}}",
        r"    \toprule",
        r"    Pair & Levels & Cells & Fade$_1$ & Fade$_2$ & $\Delta$ [95\% CI] \\",
        r"    \midrule",
    ]
    for _, r in comparison.iterrows():
        unit = UNITS[r["factor"]]
        delta = f"{signed(r['diff_pct'])} [{plain(r['diff_ci_low'])}, {plain(r['diff_ci_high'])}]"
        if r["clear_difference"]:
            delta = r"\textbf{" + delta + "}"
        lines.append(
            f"    {r['pair_id']} & {r['level_a']:g}/{r['level_b']:g} {unit} & "
            f"{r['cell_a'][-2:]}/{r['cell_b'][-2:]} & {plain(r['fade_a_pct'])} & "
            f"{plain(r['fade_b_pct'])} & {delta} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    in_path, out_path = sys.argv[1:3]
    comparison = pd.read_csv(in_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(pairs_table(comparison))
    print(f"Wrote Table 2 ({len(comparison)} pairs) to {out_path}")
