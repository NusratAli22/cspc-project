"""Turn project data into LaTeX tables for the paper.

Table 1: the test conditions of the batteries used, one row per test group
(same temperature, current and end-of-life rule), built from data/conditions.csv.
Generating the table from the data means the paper can never disagree with it.

Usage:
    python src/tables.py data/conditions.csv results/table1_conditions.tex
"""
import sys
from pathlib import Path

import pandas as pd


def compress_ids(ids):
    """['B0005','B0006','B0007','B0018'] -> 'B0005--07, B0018' (runs of consecutive numbers)."""
    nums = sorted(int(i[1:]) for i in ids)
    parts, start, prev = [], nums[0], nums[0]
    for n in nums[1:] + [None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        parts.append(f"B{start:04d}" if start == prev else f"B{start:04d}--{prev % 100:02d}")
        if n is not None:
            start = prev = n
    return ", ".join(parts)


def format_number(x):
    """1.4 -> '1.4', 24.0 -> '24', missing -> '--'."""
    if pd.isna(x):
        return "--"
    return f"{x:g}"


def conditions_table(conditions):
    """LaTeX code of Table 1, grouped by temperature, current and end-of-life capacity."""
    keys = ["ambient_temp_C", "discharge_current_A", "eol_capacity_Ah"]
    groups = conditions.groupby(keys, dropna=False, sort=False)
    lines = [
        r"\begin{table}[t]",
        r"  \caption{Test conditions of the batteries used (from the NASA README files).}",
        r"  \label{tab:conditions}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \begin{tabular}{@{}lcccc@{}}",
        r"    \toprule",
        r"    Cells & $T$ (\textdegree C) & $I$ (A) & Cut-off (V) & EOL (Ah) \\",
        r"    \midrule",
    ]
    for (temp, current, eol), g in groups:
        g = g.sort_values("battery_id")
        cutoffs = ", ".join(f"{v:.1f}" for v in g["cutoff_voltage_V"])
        lines.append(f"    {compress_ids(g['battery_id'])} & {format_number(temp)} & "
                     f"{format_number(current)} & {cutoffs} & {format_number(eol)} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    in_path, out_path = sys.argv[1:3]
    conditions = pd.read_csv(in_path)
    tex = conditions_table(conditions)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(tex)
    print(f"Wrote Table 1 ({conditions['battery_id'].nunique()} batteries) to {out_path}")
