"""Tests for src/tables.py: Table 1 must contain every battery and match the data."""
import pandas as pd

from tables import compress_ids, conditions_table, format_number

CONDITIONS = pd.read_csv("data/conditions.csv")


def test_compress_ids():
    assert compress_ids(["B0005", "B0006", "B0007", "B0018"]) == "B0005--07, B0018"
    assert compress_ids(["B0033"]) == "B0033"
    assert compress_ids(["B0034", "B0033"]) == "B0033--34"     # order does not matter


def test_format_number():
    assert format_number(24.0) == "24"
    assert format_number(1.4) == "1.4"
    assert format_number(float("nan")) == "--"


def test_table_has_one_row_per_test_group():
    tex = conditions_table(CONDITIONS)
    rows = [line for line in tex.splitlines() if line.strip().startswith("B0")]
    groups = CONDITIONS.groupby(["ambient_temp_C", "discharge_current_A",
                                 "eol_capacity_Ah"], dropna=False).ngroups
    assert len(rows) == groups == 5


def test_every_battery_appears_in_the_table():
    tex = conditions_table(CONDITIONS)
    rows = " ".join(l for l in tex.splitlines() if l.strip().startswith("B0"))
    for battery in CONDITIONS["battery_id"]:
        n = int(battery[1:])
        # either written out, or inside a range like B0005--07
        assert battery in rows or any(
            f"B{s:04d}--{e % 100:02d}" in rows and s <= n <= e
            for s in range(n - 10, n + 1) for e in range(n, n + 10))


def test_table_is_valid_latex_structure():
    tex = conditions_table(CONDITIONS)
    assert tex.count(r"\begin{table}") == tex.count(r"\end{table}") == 1
    assert r"\toprule" in tex and r"\bottomrule" in tex
    assert r"\label{tab:conditions}" in tex
