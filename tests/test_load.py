"""Tests for src/load.py.

Small hand-made tables check each step of the logic; the last test
checks the real NASA data gives the expected clean table.
"""
import pandas as pd
import pytest

from load import (build_table, clean_discharges, load_metadata,
                  match_impedance, number_discharges)


def make_meta(rows):
    """Build a tiny metadata table from (type, battery_id, test_id, Capacity, Re, Rct)."""
    return pd.DataFrame(rows, columns=["type", "battery_id", "test_id",
                                       "Capacity", "Re", "Rct"])


def test_load_metadata_makes_numbers(tmp_path):
    # Capacity written as text, and one value that is not a number at all
    csv = tmp_path / "meta.csv"
    csv.write_text("type,battery_id,test_id,Capacity,Re,Rct\n"
                   "discharge,B1,0,1.85,,\n"
                   "impedance,B1,1,,0.05,abc\n")
    meta = load_metadata(csv)
    assert meta["Capacity"].iloc[0] == pytest.approx(1.85)
    assert meta["Re"].iloc[1] == pytest.approx(0.05)
    assert pd.isna(meta["Rct"].iloc[1])  # "abc" becomes NaN instead of crashing


def test_cycles_numbered_per_battery_in_time_order():
    # rows deliberately out of order and two batteries mixed together
    meta = make_meta([
        ("discharge", "B2", 4, 1.7, None, None),
        ("discharge", "B1", 2, 1.8, None, None),
        ("charge",    "B1", 1, None, None, None),
        ("discharge", "B1", 0, 1.9, None, None),
        ("discharge", "B2", 0, 1.6, None, None),
    ])
    dis = number_discharges(meta, ["B1", "B2"])
    b1 = dis[dis["battery_id"] == "B1"]
    assert b1["cycle"].tolist() == [1, 2]        # starts at 1, counts only discharges
    assert b1["test_id"].tolist() == [0, 2]      # earliest test is cycle 1
    assert dis[dis["battery_id"] == "B2"]["cycle"].tolist() == [1, 2]


def test_only_chosen_batteries_kept():
    meta = make_meta([
        ("discharge", "B1", 0, 1.9, None, None),
        ("discharge", "B9", 0, 1.9, None, None),
    ])
    assert number_discharges(meta, ["B1"])["battery_id"].unique().tolist() == ["B1"]


def test_failed_runs_and_first_cycles_removed_but_numbering_kept():
    caps = [1.90, 1.89, 1.88, 1.87, 0.10, 1.85, 1.84]   # cycle 5 is a failed run
    meta = make_meta([("discharge", "B1", i, c, None, None) for i, c in enumerate(caps)])
    dis = clean_discharges(number_discharges(meta, ["B1"]), min_frac=0.3, skip_first=3)
    assert dis["cycle"].tolist() == [4, 6, 7]   # 1-3 skipped, 5 removed, gaps kept
    assert (dis["Capacity"] >= 0.3 * 1.90).all()


def test_impedance_attached_to_previous_discharge_and_averaged():
    meta = make_meta([
        ("impedance", "B1", 0, None, 0.01, 0.02),   # before any discharge -> dropped
        ("discharge", "B1", 1, 1.9, None, None),    # cycle 1
        ("impedance", "B1", 2, None, 0.04, 0.06),   # -> cycle 1
        ("impedance", "B1", 3, None, 0.06, 0.08),   # -> cycle 1 (averaged)
        ("discharge", "B1", 4, 1.8, None, None),    # cycle 2
        ("impedance", "B1", 5, None, 0.07, 0.09),   # -> cycle 2
    ])
    res = match_impedance(meta, number_discharges(meta, ["B1"]))
    assert res["cycle"].tolist() == [1, 2]
    assert res["Re"].tolist() == pytest.approx([0.05, 0.07])
    assert res["Rct"].tolist() == pytest.approx([0.07, 0.09])


def test_real_data_gives_expected_clean_table():
    table = build_table("data/raw/metadata.csv", "data/conditions.csv")
    assert len(table) == 1766
    assert table["battery_id"].nunique() == 18
    assert table["capacity_Ah"].notna().all()
    assert (table["capacity_Ah"] > 0).all()
    # cycle numbers strictly increase within every battery
    assert table.groupby("battery_id")["cycle"].apply(lambda c: c.is_monotonic_increasing and c.is_unique).all()
    # every row has its test conditions
    assert table[["ambient_temp_C", "discharge_current_A", "cutoff_voltage_V"]].notna().all().all()
