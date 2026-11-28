"""Load and clean the NASA battery metadata.

Turns data/raw/metadata.csv (one row per test) into one row per
battery per discharge cycle, with capacity, resistances (Re, Rct)
and the test conditions of each battery.

Usage:
    python src/load.py data/raw/metadata.csv data/conditions.csv results/clean_cycles.csv
"""
import sys
from pathlib import Path

import pandas as pd


def load_metadata(path):
    """Read metadata.csv and make Capacity, Re, Rct numeric."""
    meta = pd.read_csv(path)
    for col in ["Capacity", "Re", "Rct"]:
        # errors="coerce" turns anything that is not a number into NaN
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    return meta


def number_discharges(meta, cells):
    """All discharges of the chosen batteries, in time order, numbered 1, 2, 3..."""
    dis = meta[(meta["type"] == "discharge") & (meta["battery_id"].isin(cells))].copy()
    # test_id counts each battery's tests in time order
    dis = dis.sort_values(["battery_id", "test_id"])
    # cycle number = position among that battery's discharges (starts at 1)
    dis["cycle"] = dis.groupby("battery_id").cumcount() + 1
    return dis[["battery_id", "test_id", "cycle", "Capacity"]]


def clean_discharges(dis, min_frac=0.3, skip_first=3):
    """Remove failed runs and the first few (unstable) cycles.

    Cycles are numbered BEFORE removing anything, so cycle 50 is still
    the 50th real discharge even if some earlier runs were dropped.
    """
    # each row gets the maximum capacity of its own battery
    max_cap = dis.groupby("battery_id")["Capacity"].transform("max")
    # failed run = capacity below min_frac of that battery's maximum
    keep = (dis["Capacity"] >= min_frac * max_cap) & (dis["cycle"] > skip_first)
    return dis[keep].copy()


def match_impedance(meta, dis_all):
    """Attach each impedance test (Re, Rct) to the last discharge before it.

    If one cycle has several impedance tests, their values are averaged.
    """
    imp = meta[(meta["type"] == "impedance") & (meta["battery_id"].isin(dis_all["battery_id"]))]
    imp = imp[["battery_id", "test_id", "Re", "Rct"]].sort_values("test_id")
    dis_sorted = dis_all[["battery_id", "test_id", "cycle"]].sort_values("test_id")
    # merge_asof: for each impedance test, find the latest discharge with a
    # smaller-or-equal test_id of the SAME battery
    matched = pd.merge_asof(imp, dis_sorted, on="test_id", by="battery_id",
                            direction="backward")
    # impedance tests done before the very first discharge have no cycle
    matched = matched.dropna(subset=["cycle"])
    matched["cycle"] = matched["cycle"].astype(int)
    return matched.groupby(["battery_id", "cycle"], as_index=False)[["Re", "Rct"]].mean()


def build_table(meta_path, conditions_path):
    """Full pipeline: one clean row per battery per discharge cycle."""
    meta = load_metadata(meta_path)
    conditions = pd.read_csv(conditions_path)
    dis_all = number_discharges(meta, conditions["battery_id"])
    dis = clean_discharges(dis_all)
    resistances = match_impedance(meta, dis_all)
    table = dis.merge(resistances, on=["battery_id", "cycle"], how="left")
    table = table.merge(
        conditions[["battery_id", "ambient_temp_C", "discharge_current_A", "cutoff_voltage_V"]],
        on="battery_id", how="left")
    table = table.rename(columns={"Capacity": "capacity_Ah"})
    return table.sort_values(["battery_id", "cycle"]).reset_index(drop=True)


def main(meta_path, conditions_path, out_path):
    table = build_table(meta_path, conditions_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    print(f"Saved {len(table)} rows for {table['battery_id'].nunique()} batteries to {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:4])