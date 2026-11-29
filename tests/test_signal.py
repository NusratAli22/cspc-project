"""Tests for src/signal_processing.py.

Synthetic capacity curves with known glitches check that the Hampel filter
removes only the glitches, and that regeneration jumps are found exactly.
"""
import numpy as np
import pandas as pd

from signal_processing import detect_regeneration, filter_table, hampel_filter


def fading_line(n=100):
    """A clean, slowly fading capacity curve: 2.0 Ah down to 1.4 Ah."""
    return np.linspace(2.0, 1.4, n)


def test_clean_curve_is_unchanged():
    line = fading_line()
    assert np.array_equal(hampel_filter(line), line)


def test_single_spikes_and_dips_are_removed():
    line = fading_line()
    noisy = line.copy()
    glitches = [20, 50, 80]
    noisy[glitches] += [0.3, -0.4, 0.25]          # two spikes up, one dip down
    cleaned = hampel_filter(noisy)
    changed = np.flatnonzero(cleaned != noisy)
    assert changed.tolist() == glitches              # only the glitches were touched
    assert np.abs(cleaned - line).max() < 0.01       # and put back close to the true line


def test_flat_window_does_not_crash_or_change():
    # constant capacity: MAD is 0, so nothing may be flagged
    flat = np.full(30, 1.8)
    assert np.array_equal(hampel_filter(flat), flat)


def test_regeneration_jumps_found_at_right_cycles():
    curve = fading_line()
    curve[30:] += 0.05        # capacity recovers at cycle 30 ...
    curve[60:] += 0.05        # ... and again at cycle 60 (lasting steps, not spikes)
    assert detect_regeneration(curve, threshold=0.02).tolist() == [30, 60]


def test_no_regeneration_on_steady_fade():
    assert detect_regeneration(fading_line(), threshold=0.02).size == 0


def test_regeneration_step_survives_the_filter():
    # a real recovery step lasts many cycles, so the Hampel filter must keep it
    curve = fading_line()
    curve[40:] += 0.05
    assert detect_regeneration(hampel_filter(curve)).tolist() == [40]


def test_filter_table_works_per_battery():
    line = fading_line()
    spiked = line.copy()
    spiked[50] += 0.3
    table = pd.DataFrame({
        "battery_id": ["B1"] * 100 + ["B2"] * 100,
        "cycle": list(range(1, 101)) * 2,
        "capacity_Ah": np.concatenate([line, spiked]),
    })
    out = filter_table(table)
    b1 = out[out["battery_id"] == "B1"]
    b2 = out[out["battery_id"] == "B2"]
    assert (b1["capacity_filtered"] == b1["capacity_Ah"]).all()   # clean battery untouched
    assert (b2["capacity_filtered"] != b2["capacity_Ah"]).sum() == 1
    assert out["is_regeneration"].dtype == bool
    assert len(out) == len(table)
