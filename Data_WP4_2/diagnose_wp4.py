#!/usr/bin/env python3
"""
Print, for every city and device (Garmin / PPM): the column names and first rows of one example file,
plus a few files whose partner (Garmin <-> PPM) was not found.
Writes everything to diagnose.txt so it can be pasted/uploaded.

Usage (inside Data_WP4_2, next to build_wp4_raw.py):
    python diagnose_wp4.py .
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
from build_wp4_raw import discover  # noqa: E402

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
items, _, _ = discover(root)

lines = []


def out(s=""):
    print(s)
    lines.append(str(s))


def show(path, label):
    out(f"  [{label}] {Path(path).relative_to(root)}")
    try:
        raw = pd.read_excel(path) if not str(path).lower().endswith(".csv") else pd.read_csv(path)
        out(f"    shape: {raw.shape}")
        out(f"    columns: {list(raw.columns)}")
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            out("    " + raw.head(3).to_string().replace("\n", "\n    "))
        # also try a header-less read in case the header is not on row 1
        if all(str(c).startswith("Unnamed") for c in raw.columns):
            raw2 = pd.read_excel(path, header=None, nrows=6)
            out("    (header looks missing; first raw rows:)")
            out("    " + raw2.to_string().replace("\n", "\n    "))
    except Exception as e:
        out(f"    could not read: {type(e).__name__}: {e}")


cities = sorted({k[0] for k in items})
for city in cities:
    out("=" * 100)
    out(f"CITY: {city}")
    keys = sorted(k for k in items if k[0] == city)
    for dev in ("garmin", "ppm"):
        ex = next((items[k][dev] for k in keys if dev in items[k]), None)
        if ex:
            show(ex, dev.upper())
        else:
            out(f"  [{dev.upper()}] no file found")
    out("  Unpaired examples:")
    shown = {"garmin": 0, "ppm": 0}
    for k in keys:
        have = items[k]
        for dev, other in (("garmin", "ppm"), ("ppm", "garmin")):
            if dev in have and other not in have and shown[dev] < 4:
                out(f"    only {dev.upper()} (no {other.upper()}): key={k[1]}/{k[2]}  file={Path(have[dev]).relative_to(root)}")
                shown[dev] += 1

Path("diagnose.txt").write_text("\n".join(lines), encoding="utf-8")
print("\nSaved diagnose.txt")
