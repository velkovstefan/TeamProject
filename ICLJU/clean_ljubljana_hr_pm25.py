#!/usr/bin/env python3
"""
Keep only rows with BOTH heart rate and PM2.5 in the Ljubljana dataset (Zenodo 8409843).

Usage:
    python clean_ljubljana_hr_pm25.py ICLJU_dataset_v2_PPM.csv ljubljana_hr_pm25.csv
Options:
    --pm-col pm25env      which PM2.5 column must be present (pm25env | pm25std | pm2_5_u_hoo)
    --no-range-check      only drop NA rows; do not drop implausible values
    --chunksize 500000

Steps per chunk:
    1. drop the unnamed R row-index column
    2. drop rows where avg_heart_rate or the PM2.5 column is NA
    3. drop rows with implausible values (heart rate outside 30-220 bpm, PM2.5 outside 0-1000 ug/m3)
    4. build a proper `datetime` column from `date` + `time`
"""
import argparse
from pathlib import Path

import pandas as pd

HR = "avg_heart_rate"
HR_RANGE = (30, 220)
PM_RANGE = (0, 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("out")
    ap.add_argument("--pm-col", default="pm25env")
    ap.add_argument("--no-range-check", action="store_true")
    ap.add_argument("--chunksize", type=int, default=500_000)
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    n_in = n_hr_na = n_pm_na = n_range = n_bad_time = n_out = 0
    per_pid = {}
    first = True

    for chunk in pd.read_csv(a.csv, low_memory=False, chunksize=a.chunksize):
        chunk.columns = chunk.columns.astype(str).str.strip()
        chunk = chunk.drop(columns=[c for c in chunk.columns if c.startswith("Unnamed")], errors="ignore")
        if first:
            missing = [c for c in (HR, a.pm_col, "pid", "date", "time") if c not in chunk.columns]
            if missing:
                raise SystemExit(f"Missing expected columns: {missing}\nColumns found: {list(chunk.columns)}")
        n_in += len(chunk)

        chunk[HR] = pd.to_numeric(chunk[HR], errors="coerce")
        chunk[a.pm_col] = pd.to_numeric(chunk[a.pm_col], errors="coerce")

        hr_na = chunk[HR].isna()
        pm_na = chunk[a.pm_col].isna()
        n_hr_na += int(hr_na.sum())
        n_pm_na += int((pm_na & ~hr_na).sum())      # PM-only NAs (not double counted)
        chunk = chunk[~hr_na & ~pm_na]

        if not a.no_range_check:
            ok = chunk[HR].between(*HR_RANGE) & chunk[a.pm_col].between(*PM_RANGE)
            n_range += int((~ok).sum())
            chunk = chunk[ok]

        chunk = chunk.copy()
        chunk["datetime"] = pd.to_datetime(chunk["date"].astype(str) + " " + chunk["time"].astype(str), errors="coerce")
        n_bad_time += int(chunk["datetime"].isna().sum())

        n_out += len(chunk)
        for pid, n in chunk["pid"].value_counts().items():
            per_pid[pid] = per_pid.get(pid, 0) + int(n)

        chunk.to_csv(out, mode="a", header=first, index=False)
        first = False

    pd.Series(per_pid, name="rows").sort_index().rename_axis("pid").to_csv(out.with_name(out.stem + "_participants.csv"))

    print(f"Rows read:                         {n_in:,}")
    print(f"Dropped, heart rate NA:            {n_hr_na:,}")
    print(f"Dropped, {a.pm_col} NA (HR present):  {n_pm_na:,}")
    if not a.no_range_check:
        print(f"Dropped, implausible HR/PM value:  {n_range:,}")
    print(f"Rows kept:                         {n_out:,} ({100 * n_out / max(n_in, 1):.1f}%)")
    print(f"Participants with data:            {len(per_pid)}")
    if n_bad_time:
        print(f"Note: {n_bad_time:,} kept rows have an unreadable date/time (datetime = NaT)")
    print(f"Saved: {out}  and  {out.with_name(out.stem + '_participants.csv')}")


if __name__ == "__main__":
    main()
