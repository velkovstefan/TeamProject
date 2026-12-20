#!/usr/bin/env python3
"""
Merge raw ICARUS/WP4 sensor files (Garmin heart rate + PPM particulate monitor) per participant,
for every city and season, onto a 1-minute grid.

Layout (tolerant; header row and PPM column names/dates are auto-detected per file): the folder you pass contains the city folders. Inside a city, any folder whose
name contains "garmin" or "ppm" (or "pm sensor") is a device folder; any folder below it whose name
contains "summer" or "winter" gives the season. Extra nesting is fine. .xlsx/.xlsm/.xls/.csv accepted.
You can also pass a single city folder directly.

Usage (from inside Data_WP4_2, where this script sits):
    python build_wp4_raw.py . out_wp4 --workers 4 --min-valid-minutes 30

Outputs (in the out folder):
    hr_pm25_minute.csv       1-minute rows with both heart rate and PM2.5 (pm25env) present and plausible
    hourly.csv               hourly means per participant (hours with >= min-valid-minutes valid minutes)
    participant_summary.csv  per participant: coverage, overlap, date format used, problems
    discovery_report.csv     every file found and how it was classified (check this if a city is missing)

Notes:
  * PPM temp and humidity are stored x10 in the raw files; divided by 10 here.
  * PPM readings arrive about every 50-60 s; averaged per minute.
  * PM2.5 spikes are kept; check per participant.
  * uHoo files are NOT merged (household IDs H001 do not match participant IDs P001).
"""
import argparse
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Workbook contains no default style")

HR_RANGE = (30, 220)      # bpm
PM_RANGE = (0, 1000)      # ug/m3
TEMP_RANGE = (-10, 60)    # deg C (PPM, after /10); outside -> NA
HUM_RANGE = (0, 100)      # % (PPM, after /10); outside -> NA
DATE_FORMATS = ["%y/%m/%d", "%d/%m/%y", "%m/%d/%y", "%Y/%m/%d", "%d/%m/%Y", "%Y-%m-%d", "%d.%m.%Y", "%d-%m-%Y"]
GARMIN_DROP = re.compile(r"heart_rate_\d|epoch")
PPM_NUM = ["pm10env", "pm25env", "pm100env", "pm10std", "pm25std", "pm100std",
           "temp", "humidity", "vbatt", "speed_kph", "altitude"]
EXTS = {".xlsx", ".xlsm", ".xls", ".csv"}


def snake(c):
    return re.sub(r"[^0-9a-z]+", "_", str(c).strip().lower()).strip("_")


PPM_RENAME = {
    "pm1_std": "pm10std", "pm2_5_std": "pm25std", "pm10_std": "pm100std",
    "pm1_env": "pm10env", "pm25_env": "pm25env", "pm10_env": "pm100env",
    "humi": "humidity", "bat": "vbatt", "alt": "altitude", "speed": "speed_kph",
}


def read_table(path, **kw):
    if str(path).lower().endswith(".csv"):
        return pd.read_csv(path, **kw)
    return pd.read_excel(path, **kw)


def find_header_row(path, groups, scan=20):
    """Return the index of the first row (within the first `scan`) that holds every wanted header.
    `groups` is a list of tuples of alternative names, e.g. [("date",), ("hour", "time")]."""
    raw = read_table(path, header=None, nrows=scan)
    for i in range(len(raw)):
        vals = {str(v).strip().lower() for v in raw.iloc[i].tolist()}
        if all(any(a in vals for a in alts) for alts in groups):
            return i
    return 0


def time_strings(s):
    """Turn a time column (text, datetime.time or an Excel 1900-01-01 timestamp) into 'HH:MM:SS' text."""
    def f(x):
        if pd.isna(x):
            return None
        if hasattr(x, "hour"):
            return f"{x.hour:02d}:{x.minute:02d}:{x.second:02d}"
        return str(x).strip()
    return s.map(f)


def read_garmin(path):
    h = find_header_row(path, [("date",), ("time",)])
    g = read_table(path, header=h)
    g.columns = [snake(c) for c in g.columns]
    t = time_strings(g["time"]).str[:5]
    g["datetime"] = pd.to_datetime(g["date"].astype(str).str[:10] + " " + t, errors="coerce")
    g = g.dropna(subset=["datetime"]).drop(columns=["date", "time"])
    g = g[[c for c in g.columns if not GARMIN_DROP.search(c)]]
    return g.drop_duplicates("datetime")


def parse_ppm_dates(col, lo, hi):
    """Dates of one PPM file. Text dates: pick the format that best overlaps the Garmin window.
    Excel-parsed dates: Excel sometimes read 'yy/mm/dd' as 'dd/mm/yy' (e.g. 2001-04-19 for 2019-04-01),
    so try the as-is reading and the day<->year swapped reading and keep the one overlapping Garmin."""
    def score(d):
        return int(d.between(lo, hi).sum()) if lo is not None else int(d.notna().sum())

    is_ts = col.map(lambda x: hasattr(x, "year") and not pd.isna(x))
    parts, fmts = [], []
    if is_ts.any():
        ts = pd.to_datetime(col[is_ts]).dt.normalize()
        swapped = pd.to_datetime(dict(year=2000 + ts.dt.day, month=ts.dt.month, day=ts.dt.year - 2000), errors="coerce")
        swapped.index = ts.index
        if score(swapped) > score(ts):
            parts.append(swapped)
            fmts.append("excel-date (day/year swapped)")
        else:
            parts.append(ts)
            fmts.append("excel-date")
    st = col[~is_ts & col.notna()].astype(str).str.strip()
    if len(st):
        best = None
        for f in DATE_FORMATS:
            dd = pd.to_datetime(st, format=f, errors="coerce")
            sc = score(dd)
            if best is None or sc > best[0]:
                best = (sc, f, dd)
        parts.append(best[2])
        fmts.append(best[1])
    if not parts:
        return pd.Series(pd.NaT, index=col.index, dtype="datetime64[ns]"), ""
    out = pd.concat(parts).reindex(col.index)
    return pd.to_datetime(out), " + ".join(fmts)


def read_ppm(path, lo, hi):
    """Read a PPM file (any of the city layouts) and average it per minute."""
    h = find_header_row(path, [("date",), ("hour", "time")])
    p = read_table(path, header=h)
    p.columns = [snake(c) for c in p.columns]
    if "hour" not in p.columns and "time" in p.columns:
        p = p.rename(columns={"time": "hour"})
    p = p.rename(columns={k: v for k, v in PPM_RENAME.items() if k in p.columns and v not in p.columns})
    if not {"date", "hour"} <= set(p.columns):
        return None, None, f"PPM file has no date/hour columns (found: {list(p.columns)[:8]})"
    d, fmt = parse_ppm_dates(p["date"], lo, hi)
    td = pd.to_timedelta(time_strings(p["hour"]), errors="coerce")
    p["datetime"] = (d.dt.normalize() + td).dt.floor("min")
    for c in PPM_NUM:
        if c in p.columns:
            p[c] = pd.to_numeric(p[c], errors="coerce")
    for c in ("temp", "humidity"):
        if c in p.columns:
            p[c] = p[c] / 10.0
    p = p.dropna(subset=["datetime"])
    cols = [c for c in PPM_NUM if c in p.columns]
    ppm = p.groupby("datetime")[cols].mean()
    ppm["n_ppm_readings"] = p.groupby("datetime").size()
    return ppm.reset_index(), fmt, ""


def process(task):
    (city, season, stem), files = task
    pid = stem
    s = {"pid": pid, "city": city, "season": season, "garmin_rows": 0, "hr_coverage": np.nan, "ppm_minutes": 0,
         "overlap_minutes": 0, "rows_kept": 0, "ppm_date_format": "", "note": ""}
    if "garmin" not in files or "ppm" not in files:
        s["note"] = "missing " + ("Garmin" if "garmin" not in files else "PPM") + " file"
        return None, s
    try:
        g = read_garmin(files["garmin"])
        s["garmin_rows"] = len(g)
        s["hr_coverage"] = round(float(g["avg_heart_rate"].notna().mean()), 3) if "avg_heart_rate" in g else np.nan
        lo, hi = (g["datetime"].min() - pd.Timedelta(days=1), g["datetime"].max() + pd.Timedelta(days=1)) if len(g) else (None, None)
        ppm, fmt, err = read_ppm(files["ppm"], lo, hi)
        if ppm is None:
            s["note"] = err
            return None, s
        s["ppm_date_format"], s["ppm_minutes"] = fmt, len(ppm)
        m = g.merge(ppm, on="datetime", how="inner")
        s["overlap_minutes"] = len(m)
        if not {"avg_heart_rate", "pm25env"} <= set(m.columns):
            s["note"] = "heart rate or pm25env column missing"
            return None, s
        m = m[m["avg_heart_rate"].notna() & m["pm25env"].notna()]
        m = m[m["avg_heart_rate"].between(*HR_RANGE) & m["pm25env"].between(*PM_RANGE)]
        s["rows_kept"] = len(m)
        if m.empty:
            s["note"] = "no minutes with both heart rate and PM2.5"
            return None, s
        m = m.copy()
        for c, (lo_, hi_) in (("temp", TEMP_RANGE), ("humidity", HUM_RANGE)):
            if c in m.columns:
                m[c] = m[c].where(m[c].between(lo_, hi_))
        m.insert(0, "pid", pid)
        m.insert(1, "city", city)
        m.insert(2, "season", season)
        m.insert(4, "day_number", (m["datetime"].dt.normalize() - g["datetime"].min().normalize()).dt.days + 1)
        return m, s
    except Exception as e:  # keep going, report the problem
        s["note"] = f"error: {type(e).__name__}: {e}"
        return None, s


def device_of(name):
    n = name.lower()
    if "garmin" in n:
        return "garmin"
    if "uhoo" in n:
        return "uhoo"
    if "ppm" in n or "pm sensor" in n or "pm_sensor" in n or "pmsensor" in n:
        return "ppm"
    return None


def season_of(name):
    n = name.upper()
    return "summer" if "SUMMER" in n else "winter" if "WINTER" in n else None


def clean_stem(stem):
    """Normalise file stems so the Garmin and PPM file of one participant pair up."""
    s = stem.upper().strip()
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"_(PPM|GARMIN|HR|PM|SENSOR|SENSORS)$", "", s)
    return s


def discover(root):
    """Find device files anywhere below root. The device folder is the first folder in the path whose name
    identifies Garmin / PPM / uHoo; the city is the folder above it (or the root folder itself)."""
    items, report, n_uhoo = {}, [], 0
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in EXTS or f.name.startswith(("._", "~$")):
            continue
        parts = f.relative_to(root).parts
        folders = parts[:-1]
        dev, di = None, None
        for i, p in enumerate(folders):
            d = device_of(p)
            if d:
                dev, di = d, i
                break
        if dev is None:  # last resort: device in the file name
            dev = device_of(f.stem)
        if dev is None:
            report.append((str(f.relative_to(root)), "", "", "", "skipped: device not recognised"))
            continue
        city = folders[di - 1] if (di is not None and di > 0) else (folders[0] if (di is None and folders) else root.name)
        season = None
        for p in (folders[di + 1:] if di is not None else folders):
            season = season_of(p)
            if season:
                break
        season = season or season_of(f.stem) or "unknown"
        report.append((str(f.relative_to(root)), city.title(), dev, season, "uHoo (not merged)" if dev == "uhoo" else "ok"))
        if dev == "uhoo":
            n_uhoo += 1
            continue
        items.setdefault((city.title(), season, clean_stem(f.stem)), {})[dev] = str(f)
    return items, n_uhoo, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-valid-minutes", type=int, default=30)
    a = ap.parse_args()

    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    items, n_uhoo, report = discover(root)
    pd.DataFrame(report, columns=["file", "city", "device", "season", "status"]).to_csv(out / "discovery_report.csv", index=False)
    if not items:
        sys.exit(f"No GARMIN / PPM files found under {root}. See {out / 'discovery_report.csv'}")
    tasks = sorted(items.items())

    by_city = pd.Series([k[0] for k, _ in tasks]).value_counts().sort_index()
    print("Participant-seasons found per city:")
    print(by_city.to_string())
    print(f"Total {len(tasks)} ({n_uhoo} uHoo files skipped). Processing with {a.workers} workers...")

    kept, summary = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (m, s) in enumerate(ex.map(process, tasks, chunksize=1), 1):
            summary.append(s)
            if m is not None:
                kept.append(m)
            if i % 20 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}")

    summ = pd.DataFrame(summary)
    summ.to_csv(out / "participant_summary.csv", index=False)
    if not kept:
        sys.exit("No usable rows. See participant_summary.csv for the reasons.")
    df = pd.concat(kept, ignore_index=True)
    df.to_csv(out / "hr_pm25_minute.csv", index=False)

    df["hour"] = df["datetime"].dt.floor("h")
    num = [c for c in df.columns if df[c].dtype.kind in "fi" and c != "day_number"]
    hourly = (df.groupby(["pid", "city", "season", "hour"])
                .agg(**{c: (c, "mean") for c in num}, n_valid_minutes=("datetime", "size")).reset_index())
    hourly = hourly[hourly["n_valid_minutes"] >= a.min_valid_minutes]
    hourly.to_csv(out / "hourly.csv", index=False)

    ok = summ["rows_kept"] > 0
    print(f"\nParticipant-seasons with usable data: {ok.sum()} of {len(summ)}")
    print("Usable per city:")
    print(summ[ok].groupby("city").size().to_string())
    print(f"Rows with HR + PM2.5: {len(df):,} | hourly rows: {len(hourly):,}")
    probs = summ[summ["note"] != ""]
    if len(probs):
        print(f"{len(probs)} participant-seasons with notes (see participant_summary.csv):")
        print(probs["note"].value_counts().head(5).to_string())
    print(f"Outputs in {out}")


if __name__ == "__main__":
    main()