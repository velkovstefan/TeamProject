"""
Merge Activity Tracker + Environment workbooks (data_env.zip) into analysis-ready tables.

Outputs (in OUT_DIR):
  long_daily.csv        one row per participant x day  (best for within-person analysis)
  wide_participant.csv  one row per participant x phase (7-day averages, for between-person / pre-post)
"""
import re
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "data env")
OUT_DIR = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
A, E = "Activity Tracker Data", "Environment Data"

# (city, phase, group, activity file, activity sheet, environment file, environment sheet)
PAIRS = [
    ("Athens", "pre", None, "Pre intervention average data_PhaseIIa full.xlsx", "DATA",
                            "Pre intervention average data_PhaseIIa full.xlsx", "DATA"),
    ("Athens", "post", None, "Post intervention average data_PhaseIIb full.xlsx", "DATA",
                             "Post intervention average data_PhaseIIb full.xlsx", "DATA"),
    ("Madrid", "pre", None, "Pre Intervention average data_PhaseIIa full.xlsx", "Data",
                            "Pre Intervention average data PhaseIIa full.xlsx", "Data"),
    ("Milan", "pre", None, "Pre intervention average data_PhaseIIa full.xlsx", "Data",
                           "Pre intervention average data_PhaseIIa full.xlsx", "Data"),
    ("Thessaloniki", "pre", "intervention", "Thessaloniki pre and post intervention average data.xlsx", "Dataset Phase IIa",
                                            "Thessaloniki pre and post intervention average data.xlsx", "Dataset Phase IIa"),
    ("Thessaloniki", "post", "intervention", "Thessaloniki pre and post intervention average data.xlsx", "Dataset Phase IIb",
                                             "Thessaloniki pre and post intervention average data.xlsx", "Dataset Phase IIb"),
    ("Thessaloniki", "pre", "control", "Thessaloniki_control group pre and post average data.xlsx", "Dataset Phase IIa",
                                       "Thessaloniki_control group pre and post average data.xlsx", "Dataset Phase IIa"),
    ("Thessaloniki", "post", "control", "Thessaloniki_control group pre and post average data.xlsx", "Dataset Phase IIb",
                                        "Thessaloniki_control group pre and post average data.xlsx", "Dataset Phase IIb"),
]
# Stuttgart: no tracker data (ethics). Madrid/Milan post: no tracker data and no daily exposure.

DAY_RE = re.compile(r"^(?P<var>.+?)_Day(?P<day>\d+)(?:_(?P<suffix>Avg|Intake))?$")
SUMMARY = {  # 7-day summary columns -> clean names
    "HeartRate Average 7Days": "HR_7d", "Steps Average 7Days": "Steps_7d",
    "PM10 average 7days": "PM10_7d", "PM2.5 average 7days": "PM25_7d", "PM1 average 7days": "PM1_7d",
}


def read(city, folder, fname, sheet):
    df = pd.read_excel(ROOT / folder / city / fname, sheet_name=sheet, dtype={"ID": str, "ID ": str})
    df.columns = [str(c).strip() for c in df.columns]
    df["ID"] = df["ID"].astype(str).str.strip()
    return df


def to_long(df):
    """wide (VAR_DayN[_Avg|_Intake]) -> long (ID, day, VAR[_Avg|_Intake])"""
    parts = {}
    for c in df.columns:
        m = DAY_RE.match(c)
        if not m:
            continue
        name = m["var"] + (f"_{m['suffix']}" if m["suffix"] else "")
        parts.setdefault(name, []).append((int(m["day"]), c))
    frames = []
    for name, cols in parts.items():
        s = pd.concat([df[["ID"]].assign(day=d, **{name: df[c]}) for d, c in cols])
        frames.append(s.set_index(["ID", "day"]))
    return pd.concat(frames, axis=1).reset_index()


long_all, wide_all = [], []
for city, phase, group, af, asheet, ef, esheet in PAIRS:
    act, env = read(city, A, af, asheet), read(city, E, ef, esheet)
    key = ["ID"]
    # daily table
    d = to_long(act).merge(to_long(env), on=["ID", "day"], how="inner", suffixes=("", "_env"))
    d = d.loc[:, ~d.columns.str.endswith("_env")]
    # participant table
    summ = {k: v for k, v in SUMMARY.items()}
    a_w = act[["ID"] + [c for c in act.columns if c in summ]].rename(columns=summ)
    e_w = env[["ID"] + [c for c in env.columns if c in summ]].rename(columns=summ)
    w = a_w.merge(e_w, on="ID", how="inner", suffixes=("", "_env"))
    w = w.loc[:, ~w.columns.str.endswith("_env")]
    grp = None
    if group:
        grp = group
    elif "InterventionArea" in act.columns:
        grp = act.set_index("ID")["InterventionArea"].map({True: "intervention", False: "control"})
    for t in (d, w):
        t.insert(0, "city", city)
        t.insert(1, "phase", phase)
        t["group"] = t["ID"].map(grp) if isinstance(grp, pd.Series) else grp
        # IDs can repeat across cities/phases -> make a globally unique participant key
        t.insert(2, "pid", city + "|" + t["ID"])
    long_all.append(d)
    wide_all.append(w)
    print(f"{city:13s} {phase:4s} {str(group or ''):13s} participants={w['ID'].nunique():3d}  daily rows={len(d)}")

long_df = pd.concat(long_all, ignore_index=True)
wide_df = pd.concat(wide_all, ignore_index=True)
long_df.to_csv(OUT_DIR / "long_daily.csv", index=False)
wide_df.to_csv(OUT_DIR / "wide_participant.csv", index=False)
print("\nlong_daily:", long_df.shape, " wide_participant:", wide_df.shape)
