"""Subgroup fairness check for the FROZEN model (no retraining, no model change). Aggregates only.

Same May-Jul 2026 test lines and cut-offs as field_check.py. For each subgroup:
  lines, PA rate, precision, decided recall, missed-PA rate (PA cleared as "not required" / all PA),
  false-alarm rate (not-PA flagged "PA required" / all not-PA), review %, PA missed if review is not done.
Groups: age band, product present/blank, place of service present/blank, top payers (raw names, no mapping),
        top products (raw names). Groups under --min lines are not shown.

Optional --audit: also groups by sex / race / ethnicity columns IF they exist in the source file. These are used
for this audit only, never as model inputs. Check governance sign-off before sharing those rows.

Run from Global_prd_rules:
  python -u pa_demo/fairness_check.py               # writes fairness_check.csv
  python -u pa_demo/fairness_check.py --audit       # + protected-attribute rows (audit only)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.fs as pafs
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pa_predict import PAPredictor  # noqa: E402
from check_parity import DATA, RAW  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="final_poc_v1_v7strict_20261130/run")
ap.add_argument("--data", default=DATA)
ap.add_argument("--months", default="5,6,7")
ap.add_argument("--min", type=int, default=500, help="smallest group shown")
ap.add_argument("--top", type=int, default=10, help="top payers / products by volume")
ap.add_argument("--audit", action="store_true", help="add sex / race / ethnicity groups if present (audit only)")
a = ap.parse_args()

# ---------- test lines, rebuilt exactly as check_parity / field_check do
t = pd.read_parquet(f"{a.run}/test_preds.parquet")
t = t.loc[:, ~t.columns.duplicated()]
if "SRC_YEAR" in t:
    t = t[pd.to_numeric(t.SRC_YEAR, errors="coerce") == 2026]
path = a.data.format(year=2026)
fs = pafs.S3FileSystem() if path.startswith("s3://") else None
p_ = path.replace("s3://", "") if fs else path

audit_cols = []
if a.audit:
    schema = pq.read_schema(p_, filesystem=fs) if fs else pq.read_schema(p_)
    audit_cols = [c for c in schema.names if any(k in c.upper() for k in ("SEX", "GENDER", "RACE", "ETHNIC"))]
    print("audit columns found:", audit_cols or "none")

raw = pd.read_parquet(p_, columns=RAW + audit_cols, filesystem=fs)
r = raw.iloc[pd.to_numeric(t.SRC_ROW).astype(int).values].reset_index(drop=True)
y = pd.to_numeric(t["y"]).values
dob, dos = pd.to_datetime(r.BIRTH_DATE, errors="coerce"), pd.to_datetime(r.SERVICEDATE, errors="coerce")
age = (dos.dt.year - dob.dt.year) - ((dos.dt.month * 100 + dos.dt.day) < (dob.dt.month * 100 + dob.dt.day)).astype(int)
r["PAT_AGE"] = age.where(age.between(0, 120)).clip(upper=90)
keep = dos.dt.month.isin([int(x) for x in a.months.split(",")]).values
r, y = r[keep].reset_index(drop=True), y[keep]
group_src = r.copy()
r = r.drop(columns=["BIRTH_DATE", "SERVICEDATE"] + audit_cols)
print(f"test lines (months {a.months}): {len(r):,}   PA lines: {int(y.sum()):,}\n")

m = PAPredictor(os.path.join(a.run, "models"))
p = np.array([o["score"] for o in m.predict(r.to_dict("records"))])
dec = np.where(p >= m.t_flag, "R", np.where(p < m.t_low, "N", "V"))


def blank(s):
    return s.isna() | s.astype(str).str.strip().isin(["", "nan", "None", "<NA>", "NAN", "NONE"])


def top(s, n):
    s = s.astype(str).str.strip().str.upper().where(~blank(s), "(blank)")
    keep_ = s.value_counts().head(n).index
    return s.where(s.isin(keep_), "(other)")


G = {
    "age band": pd.cut(group_src.PAT_AGE, [-1, 17, 39, 64, 200], labels=["0-17", "18-39", "40-64", "65+"])
                  .astype(str).replace("nan", "(unknown)"),
    "product": np.where(blank(group_src.PRODUCT_NAME), "blank", "present"),
    "place of service": np.where(blank(group_src.PLACE_OF_SERVICE_CODE), "blank", "present"),
    "payer (top)": top(group_src.PAYOR, a.top),
    "product (top)": top(group_src.PRODUCT_NAME, a.top),
}
for c in audit_cols:
    G[f"AUDIT {c}"] = group_src[c].astype(str).str.strip().str.upper().where(~blank(group_src[c]), "(blank)")


def stats(mask):
    yy, dd = y[mask], dec[mask]
    pa, npa = (yy == 1).sum(), (yy == 0).sum()
    tp, fp = ((dd == "R") & (yy == 1)).sum(), ((dd == "R") & (yy == 0)).sum()
    fn = ((dd == "N") & (yy == 1)).sum()
    rv_pa = ((dd == "V") & (yy == 1)).sum()
    return {"lines": int(mask.sum()), "PA rate": pa / max(len(yy), 1), "precision": tp / max(tp + fp, 1),
            "decided recall": tp / max(tp + fn, 1), "missed-PA rate": fn / max(pa, 1),
            "false-alarm rate": fp / max(npa, 1), "review %": (dd == "V").mean(),
            "PA missed w/o review %": (fn + rv_pa) / max(pa, 1)}


rows = [{"group": "ALL", "value": "all lines", **stats(np.ones(len(y), bool))}]
for g, v in G.items():
    v = pd.Series(np.asarray(v))
    for val in v.value_counts().index:
        mask = (v == val).values
        if mask.sum() >= a.min:
            rows.append({"group": g, "value": val, **stats(mask)})

res = pd.DataFrame(rows)
res.to_csv("fairness_check.csv", index=False)
fmt = res.copy()
for c in ["PA rate", "precision", "decided recall", "missed-PA rate", "false-alarm rate", "review %",
          "PA missed w/o review %"]:
    fmt[c] = fmt[c].map("{:.1%}".format)
fmt["lines"] = fmt["lines"].map("{:,}".format)
pd.set_option("display.width", 250)
for g in fmt.group.unique():
    print(fmt[fmt.group == g].drop(columns="group").to_string(index=False), "\n")
print("written fairness_check.csv (aggregates only)")
print("Read: compare missed-PA and false-alarm rates across groups with similar PA rates; big gaps = check.")


cp <saved>/fairness_check.py pa_demo/
python -u pa_demo/fairness_check.py            # age, product/POS blank, top payers, top products
python -u pa_demo/fairness_check.py --audit    # + sex / race / ethnicity, if those columns exist
