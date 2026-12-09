"""Which input fields matter, and what happens if one is NOT available at inference?

Frozen model, May-Jul 2026 test lines (same rows as check_parity.py), three-way cut-offs unchanged.
  [1] global importance: share of total gain per model feature
  [2] blank product in the test data: how often, and the PA rate when blank vs present
  [3] field-missing test: blank ONE input field on every line (as if the request never had it), re-score,
      compare with all fields present: AUC-PR, TP / FP / FN / review, precision, decided recall, PA missed
      if review is not done. The biggest drop = the field the model depends on most.

Run from Global_prd_rules (where final_poc_v1_v7strict_20261130/ is):
  python -u pa_demo/field_check.py                    # ~ few minutes; prints only aggregates
  python -u pa_demo/field_check.py --limit 20000      # quick look
Writes field_check.csv (aggregates only, no IDs).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.fs as pafs
import lightgbm as lgb
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pa_predict import PAPredictor  # noqa: E402
from check_parity import DATA, RAW  # noqa: E402

FIELDS = {"product": "PRODUCT_NAME", "plan": "PLAN", "payer": "PAYOR", "cpt": "FINAL_CPT",
          "modifier": "FINAL_MODIFIERS", "place of service": "PLACE_OF_SERVICE_CODE", "diagnosis": "Primary_DX",
          "specialty": "SPECIALTY", "provider NPI": "SERVICEPROVIDERNPI", "quantity": "QUANTITY", "age": "PAT_AGE"}

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="final_poc_v1_v7strict_20261130/run")
ap.add_argument("--data", default=DATA)
ap.add_argument("--months", default="5,6,7")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

# ---------- test lines, rebuilt exactly as check_parity does
t = pd.read_parquet(f"{a.run}/test_preds.parquet")
t = t.loc[:, ~t.columns.duplicated()]
if "SRC_YEAR" in t:
    t = t[pd.to_numeric(t.SRC_YEAR, errors="coerce") == 2026]
path = a.data.format(year=2026)
fs = pafs.S3FileSystem() if path.startswith("s3://") else None
raw = pd.read_parquet(path.replace("s3://", "") if fs else path, columns=RAW, filesystem=fs)
r = raw.iloc[pd.to_numeric(t.SRC_ROW).astype(int).values].reset_index(drop=True)
y_all = pd.to_numeric(t["y"]).values
dob, dos = pd.to_datetime(r.BIRTH_DATE, errors="coerce"), pd.to_datetime(r.SERVICEDATE, errors="coerce")
age = (dos.dt.year - dob.dt.year) - ((dos.dt.month * 100 + dos.dt.day) < (dob.dt.month * 100 + dob.dt.day)).astype(int)
r["PAT_AGE"] = age.where(age.between(0, 120)).clip(upper=90)
keep = dos.dt.month.isin([int(x) for x in a.months.split(",")]).values
r, y = r[keep].drop(columns=["BIRTH_DATE", "SERVICEDATE"]).reset_index(drop=True), y_all[keep]
if a.limit:
    r, y = r.head(a.limit), y[: a.limit]
print(f"test lines (months {a.months}): {len(r):,}   PA lines: {int(y.sum()):,}\n")

m = PAPredictor(os.path.join(a.run, "models"))

# ---------- [1] global importance
b = m.booster
g = pd.Series(b.feature_importance("gain"), index=b.feature_name())
print("[1] share of total gain (whole model), top 12")
print((g / g.sum()).sort_values(ascending=False).head(12).map("{:.1%}".format).to_string(), "\n")

# ---------- [2] blank product in the data
blank = r.PRODUCT_NAME.isna() | (r.PRODUCT_NAME.astype(str).str.strip().isin(["", "nan", "None", "<NA>"]))
print("[2] product blank in the test lines")
print(f"  blank: {blank.mean():.1%} of lines   PA rate blank {y[blank.values].mean() if blank.any() else float('nan'):.1%}"
      f"   PA rate with product {y[~blank.values].mean():.1%}\n")


def metrics(p):
    dec = np.where(p >= m.t_flag, "R", np.where(p < m.t_low, "N", "V"))
    tp, fp = ((dec == "R") & (y == 1)).sum(), ((dec == "R") & (y == 0)).sum()
    fn, tn = ((dec == "N") & (y == 1)).sum(), ((dec == "N") & (y == 0)).sum()
    rv, rv_pa = (dec == "V").sum(), ((dec == "V") & (y == 1)).sum()
    return {"AUC-PR": average_precision_score(y, p), "TP": tp, "FP": fp, "FN": fn, "review": rv,
            "precision": tp / max(tp + fp, 1), "decided recall": tp / max(tp + fn, 1),
            "review %": rv / len(y), "PA missed w/o review": fn + rv_pa}


def score(df):
    return np.array([o["score"] for o in m.predict(df.to_dict("records"))])


rows = [{"field blanked": "(none - all fields present)", **metrics(score(r))}]
for name, col in FIELDS.items():
    d = r.copy()
    d[col] = np.nan if col in ("PAT_AGE", "QUANTITY") else None
    rows.append({"field blanked": name, **metrics(score(d))})
    print(f"  done: {name}", flush=True)

res = pd.DataFrame(rows)
base = res.iloc[0]
res["AUC-PR drop"] = base["AUC-PR"] - res["AUC-PR"]
res = pd.concat([res.iloc[:1], res.iloc[1:].sort_values("AUC-PR drop", ascending=False)])
res.to_csv("field_check.csv", index=False)
fmt = res.copy()
for c in ["AUC-PR", "AUC-PR drop"]:
    fmt[c] = fmt[c].map("{:.3f}".format)
for c in ["precision", "decided recall", "review %"]:
    fmt[c] = fmt[c].map("{:.1%}".format)
print("\n[3] blank one field on every line (as if not available at inference); sorted by AUC-PR drop")
print(fmt.to_string(index=False))
print("\nwritten field_check.csv")



cp <saved>/field_check.py pa_demo/        # next to check_parity.py
python -u pa_demo/field_check.py --limit 20000   # quick look, ~1 min
python -u pa_demo/field_check.py                 # full May–Jul, a few minutes
