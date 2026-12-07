"""
debug_parity.py - which field does pa_predict.py encode differently from training?

1. Rebuilds the test features with the FROZEN folder's own code (code/: pa_base_adapter, pa_experiments, pa_exp_cat,
   pa_exp_rad): same load, label, cleaning, add_dx, PAT_AGE; then apply_categories with the frozen categories.
2. Checks that this reproduces test_preds exactly (it should: it is the training path).
3. Builds the same lines through pa_predict.PAPredictor from the raw columns, and compares field by field:
   mismatches per feature + a few examples (raw value | training category | pa_predict category).

Aggregates and category values only (no CSN / patient fields printed).

  python pa_demo/debug_parity.py --frozen final_poc_v1_v7strict_20261130
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--frozen", default="final_poc_v1_v7strict_20261130")
ap.add_argument("--year", type=int, default=2026)
a = ap.parse_args()

info = json.load(open(f"{a.frozen}/run/split_info.json"))
for k, v in info.get("env", {}).items():                 # the PA_* settings of the frozen run
    os.environ.setdefault(k, str(v))
os.environ.setdefault("PA_LABEL_COL", info.get("label_col", "LABEL_V7_STRICT"))
os.environ.setdefault("PA_BASE_PATH", info.get("base_path", ""))
os.environ.setdefault("PA_QUALITY_MODE", info.get("quality_mode", "exclude"))
print("frozen env:", {k: os.environ.get(k) for k in sorted(os.environ) if k.startswith("PA_")})

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(f"{a.frozen}/code"))      # frozen training code first
import pa_base_adapter as pb  # noqa: E402
import pa_experiments as pe  # noqa: E402
try:
    import pa_exp_rad  # noqa: F401,E402
except ImportError:
    sys.path.insert(1, os.getcwd())
    import pa_exp_rad  # noqa: F401,E402
print("training code from:", pb.__file__, pe.__file__, pa_exp_rad.__file__)
sys.path.insert(0, here)
from pa_predict import PAPredictor  # noqa: E402

pb.INCLUDE_SECONDARY = bool(info.get("include_secondary"))
pb.DEDUP_KEEP_TRUE = bool(info.get("dedup_keep_true", True))
cmd = info["command"].split()
extra = cmd[cmd.index("--extra-feats") + 1:] if "--extra-feats" in cmd else []
extra = [x for x in extra[:next((i for i, x in enumerate(extra) if x.startswith("--")), len(extra))]]
print("extra feats:", extra, "| include_secondary:", pb.INCLUDE_SECONDARY)

import pyarrow.fs as pafs  # noqa: E402
raw_cols = [c for c in pb.BASE_FEATS if c not in (pb.PAYOR_F, pb.PLAN_F)] + [pb.PAYOR_NAME, pb.PLAN_NAME]
load_extra = [("Primary_DX" if c == "DX3" else c) for c in extra]
cols = list(dict.fromkeys([pb.CSN, pb.LABEL, pb.DATE, pb.FILING] + raw_cols + load_extra))
d = pb.load([a.year], cols, 1.0, pafs.S3FileSystem())
d = pe.add_dx(d, extra)

t = pd.read_parquet(f"{a.frozen}/run/test_preds.parquet")
t = t.loc[:, ~t.columns.duplicated()]
pc = [c for c in t.columns if c.startswith("p_")][0]
t = t[pd.to_numeric(t.SRC_YEAR, errors="coerce") == a.year] if "SRC_YEAR" in t else t
d = d.drop_duplicates("SRC_ROW").set_index("SRC_ROW")
rows = pd.to_numeric(t.SRC_ROW).astype(int).values
missing = ~np.isin(rows, d.index)
print(f"test lines {len(t):,}; not found after training prep: {missing.sum():,}")
tt, rr = t[~missing], rows[~missing]
D = d.loc[rr].reset_index()

m = PAPredictor(f"{a.frozen}/run/models")
feats = m.feats
Xtr = pb.apply_categories(D, m.cats, feats).reset_index(drop=True)
ptr = m.booster.predict(Xtr)
ref = pd.to_numeric(tt[pc]).values
print(f"\n[1] training path vs test_preds: max |diff| {np.abs(ptr - ref).max():.2e}  (should be ~0)")

# pa_predict from the raw source columns
src = pd.read_parquet(pb.BASE_PATH.format(year=a.year).replace("s3://", ""), filesystem=pafs.S3FileSystem(),
                      columns=[c for c in ["FINAL_CPT", "FINAL_MODIFIERS", "PLACE_OF_SERVICE_CODE", "PAYOR", "PLAN",
                                           "Primary_DX", "SPECIALTY", "SERVICEPROVIDERNPI", "PRODUCT_NAME", "QUANTITY",
                                           "BIRTH_DATE", pb.DATE]])
R = src.iloc[rr].reset_index(drop=True)
dob, dos = pd.to_datetime(R.BIRTH_DATE, errors="coerce"), pd.to_datetime(R[pb.DATE], errors="coerce")
age = (dos.dt.year - dob.dt.year) - ((dos.dt.month * 100 + dos.dt.day) < (dob.dt.month * 100 + dob.dt.day)).astype(int)
R["PAT_AGE"] = age.where(age.between(0, 120)).clip(upper=90)
R = R.drop(columns=["BIRTH_DATE", pb.DATE])
Xp, _, _ = m.frame(R.to_dict("records"))
pp = m.booster.predict(Xp)
print(f"[2] pa_predict vs test_preds: max |diff| {np.abs(pp - ref).max():.2e}; lines > 1e-9: {(np.abs(pp - ref) > 1e-9).sum():,}")

print("\n[3] per feature: lines where pa_predict's value differs from training's")
for f in feats:
    A = Xtr[f].astype(object).where(Xtr[f].notna(), "<missing>").astype(str)
    B = Xp[f].astype(object).where(Xp[f].notna(), "<missing>").astype(str)
    bad = (A.values != B.values)
    print(f"  {f:<24} {bad.sum():>8,}")
    if bad.any():
        rawcol = {"PAYOR_CLEAN": "PAYOR", "PAYOR_PLAN_CLEAN": "PLAN", "DX3": "Primary_DX"}.get(f, f)
        ex = pd.DataFrame({"raw": R[rawcol].iloc[np.where(bad)[0]].map(repr).values if rawcol in R else "",
                           "training_dtype": str(D[f].dtype) if f in D else "", "training": A[bad].values,
                           "pa_predict": B[bad].values}).value_counts().head(6)
        print("      " + ex.to_string().replace("\n", "\n      "))
print("\nraw dtypes:", R.dtypes.astype(str).to_dict())
os._exit(0)\\

cd ~/user-default-efs/ksidhar/Global_prd_rules
python pa_demo/debug_parity.py --frozen final_poc_v1_v7strict_20261130 2>&1 | tail -60
