"""shap_summary.py - SHAP explanation of the FROZEN model (LightGBM's built-in TreeSHAP, pred_contrib=True).
No retraining, no extra packages. Prints aggregates only (no CSNs, no patient fields).

Data : May-Jul 2026 test lines rebuilt exactly as check_parity.py does, scored with the frozen model.
Output (log-odds units; + pushes towards PA, - away; the base value is the model's average):
  [1] global importance: mean |SHAP| per field and its share  (compare with gain on the importance slides)
  [2] direction: average SHAP per value for CPT and payer + plan - top 8 pushing towards PA, top 8 away
      (values with >= 200 lines)
  [3] one case explained: SHAP per field for the showcase cases (showcase_cases.json), as a waterfall table

Run from Global_prd_rules:
  python -u pa_demo/shap_summary.py                 # 50,000-line sample, ~2-4 min
  python -u pa_demo/shap_summary.py --n 0           # all lines (slower)
  python -u pa_demo/shap_summary.py --adaptive      # the adaptive (back-off) model used by the demo app
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.fs as pafs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pa_predict import PAPredictor  # noqa: E402
from check_parity import DATA, RAW  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="final_poc_v1_v7strict_20261130/run")
ap.add_argument("--n", type=int, default=50000, help="sample size (0 = all May-Jul lines)")
ap.add_argument("--cases", default="pa_demo_adaptive/model_bo/lookups/showcase_cases.json")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--adaptive", action="store_true", help="explain the adaptive (back-off) model the demo app uses")
ap.add_argument("--bo-model", default="pa_demo_adaptive/model_bo")
ap.add_argument("--bo-code", default="pa_demo_adaptive/bo_code")
a = ap.parse_args()

NAMES = {"FINAL_CPT": "CPT (procedure)", "PAYOR_PLAN_CLEAN": "Payer + plan", "DX3": "Diagnosis group",
         "SERVICEPROVIDERNPI": "Provider NPI", "PAYOR_CLEAN": "Payer", "PRODUCT_NAME": "Product",
         "Primary_DX": "Diagnosis (full code)", "SPECIALTY": "Specialty", "PLACE_OF_SERVICE_CODE": "Place of service",
         "PAT_AGE": "Patient age", "FINAL_MODIFIERS": "Modifier", "QUANTITY": "Quantity"}

# ---------- May-Jul test lines (same rebuild as check_parity / field_check)
t = pd.read_parquet(f"{a.run}/test_preds.parquet")
t = t.loc[:, ~t.columns.duplicated()]
if "SRC_YEAR" in t:
    t = t[pd.to_numeric(t.SRC_YEAR, errors="coerce") == 2026]
path = DATA.format(year=2026)
fs = pafs.S3FileSystem() if path.startswith("s3://") else None
raw = pd.read_parquet(path.replace("s3://", "") if fs else path, columns=RAW, filesystem=fs)
r = raw.iloc[pd.to_numeric(t.SRC_ROW).astype(int).values].reset_index(drop=True)
y = pd.to_numeric(t["y"]).values
dob, dos = pd.to_datetime(r.BIRTH_DATE, errors="coerce"), pd.to_datetime(r.SERVICEDATE, errors="coerce")
age = (dos.dt.year - dob.dt.year) - ((dos.dt.month * 100 + dos.dt.day) < (dob.dt.month * 100 + dob.dt.day)).astype(int)
r["PAT_AGE"] = age.where(age.between(0, 120)).clip(upper=90)
keep = dos.dt.month.isin([5, 6, 7]).values
r, y = r[keep].drop(columns=["BIRTH_DATE", "SERVICEDATE"]).reset_index(drop=True), y[keep]
if a.n and a.n < len(r):
    idx = np.random.default_rng(a.seed).choice(len(r), a.n, replace=False)
    r, y = r.iloc[idx].reset_index(drop=True), y[idx]
print(f"lines explained: {len(r):,}   PA lines: {int(y.sum()):,}", flush=True)

if a.adaptive:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pa_demo_adaptive"))
    from pa_predict_bo import PAPredictorBO  # noqa: E402
    m = PAPredictorBO(a.bo_model, a.bo_code, lookup_dir=os.path.join(a.bo_model, "lookups"))
    app_snapshot = m.snapshot
    print("model: ADAPTIVE (back-off), history snapshots:", m.snapshots, flush=True)
    # test lines use the snapshot of their own month (as in the evaluation), so no later claims leak in
    mon = dos[keep].dt.month.values
    if a.n and a.n < len(mon):
        mon = mon[idx]
    parts = []
    for mm in sorted(set(mon)):
        snap = next((x for x in m.snapshots if f"2026-{mm:02d}" in x), m.snapshots[-1])
        m.set_snapshot(snap)
        sel = np.where(mon == mm)[0]
        Xm, _, _ = m.frame(r.iloc[sel].to_dict("records"))
        Xm.index = sel
        parts.append(Xm)
        print(f"  month {mm}: {len(sel):,} lines, history snapshot {snap}", flush=True)
    X = pd.concat(parts).sort_index()
    m.set_snapshot(app_snapshot)
else:
    m = PAPredictor(os.path.join(a.run, "models"), impute=None)
    print("model: FROZEN", flush=True)
    X, rows, _ = m.frame(r.to_dict("records"))
C = m.booster.predict(X, pred_contrib=True)               # last column = base value
S = pd.DataFrame(C[:, :-1], columns=X.columns)
BO = [c for c in S.columns if c.startswith("bo_")]
if BO:
    S["HISTORY"] = S[BO].sum(axis=1)
    S = S.drop(columns=BO)
    NAMES["HISTORY"] = "History table (CPT x payer PA rates)"
base = C[0, -1]
sig = lambda z: 1 / (1 + np.exp(-z))
print(f"base value (average log-odds): {base:.3f}  = {sig(base):.1%} before any field is known\n")

# ---------- [1] global importance
g = S.abs().mean().rename(index=NAMES).sort_values(ascending=False)
out = pd.DataFrame({"mean_abs_shap": g.round(3), "share_%": (100 * g / g.sum()).round(1)})
print("[1] Global SHAP importance (mean |SHAP| per field)")
print(out.to_string(), "\n")
out.to_csv("shap_global.csv")

# ---------- [2] direction for CPT and payer + plan
def direction(col, label, show_names=True):
    v = X[col].astype(str).values
    d = pd.DataFrame({"value": v, "shap": S[col].values, "y": y}).groupby("value").agg(
        lines=("shap", "size"), mean_shap=("shap", "mean"), PA_rate=("y", "mean"))
    d = d[(d.lines >= 200) & ~d.index.isin(["nan", "None", "<NA>"])].sort_values("mean_shap")
    d["PA_rate"] = (100 * d.PA_rate).round(1)
    d["mean_shap"] = d.mean_shap.round(2)
    print(f"[2] {label}: values pushing most TOWARDS PA (+) and AWAY (-), >= 200 lines")
    print(pd.concat([d.tail(8)[::-1], d.head(8)]).to_string(), "\n")
    d.to_csv(f"shap_direction_{col}.csv")


direction("FINAL_CPT", "CPT")
direction("PAYOR_PLAN_CLEAN", "Payer + plan")

# ---------- [3] showcase cases explained
if os.path.exists(a.cases):
    cases = json.load(open(a.cases))
    Xc, _, _ = m.frame([c["input"] for c in cases])
    Cc = m.booster.predict(Xc, pred_contrib=True)
    cols = list(Xc.columns)
    if any(c.startswith("bo_") for c in cols):
        bo_i = [i for i, c in enumerate(cols) if c.startswith("bo_")]
        keep_i = [i for i, c in enumerate(cols) if not c.startswith("bo_")]
        Cc = np.column_stack([Cc[:, keep_i], Cc[:, bo_i].sum(1), Cc[:, -1]])
        Xc = Xc[[cols[i] for i in keep_i]].assign(HISTORY=0)
    print("[3] Showcase cases explained (log-odds; base = average before any field)"
          + (f"  - history snapshot {m.snapshot} (as in the app)" if a.adaptive else ""))
    for i, c in enumerate(cases[:10]):
        s = pd.Series(Cc[i, :-1], index=Xc.columns).rename(index=NAMES).sort_values(key=abs, ascending=False)
        x = c["input"]
        print(f"\n  #{i + 1} {c['case']}  CPT {x.get('cpt')}, {x.get('payer')}  ->  {'adaptive' if a.adaptive else 'frozen'}-model score "
              f"{sig(Cc[i].sum()):.3f}")
        print(f"     base {Cc[i, -1]:+.2f}   " + "   ".join(f"{k} {v:+.2f}" for k, v in s.head(6).items()))
        print(f"     rest of fields {s.iloc[6:].sum():+.2f}   total {Cc[i].sum():+.2f}")
else:
    print(f"[3] skipped: {a.cases} not found")
print("\nwritten shap_global.csv, shap_direction_FINAL_CPT.csv, shap_direction_PAYOR_PLAN_CLEAN.csv (aggregates only)")
