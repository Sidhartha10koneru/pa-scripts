"""cramers_v.py - association of each input field with the PA label (Cramer's V, 0 = none, 1 = perfect), radiology
training data, next to the model's own importance. Aggregates only.

Data : labelled radiology lines (CPT 70010-79999), Jan 2022 - Apr 2026, LABEL_V7_STRICT TRUE / FALSE (ambiguous dropped).
Per field (values on < 20 lines grouped as "other", blanks kept as "(blank)", as the model does):
  cramers_v       sqrt(chi2 / n) for a yes/no label (= |correlation| for a 2-value field)
  cramers_v_corr  bias-corrected (Bergsma 2013): removes the lift fields with many values get by chance
  model_gain_%    the frozen model's share of total gain
--protected adds SEX and ETHNICITY rows for reference only (they are NOT model inputs).

Run from Global_prd_rules:   python -u pa_demo/cramers_v.py   [--protected]      (~5 min)
Writes cramers_v.csv and pa_rate_by_value.csv (PA rate per value with >= 1,000 lines, for the dot plot;
provider and diagnosis values unlabelled).
"""
import os
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.fs as pafs
import pyarrow.parquet as pq

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--protected", action="store_true", help="also SEX / ETHNICITY, for reference only (never model inputs)")
ARGS = ap.parse_args()
PROT = ["SEX", "ETHNICITY"] if ARGS.protected else []
P = "cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{y}_std.parquet"
MODEL = "final_poc_v1_v7strict_20261130/run/models/lgb_ctx_full.txt"
COLS = ["FINAL_CPT", "FINAL_MODIFIERS", "PLACE_OF_SERVICE_CODE", "PAYOR", "PLAN", "PRODUCT_NAME", "Primary_DX",
        "SPECIALTY", "SERVICEPROVIDERNPI", "QUANTITY", "BIRTH_DATE", "SERVICEDATE", "LABEL_V7_STRICT"] + PROT
EX_CPT = ["70553", "71046", "74178", "74176", "77063", "77067", "76536", "72197", "71271", "76816"]

fs = pafs.S3FileSystem()
parts = []
for y in range(2022, 2027):
    have = set(pq.read_schema(P.format(y=y), filesystem=fs).names)
    d = pd.read_parquet(P.format(y=y), columns=[c for c in COLS if c in have], filesystem=fs)
    for c in PROT:
        if c not in d:
            d[c] = None                                          # column missing that year -> "(blank)"
    d["cpt"] = d.FINAL_CPT.astype(str).str.replace(r"\.0$", "", regex=True)
    dos = pd.to_datetime(d.SERVICEDATE, errors="coerce")
    d = d[pd.to_numeric(d.cpt, errors="coerce").between(70010, 79999) & (dos <= "2026-04-30")]
    d["y"] = d.LABEL_V7_STRICT.astype(str).str.strip().str.upper().map({"TRUE": 1, "FALSE": 0})
    d = d.dropna(subset=["y"])
    parts.append(d)
    print(y, f"{len(d):,} labelled radiology lines", flush=True)
d = pd.concat(parts, ignore_index=True)
del parts


def clean(s):
    s = s.astype(str).str.upper().str.replace(r"\bAS OF\b.*$", "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    return s.where(~s.isin(["", "NAN", "NONE", "<NA>", "NULL"]), "(blank)")


def txt(s):
    s = s.astype(str).str.strip().str.replace(r"^(\d+)\.0+$", r"\1", regex=True).str.upper()
    return s.where(~s.isin(["", "NAN", "NONE", "<NA>", "NULL"]), "(blank)")


dob, dos = pd.to_datetime(d.BIRTH_DATE, errors="coerce"), pd.to_datetime(d.SERVICEDATE, errors="coerce")
age = (dos.dt.year - dob.dt.year) - ((dos.dt.month * 100 + dos.dt.day) < (dob.dt.month * 100 + dob.dt.day)).astype(int)
dx = d.Primary_DX.astype(str).str.upper().str.replace(".", "", regex=False).str.strip()
F = pd.DataFrame({
    "CPT": d.cpt,
    "payer + plan": clean(d.PAYOR) + " | " + clean(d.PLAN),
    "payer": clean(d.PAYOR),
    "product": clean(d.PRODUCT_NAME),
    "diagnosis group (3 char)": txt(dx.str[:3]),
    "diagnosis (full code)": txt(dx),
    "provider NPI": txt(d.SERVICEPROVIDERNPI),
    "specialty": clean(d.SPECIALTY),
    "place of service": txt(d.PLACE_OF_SERVICE_CODE),
    "modifier": txt(d.FINAL_MODIFIERS),
    "quantity": txt(d.QUANTITY),
    "age band": pd.cut(age.where(age.between(0, 120)), [-1, 17, 39, 64, 200],
                       labels=["0-17", "18-39", "40-64", "65+"]).astype(str).replace("nan", "(blank)"),
})
y = d.y.values.astype(float)
n = len(y)
print(f"\nlines: {n:,}   PA rate: {y.mean():.2%}\n", flush=True)
for c in PROT:
    F[c + " (not a model input)"] = clean(d[c])

GAIN = {"CPT": "FINAL_CPT", "payer + plan": "PAYOR_PLAN_CLEAN", "payer": "PAYOR_CLEAN", "product": "PRODUCT_NAME",
        "diagnosis group (3 char)": "DX3", "diagnosis (full code)": "Primary_DX", "provider NPI": "SERVICEPROVIDERNPI",
        "specialty": "SPECIALTY", "place of service": "PLACE_OF_SERVICE_CODE", "modifier": "FINAL_MODIFIERS",
        "quantity": "QUANTITY", "age band": "PAT_AGE"}
b = lgb.Booster(model_file=MODEL)
g = pd.Series(b.feature_importance("gain"), index=b.feature_name())
g = g / g.sum()

rows = []
for name in F.columns:
    v = F[name]
    cnt = v.value_counts()
    v = v.where(v.map(cnt) >= 20, "other")
    t = pd.crosstab(v.values, y)                                   # values x {0, 1}
    obs = t.values.astype(float)
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / n
    chi2 = ((obs - exp) ** 2 / np.where(exp > 0, exp, 1)).sum()
    k, r = obs.shape
    phi2 = chi2 / n
    V = np.sqrt(phi2 / max(min(k, r) - 1, 1))
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    kc, rc = k - (k - 1) ** 2 / (n - 1), r - (r - 1) ** 2 / (n - 1)
    Vc = np.sqrt(phi2c / max(min(kc - 1, rc - 1), 1e-9))
    rows.append({"field": name, "values": int(k), "cramers_v": round(float(V), 3), "cramers_v_corr": round(float(Vc), 3),
                 "model_gain_%": round(100 * g.get(GAIN.get(name, ""), 0), 1) if name in GAIN else None})
    print(f"  done: {name}", flush=True)

res = pd.DataFrame(rows).sort_values("cramers_v_corr", ascending=False)
pd.set_option("display.width", 200)
print("\nAssociation with the PA label (Cramer's V) vs the model's importance")
print(res.to_string(index=False))
res.to_csv("cramers_v.csv", index=False)

# ---- per-value PA rates for the dot plot: values with >= 1,000 lines; provider and diagnosis values unlabelled
NOLABEL = {"provider NPI", "diagnosis (full code)", "diagnosis group (3 char)"}
dots = []
for name in [c for c in F.columns if c in GAIN]:
    t = pd.DataFrame({"v": F[name].values, "y": y}).groupby("v").y.agg(["count", "mean"])
    t = t[t["count"] >= 1000].sort_values("mean")
    for i, (val, r) in enumerate(t.iterrows()):
        dots.append({"field": name, "value": f"#{i + 1}" if name in NOLABEL else str(val),
                     "lines": int(r["count"]), "PA_rate_%": round(100 * r["mean"], 2)})
dots = pd.DataFrame(dots)
dots.to_csv("pa_rate_by_value.csv", index=False)
print("\nValues with >= 1,000 lines per field (for the dot plot)")
print(dots.groupby("field").agg(values=("lines", "size"), lines=("lines", "sum"),
                                lowest=("PA_rate_%", "min"), highest=("PA_rate_%", "max")).to_string())
print("\nwritten cramers_v.csv, pa_rate_by_value.csv (aggregates only; provider / diagnosis values unlabelled)")
