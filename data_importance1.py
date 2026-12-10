"""data_importance.py - how much each input field tells us about PA in the TRAINING data (no model involved),
next to the model's own importance. Aggregates only; nothing at claim level is written.

Data : labelled radiology lines (CPT 70010-79999), service date Jan 2022 - Apr 2026, LABEL_V7_STRICT
       TRUE = PA, FALSE = not PA, AMBIGUOUS dropped (as in training).
Per field (values on < 20 lines grouped as "other", blanks kept as "(blank)", as the model does):
  info_gain_%   share of the uncertainty about PA removed by knowing the field (entropy reduction), measured on a
                20% holdout with rates learned on the other 80% - so fields with thousands of values (NPI,
                diagnosis) don't look informative just by memorising.
  rate_p10..p90 spread of PA rates across the field's values with >= 1,000 lines, weighted by lines
                (10th, 25th, 50th, 75th, 90th percentile), plus min / max - for the range plot
  model_gain_%  the frozen model's share of total gain for that field
Also prints PA rates for a few example CPTs and for age bands (for the slide's examples).

Run from Global_prd_rules:   python -u pa_demo/data_importance.py        (~5-10 min)
Writes data_importance.csv and data_importance_examples.csv (aggregates only).
"""
import os
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.fs as pafs

P = "cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{y}_std.parquet"
MODEL = "final_poc_v1_v7strict_20261130/run/models/lgb_ctx_full.txt"
COLS = ["FINAL_CPT", "FINAL_MODIFIERS", "PLACE_OF_SERVICE_CODE", "PAYOR", "PLAN", "PRODUCT_NAME", "Primary_DX",
        "SPECIALTY", "SERVICEPROVIDERNPI", "QUANTITY", "BIRTH_DATE", "SERVICEDATE", "LABEL_V7_STRICT"]
EX_CPT = ["70553", "71046", "74178", "74176", "77063", "77067", "76536", "72197", "71271", "76816"]

fs = pafs.S3FileSystem()
parts = []
for y in range(2022, 2027):
    d = pd.read_parquet(P.format(y=y), columns=COLS, filesystem=fs)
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
print(f"\nlines: {len(y):,}   PA rate: {y.mean():.2%}\n", flush=True)

rng = np.random.default_rng(42)
tr = rng.random(len(y)) < 0.8
p0 = y[tr].mean()


def ll(y_, p_):
    p_ = np.clip(p_, 1e-6, 1 - 1e-6)
    return -np.mean(y_ * np.log2(p_) + (1 - y_) * np.log2(1 - p_))


base = ll(y[~tr], np.full((~tr).sum(), p0))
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
    cnt = v[tr].value_counts()
    v = v.where(v.map(cnt).fillna(0) >= 20, "other")                 # rare values grouped, as the model does
    st = pd.DataFrame({"v": v[tr].values, "y": y[tr]}).groupby("v").y.agg(["sum", "count"])
    rate = (st["sum"] + 20 * p0) / (st["count"] + 20)                 # smoothed rate per value (80% part)
    ph = v[~tr].map(rate).fillna(p0).values
    big = st[(st["count"] >= 1000) & (st.index != "other")]
    r = big["sum"] / big["count"]
    w = big["count"] / big["count"].sum()                             # line-weighted percentiles of value-level rates
    def wq(q):
        if not len(r):
            return None
        o = np.argsort(r.values)
        cw = np.cumsum(w.values[o])
        return round(100 * r.values[o][min(np.searchsorted(cw, q), len(cw) - 1)], 1)
    rows.append({"field": name, "values": int((st["count"] >= 20).sum()), "values_1000+": int(len(r)),
                 "info_gain_%": round(100 * (1 - ll(y[~tr], ph) / base), 1),
                 "rate_p10_%": wq(0.10), "rate_p25_%": wq(0.25), "rate_median_%": wq(0.50),
                 "rate_p75_%": wq(0.75), "rate_p90_%": wq(0.90),
                 "rate_min_%": round(100 * r.min(), 1) if len(r) else None,
                 "rate_max_%": round(100 * r.max(), 1) if len(r) else None,
                 "model_gain_%": round(100 * g.get(GAIN[name], 0), 1)})
    print(f"  done: {name}", flush=True)

res = pd.DataFrame(rows).sort_values("info_gain_%", ascending=False)
pd.set_option("display.width", 250)
print("\nHow much each field tells us about PA (training data) vs the model's importance")
print(res.to_string(index=False))
res.to_csv("data_importance.csv", index=False)

ex = []
c = pd.DataFrame({"CPT": F.CPT, "y": y}).groupby("CPT").y.agg(["count", "mean"])
for k in EX_CPT:
    if k in c.index:
        ex.append({"group": "CPT", "value": k, "lines": int(c.loc[k, "count"]), "PA_rate_%": round(100 * c.loc[k, "mean"], 2)})
a = pd.DataFrame({"age": F["age band"], "y": y}).groupby("age").y.agg(["count", "mean"])
for k in ["0-17", "18-39", "40-64", "65+"]:
    if k in a.index:
        ex.append({"group": "age band", "value": k, "lines": int(a.loc[k, "count"]), "PA_rate_%": round(100 * a.loc[k, "mean"], 2)})
ex = pd.DataFrame(ex)
print("\nExamples for the slide (PA rate in training data)")
print(ex.to_string(index=False))
ex.to_csv("data_importance_examples.csv", index=False)
print("\nwritten data_importance.csv, data_importance_examples.csv (aggregates only)")
