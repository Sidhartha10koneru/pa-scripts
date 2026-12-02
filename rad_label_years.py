"""
rad_label_years.py - radiology PA required / not required / ambiguous per year, for lines and for services.
Radiology = FINAL_CPT exactly 5 digits in 70010-79999. Label LABEL_V7_STRICT.
Service = CSN + CPT: PA if any line TRUE, else not required if any line FALSE, else ambiguous.
Counts only. Writes rad_label_years.csv.

  python rad_label_years.py
"""
import re
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.fs as pafs

BASE = "s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{year}_std.parquet"
LABEL = "LABEL_V7_STRICT"


def fmap(s, fn):
    codes, uniq = pd.factorize(s.astype(object).fillna(""))
    return pd.Series(pd.Series(uniq, dtype=object).map(fn).values[codes], index=s.index)


def lab(v):
    v = str(v).strip().upper()
    return 2 if v in ("TRUE", "1", "1.0") else 1 if v in ("FALSE", "0", "0.0") else 0


rows = []
for y in [2022, 2023, 2024, 2025, 2026]:
    t0 = time.time()
    d = ds.dataset(BASE.format(year=y).replace("s3://", ""), filesystem=pafs.S3FileSystem(), format="parquet")
    try:
        x = d.to_table(columns=["CSN", "FINAL_CPT", LABEL],
                       filter=(ds.field("FINAL_CPT") >= "70010") & (ds.field("FINAL_CPT") <= "79999")).to_pandas()
    except Exception:
        x = d.to_table(columns=["CSN", "FINAL_CPT", LABEL]).to_pandas()
    x["cpt"] = fmap(x.FINAL_CPT, lambda v: str(v).strip().upper().replace(".0", ""))
    n = pd.to_numeric(x.cpt.where(x.cpt.str.fullmatch(r"\d{5}")), errors="coerce")
    x = x[n.between(70010, 79999)].copy()
    x["k"] = fmap(x.CSN, lambda v: re.sub(r"^(\d+)\.0$", r"\1", str(v).strip()))
    x["yl"] = fmap(x[LABEL], lab)
    s = x.groupby(["k", "cpt"]).yl.max()
    for level, v in (("lines", x.yl), ("services", s)):
        c = v.value_counts()
        rows.append({"year": y, "level": level, "PA_required": int(c.get(2, 0)), "not_required": int(c.get(1, 0)),
                     "ambiguous": int(c.get(0, 0)), "total": int(len(v))})
    print(f"[{y}] done ({time.time() - t0:.0f}s)")

R = pd.DataFrame(rows)
for lv in ["lines", "services"]:
    t = R[R.level == lv].set_index("year").drop(columns="level")
    t.loc["all"] = t.sum()
    for c in ["PA_required", "not_required", "ambiguous"]:
        t[c + "_%"] = (t[c] / t.total * 100).round(1)
    t["PA_rate_excl_amb_%"] = (t.PA_required / (t.PA_required + t.not_required) * 100).round(1)
    print(f"\n== {lv}\n{t.to_string()}")
R.to_csv("rad_label_years.csv", index=False)
print("\n-> rad_label_years.csv (counts only)")
