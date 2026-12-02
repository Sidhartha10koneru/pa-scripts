"""
export_service_scores.py - one file of service-level scores + labels for a teammate to run his own cut-off /
three-way analysis on our model. Same service rules as rad_holdout.py / rad_score.py.

One row per labelled radiology service (CSN + CPT); ambiguous services left out:
  CSN, FINAL_CPT, svc_month, set, y (1 = PA, 0 = not PA), score_max, score_primary

  set = "tune"  -> choose t_flag / t_low here
        "test"  -> apply them here and report
  Frozen model (no saved validation): tune = first --tune-months of the test window (May 2026), test = Jun-Jul.
  With --tune-file <run>/val_preds.parquet (time-validation model): tune = Feb-Apr validation, test = May-Jul.

No patient IDs, payer or diagnosis are written. The file still holds CSNs: keep it on EFS / the shared S3 path,
share only with people who have claims-data access.

  python export_service_scores.py exp_rad_v7_strict_api_s42 --out share/frozen_v7_api_service_scores.parquet
  python export_service_scores.py exp_rad_v7_strict_api_tval_s42 --tune-file exp_rad_v7_strict_api_tval_s42/val_preds.parquet \
      --out share/tval_v7_api_service_scores.parquet
"""
import argparse
import os

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.fs as pafs

DATA = "s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_2026_std.parquet"
TRUE_V, FALSE_V = {"TRUE", "1", "1.0"}, {"FALSE", "0", "0.0"}


def key(s):
    return s.astype(object).where(s.notna(), None).map(lambda v: "" if v is None else str(v)) \
        .str.strip().str.replace(r"^(\d+)\.0$", r"\1", regex=True)


def services(t, score_col, lab_col, cpt_from, cpt_to):
    t = t.copy()
    t["k_csn"], t["k_cpt"] = key(t.CSN), key(t.FINAL_CPT).str.upper()
    n = pd.to_numeric(t.k_cpt.where(t.k_cpt.str.fullmatch(r"\d{5}")), errors="coerce")
    t = t[n.between(cpt_from, cpt_to)]
    t["prim"] = key(t.FILING_ORDER_C).eq("1") if "FILING_ORDER_C" in t else True
    g = t.groupby(["k_csn", "k_cpt"])
    S = g.agg(score_max=(score_col, "max"), has_prim=("prim", "max"), lab=(lab_col, "max"),
              date=("SVC_DATE", "min"))
    S["score_primary"] = t[t.prim].groupby(["k_csn", "k_cpt"])[score_col].max().reindex(S.index)
    S["score_primary"] = S.score_primary.where(S.has_prim, S.score_max)
    S = S[S.lab > 0].reset_index()
    S["y"] = (S.lab == 2).astype(int)
    S["svc_month"] = pd.to_datetime(S.date, errors="coerce").dt.to_period("M").astype(str)
    return S.rename(columns={"k_csn": "CSN", "k_cpt": "FINAL_CPT"})[["CSN", "FINAL_CPT", "svc_month", "y", "score_max", "score_primary", "date"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="LABEL_V7_STRICT")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--test-year", type=int, default=2026)
    ap.add_argument("--tune-months", type=int, default=1)
    ap.add_argument("--tune-file", default=None)
    ap.add_argument("--cpt-from", type=int, default=70010)
    ap.add_argument("--cpt-to", type=int, default=79999)
    a = ap.parse_args()

    fs, p = (pafs.S3FileSystem(), a.data.replace("s3://", "")) if a.data.startswith("s3://") else (pafs.LocalFileSystem(), os.path.abspath(a.data))
    L = ds.dataset(p, filesystem=fs, format="parquet").to_table(columns=["CSN", a.label]).to_pandas()
    L["k_csn"] = key(L.CSN)
    v = key(L[a.label]).str.upper()
    L["lab"] = np.where(v.isin(TRUE_V), 2, np.where(v.isin(FALSE_V), 1, 0))

    t = pd.read_parquet(f"{a.run}/test_preds.parquet")
    t = t.loc[:, ~t.columns.duplicated()]
    pc = [c for c in t.columns if c.startswith("p_")][0]
    rows = pd.to_numeric(t.SRC_ROW, errors="coerce")
    if "SRC_YEAR" in t:
        rows = rows.where(pd.to_numeric(t.SRC_YEAR, errors="coerce") == a.test_year)
    ok = rows.notna() & rows.between(0, len(L) - 1)
    r = rows[ok].astype(int).values
    match = (L.k_csn.values[r] == key(t.CSN[ok]).values).mean()
    if match < 0.99:
        raise SystemExit(f"SRC_ROW does not line up with --data (CSN match {match:.1%})")
    t["lab"] = 0
    t.loc[ok, "lab"] = L.lab.values[r]
    T = services(t, pc, "lab", a.cpt_from, a.cpt_to)

    if a.tune_file:
        vp = pd.read_parquet(a.tune_file)
        vp["lab"] = np.where(pd.to_numeric(vp.y, errors="coerce") > 0.5, 2, 1)
        V = services(vp, "p", "lab", a.cpt_from, a.cpt_to)
        V["set"], T["set"] = "tune", "test"
        out = pd.concat([V, T], ignore_index=True)
    else:
        start = pd.to_datetime(T.date).min().to_period("M").to_timestamp()
        split = start + pd.DateOffset(months=a.tune_months)
        T["set"] = np.where(pd.to_datetime(T.date) < split, "tune", "test")
        out = T
    out = out.drop(columns="date")[["CSN", "FINAL_CPT", "svc_month", "set", "y", "score_max", "score_primary"]]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_parquet(a.out, index=False)
    s = out.groupby("set").agg(services=("y", "size"), PA=("y", "sum"), first=("svc_month", "min"), last=("svc_month", "max"))
    print(s.to_string())
    print(f"-> {a.out}  (holds CSNs: keep on EFS / shared S3, claims-data access only)")
    os._exit(0)


if __name__ == "__main__":
    main()
