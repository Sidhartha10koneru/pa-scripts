"""parity_diag.py - where do package scores differ from the training run's own test scores, and does it matter?

Scores every 2026 test line with the package code (rule families active, the run's saved 'test' snapshot), exactly as
build_bo_v3.py's run_parity step, then reports: how many lines differ (> 1e-12, > 1e-9, > 1e-6), the size of the
differences, whether they sit on lines with blank product / place of service, which CPT families, and whether ANY
decision changes at the v3 cut-offs. Aggregates only. Reads only.

  python -u bo_plus_work/parity_diag.py                    (defaults: pa_model_bo_v3 + exp_rad_v7_strict_api_bo2prodA1v_s42)
"""
import sys

sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.fs as pafs  # noqa: E402

DATA = "s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{year}_std.parquet"
RAW = ["FINAL_CPT", "FINAL_MODIFIERS", "PLACE_OF_SERVICE_CODE", "PAYOR", "PLAN", "Primary_DX", "SPECIALTY",
       "SERVICEPROVIDERNPI", "PRODUCT_NAME", "QUANTITY", "BIRTH_DATE", "SERVICEDATE"]
BLANK = {"", "NAN", "NONE", "NULL", "<NA>", "NAT"}


def blank(s):
    return (s.isna() | s.astype(str).str.strip().str.upper().isin(BLANK)).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default="pa_model_bo_v3")
    ap.add_argument("--run", default="exp_rad_v7_strict_api_bo2prodA1v_s42")
    a = ap.parse_args()
    pkg, run = os.path.abspath(a.pkg), os.path.abspath(a.run)
    sys.path.insert(0, pkg)
    import rad_family_v2 as rf
    rf.patch(os.path.join(pkg, "bo_code"))
    from pa_predict import PAPredictor
    from pa_predict_bo import PAPredictorBO

    c = json.load(open(os.path.join(pkg, "model_bo", "cutoffs.json")))
    tf, tl = c["t_flag"], c["t_low"]
    t = pd.read_parquet(os.path.join(run, "test_preds.parquet"))
    t = t.loc[:, ~t.columns.duplicated()]
    if "SRC_YEAR" in t:
        t = t[pd.to_numeric(t.SRC_YEAR, errors="coerce") == 2026]
    t = t.reset_index(drop=True)
    path = DATA.format(year=2026)
    raw = pd.read_parquet(path.replace("s3://", ""), columns=RAW, filesystem=pafs.S3FileSystem())
    r = raw.iloc[pd.to_numeric(t.SRC_ROW).astype(int).values].reset_index(drop=True)
    del raw
    dob, dos = pd.to_datetime(r.BIRTH_DATE, errors="coerce"), pd.to_datetime(r.SERVICEDATE, errors="coerce")
    age = (dos.dt.year - dob.dt.year) - ((dos.dt.month * 100 + dos.dt.day) < (dob.dt.month * 100 + dob.dt.day)).astype(int)
    r["PAT_AGE"] = age.where(age.between(0, 120)).clip(upper=90)
    r = r.drop(columns=["BIRTH_DATE", "SERVICEDATE"])
    recs = r.to_dict("records")

    P = PAPredictorBO(os.path.join(pkg, "model_bo"), os.path.join(pkg, "bo_code"),
                      lookup_dir=os.path.join(run, "backoff"), snapshot="test", t_flag=tf, t_low=tl)
    X, _, _ = PAPredictor.frame(P, recs)
    F = P.bo_features(None, mapped=P.mapped(recs))
    for col in P.bo_cols:
        X[col] = F[col].values
    p = P.booster.predict(X)
    ref = pd.to_numeric(t["p_lgb_ctx_full"]).values
    d = np.abs(p - ref)
    pb_, sb_ = blank(r.PRODUCT_NAME), blank(r.PLACE_OF_SERVICE_CODE)
    fam = P.mapped(recs)["cpt_family"].astype(str).values

    print(f"lines {len(d):,}; max |diff| {d.max():.3e}; mean {d.mean():.3e}")
    for th in (1e-12, 1e-9, 1e-6):
        print(f"  lines with |diff| > {th:g}: {(d > th).sum():,}")
    k = d > 1e-9
    print("\nwhere the differing lines are (|diff| > 1e-9):")
    print(pd.crosstab(pd.Series(np.where(pb_, "product blank", "product present"), name="product"),
                      pd.Series(k, name="differs")))
    print(pd.crosstab(pd.Series(np.where(sb_, "pos blank", "pos present"), name="place of service"),
                      pd.Series(k, name="differs")))
    print(pd.Series(fam[k]).value_counts().head(8).rename("differing lines by CPT family"))
    print("\nscore range of differing lines:", (np.round(np.quantile(ref[k], [0, .5, 1]), 4) if k.any() else "none"))
    dec = lambda x: np.where(x >= tf, 2, np.where(x < tl, 0, 1))  # noqa: E731
    flips = int((dec(p) != dec(ref)).sum())
    print(f"\ndecisions that differ at cut-offs {tf:.4f} / {tl:.4f}: {flips}")
    near = int(((np.abs(ref - tf) < 1e-4) | (np.abs(ref - tl) < 1e-4)).sum())
    print(f"lines within 1e-4 of a cut-off (could flip on a 1e-5 change): {near}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
