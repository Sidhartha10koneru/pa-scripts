"""
rad_fp_fn.py - where do the remaining false positives (FP) and missed PA (FN) of the frozen model sit?

Uses the same services, scores and cut-offs as the deck (slide 11 / 12):
  services   = CSN + CPT, radiology 70010-79999, label V7 strict, ambiguous left out
  score      = score_primary (primary-line scoring) from export_service_scores.py
  cut-offs   = t_flag / t_low chosen on May (recall 85% / 97%), applied to --eval months (default May-Jul)
  outcome    = TP / FP (score >= t_flag), FN / TN (score < t_low), REVIEW_PA / REVIEW_NOT (in between)

Service attributes (payer, plan, place of service, product, specialty, modifiers, quantity, age band) come from
the primary line (filing order 1, else the highest-scoring line) of the run's test_preds.parquet; columns not in
test_preds are read from --data by SRC_ROW.

Outputs in --out (aggregates only; no CSN, patient or diagnosis field is written unless --sample is given):
  summary.txt                 headline counts and the checks below, also printed
  by_<attr>.csv               per value: services, PA, flagged, FP, FN, review, precision, recall, PA rate,
                              share of all FP / FN; sorted by FP and by FN
  score_bins.csv              where FP and FN sit relative to the cut-offs
  pair_rate.csv               FP / FN by PA rate of their payer x CPT pair (in the same window; descriptive,
                              high-PA pairs with FP may be missing authorizations = label noise, inferred)
  by_month.csv
  sample_fp_fn.csv (--sample) CSN-level review list for an SME: keep on EFS, claims-data access only

  python rad_fp_fn.py --run exp_rad_v7_strict_api_s42 --scores share/frozen_v7_api_service_scores.parquet \
      --out fp_fn_may_jul
"""
import argparse
import os

import numpy as np
import pandas as pd

DATA = "s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_2026_std.parquet"
ATTRS = ["PAYOR_CLEAN", "PAYOR_PLAN_CLEAN", "PLACE_OF_SERVICE_CODE", "PRODUCT_NAME", "SPECIALTY",
         "FINAL_MODIFIERS", "QUANTITY", "PAT_AGE"]


# ---- teammate's cut-off rule (same as teammate_check.find_threshold)
def cut_at_recall(y, s, target):
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(np.asarray(y, bool), s)
    r = r[:-1]
    ok = r >= target
    return float(t[ok].max())


def key(s):
    return s.astype(object).where(s.notna(), None).map(lambda v: "" if v is None else str(v)) \
        .str.strip().str.replace(r"^(\d+)\.0$", r"\1", regex=True)


def primary_line_attrs(run, data, test_year):
    t = pd.read_parquet(f"{run}/test_preds.parquet")
    t = t.loc[:, ~t.columns.duplicated()]
    pc = [c for c in t.columns if c.startswith("p_")][0]
    missing = [c for c in ATTRS if c not in t.columns]
    if missing and "SRC_ROW" in t:
        try:
            import pyarrow.dataset as ds
            import pyarrow.fs as pafs
            fs, p = (pafs.S3FileSystem(), data.replace("s3://", "")) if data.startswith("s3://") \
                else (pafs.LocalFileSystem(), os.path.abspath(data))
            d = ds.dataset(p, filesystem=fs, format="parquet")
            have = [c for c in missing if c in d.schema.names]
            if have:
                L = d.to_table(columns=have).to_pandas()
                rows = pd.to_numeric(t.SRC_ROW, errors="coerce")
                if "SRC_YEAR" in t:
                    rows = rows.where(pd.to_numeric(t.SRC_YEAR, errors="coerce") == test_year)
                ok = rows.notna() & rows.between(0, len(L) - 1)
                for c in have:
                    t[c] = None
                    t.loc[ok, c] = L[c].values[rows[ok].astype(int).values]
            missing = [c for c in missing if c not in have]
        except Exception as e:  # noqa: BLE001
            print(f"could not read extra columns from data: {e}")
    if missing:
        print(f"not found, left out: {missing}")
    attrs = [c for c in ATTRS if c in t.columns]
    t["CSN"], t["FINAL_CPT"] = key(t.CSN), key(t.FINAL_CPT).str.upper()
    t["prim"] = key(t.FILING_ORDER_C).eq("1") if "FILING_ORDER_C" in t else False
    t["_p"] = pd.to_numeric(t[pc], errors="coerce")
    # primary line first, then highest score
    t = t.sort_values(["CSN", "FINAL_CPT", "prim", "_p"], ascending=[True, True, False, False])
    A = t.drop_duplicates(["CSN", "FINAL_CPT"])[["CSN", "FINAL_CPT"] + attrs].copy()
    if "PAT_AGE" in A:
        age = pd.to_numeric(A.PAT_AGE, errors="coerce")
        A["AGE_BAND"] = pd.cut(age, [-1, 17, 34, 49, 64, 74, 200],
                               labels=["0-17", "18-34", "35-49", "50-64", "65-74", "75+"]).astype(str)
        A = A.drop(columns="PAT_AGE")
    for c in A.columns[2:]:
        A[c] = key(A[c]).replace("", "(blank)")
    return A


def table(S, col, top):
    g = S.groupby(col)
    T = pd.DataFrame({
        "services": g.size(), "PA": g.y.sum(), "flagged": g.flag.sum(),
        "TP": g.apply(lambda d: (d.out == "TP").sum()), "FP": g.apply(lambda d: (d.out == "FP").sum()),
        "FN": g.apply(lambda d: (d.out == "FN").sum()), "review": g.apply(lambda d: d.out.str.startswith("REVIEW").sum()),
    })
    T["PA_rate"] = (T.PA / T.services).round(4)
    T["precision"] = (T.TP / T.flagged.replace(0, np.nan)).round(4)
    T["recall_all"] = (T.TP / T.PA.replace(0, np.nan)).round(4)
    T["share_of_FP"] = (T.FP / max(T.FP.sum(), 1)).round(4)
    T["share_of_FN"] = (T.FN / max(T.FN.sum(), 1)).round(4)
    T["share_of_services"] = (T.services / T.services.sum()).round(4)
    T = T.reset_index()
    return (T.sort_values("FP", ascending=False).head(top), T.sort_values("FN", ascending=False).head(top), T)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="exp_rad_v7_strict_api_s42")
    ap.add_argument("--scores", default="share/frozen_v7_api_service_scores.parquet")
    ap.add_argument("--score-col", default="score_primary")
    ap.add_argument("--eval", default="tune,test", help="sets to analyse: tune,test = May-Jul; test = Jun-Jul")
    ap.add_argument("--flag", type=float, default=85)
    ap.add_argument("--low", type=float, default=97)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--test-year", type=int, default=2026)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--sample", type=int, default=0, help="rows of FP and of FN for SME review (holds CSNs)")
    ap.add_argument("--out", default="fp_fn_may_jul")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lines = []

    def say(x=""):
        print(x)
        lines.append(str(x))

    S = pd.read_parquet(a.scores)
    S["CSN"], S["FINAL_CPT"] = key(S.CSN), key(S.FINAL_CPT).str.upper()
    tune = S[S.set == "tune"]
    tf = cut_at_recall(tune.y, tune[a.score_col], a.flag / 100)
    tl = cut_at_recall(tune.y, tune[a.score_col], a.low / 100)
    S = S[S.set.isin(a.eval.split(","))].copy()
    s, y = S[a.score_col].to_numpy(float), S.y.to_numpy(bool)
    S["flag"] = s >= tf
    S["out"] = np.select([S.flag & y, S.flag & ~y, (s < tl) & y, (s < tl) & ~y, y],
                         ["TP", "FP", "FN", "TN", "REVIEW_PA"], "REVIEW_NOT")
    say(f"window {S.svc_month.min()}..{S.svc_month.max()}  services {len(S):,}  PA {y.sum():,}  "
        f"t_flag {tf:.4f}  t_low {tl:.4f}  ({a.score_col})")
    say(S.out.value_counts().reindex(["TP", "FP", "FN", "TN", "REVIEW_PA", "REVIEW_NOT"], fill_value=0).to_string())

    A = primary_line_attrs(a.run, a.data, a.test_year)
    S = S.merge(A, on=["CSN", "FINAL_CPT"], how="left")
    say(f"attributes matched for {S.iloc[:, -1].notna().mean():.1%} of services")

    # ---- month
    M = S.groupby("svc_month").out.value_counts().unstack(fill_value=0)
    M.to_csv(f"{a.out}/by_month.csv")
    say("\nby month\n" + M.to_string())

    # ---- per attribute
    cols = ["FINAL_CPT"] + [c for c in A.columns[2:]]
    for c in cols:
        fp, fn, full = table(S, c, a.top)
        full.to_csv(f"{a.out}/by_{c}.csv", index=False)
        show = ["services", "PA_rate", "flagged", "FP", "share_of_FP", "precision", "FN", "share_of_FN", "review"]
        say(f"\n== {c}: top {a.top} by FP ==\n" + fp[[c] + show].to_string(index=False))
        say(f"\n== {c}: top {a.top} by FN ==\n" + fn[[c] + show].to_string(index=False))
        top5 = fp.head(5).share_of_FP.sum(), fn.head(5).share_of_FN.sum()
        say(f"top 5 {c} values hold {top5[0]:.1%} of FP and {top5[1]:.1%} of FN")

    # ---- score bins
    fpb = pd.cut(S.loc[S.out == "FP", a.score_col], [tf, 0.95, 0.98, 0.99, 1.0001], right=False).value_counts().sort_index()
    fnb = pd.cut(S.loc[S.out == "FN", a.score_col], [0, 0.02, 0.05, 0.1, 0.2, tl], right=False).value_counts().sort_index()
    B = pd.concat([fpb.rename("FP").reset_index().rename(columns={a.score_col: "score_bin"}).assign(kind="FP"),
                   fnb.rename("FN").reset_index().rename(columns={a.score_col: "score_bin"}).assign(kind="FN")])
    B.to_csv(f"{a.out}/score_bins.csv", index=False)
    say("\nFP by score\n" + fpb.to_string() + "\n\nFN by score\n" + fnb.to_string())

    # ---- payer x CPT pair PA rate (same window, descriptive)
    if "PAYOR_CLEAN" in S:
        P = S.groupby(["PAYOR_CLEAN", "FINAL_CPT"]).y.agg(pair_n="size", pair_rate="mean").reset_index()
        S = S.merge(P, on=["PAYOR_CLEAN", "FINAL_CPT"], how="left")
        S["pair_bin"] = pd.cut(S.pair_rate, [-0.001, 0.05, 0.2, 0.5, 0.8, 1.0],
                               labels=["<=5%", "5-20%", "20-50%", "50-80%", ">80%"])
        R = S.groupby("pair_bin", observed=False).out.value_counts().unstack(fill_value=0)
        R.to_csv(f"{a.out}/pair_rate.csv")
        say("\nby PA rate of the service's payer x CPT pair (same window)\n" + R.to_string())
        small = (S.pair_n < 20)
        say(f"FP on pairs with <20 services: {(small & (S.out == 'FP')).sum():,}; "
            f"FN on pairs with <20 services: {(small & (S.out == 'FN')).sum():,}")

    if a.sample:
        keep = ["CSN", "FINAL_CPT", "svc_month", "out", a.score_col] + [c for c in cols if c != "FINAL_CPT"]
        smp = pd.concat([S[S.out == k].sample(min(a.sample, (S.out == k).sum()), random_state=42) for k in ["FP", "FN"]])
        smp[keep].to_csv(f"{a.out}/sample_fp_fn.csv", index=False)
        say(f"\nreview sample -> {a.out}/sample_fp_fn.csv (holds CSNs: EFS only, claims-data access only)")

    open(f"{a.out}/summary.txt", "w").write("\n".join(lines))
    print(f"\n-> {a.out}/")
    os._exit(0)


if __name__ == "__main__":
    main()


cd ~/user-default-efs/ksidhar/Global_prd_rules
python rad_fp_fn.py --run exp_rad_v7_strict_api_s42 --scores share/frozen_v7_api_service_scores.parquet --top 8 --out fp_fn_may_jul
