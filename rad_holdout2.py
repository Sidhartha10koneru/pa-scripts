"""
rad_holdout.py - how good is the model without choosing the cut-off on the data we report on?

rad_score.py picks the cut-off ON the test services (the score that catches exactly 85% of PA), then reports
precision there. That shows what is possible, but the cut-off has seen the answers. This script adds two
honest views for one run, radiology services, one answer key, both scoring rules (max / primary):

  A. capability, no cut-off at all: AUC-PR (average precision) and ROC AUC on all test services.
     AUC-PR summarises precision over every recall level; random = the PA rate.
  B. cut-off fixed in advance: choose the cut-off on the first --tune-months of the test window
     (e.g. May 2026) at each --recall target, freeze it, apply it to the later months (Jun-Jul 2026)
     and report the recall and precision actually achieved there. Shown next to the "oracle" result
     (cut-off chosen on Jun-Jul itself) so the cost of fixing the cut-off is visible.
     Also applies any --fixed-cut values (e.g. the frozen 0.9104) to all test services.
  D. with --tune-file <run>/val_preds.parquet (time-based validation saved by pa_exp_rad_val.py): cut-off chosen
     on the validation services (e.g. Feb-Apr 2026, never trained on) and applied to ALL test months.
     This is the textbook set-up: train -> validation picks the cut-off -> test is only scored.

  E. with --low-recall (e.g. 0.97): three-way decision as in the teammate's set-up. Two cut-offs chosen on the
     tuning data: t_flag = cut-off for the --recall target, t_low = cut-off for --low-recall.
     score >= t_flag -> REQUIRED; score < t_low -> NOT REQUIRED; in between -> ABSTAIN (send to review).
     Reported with the same names as his JSON (precision_required, recall_required, miss_rate_not_required ...).
     Tuning = first --tune-months (frozen model) and, with --tune-file, the time-based validation.

Same service rules as rad_score.py: service = CSN + CPT; PA if any line TRUE, not PA if no TRUE and any FALSE,
otherwise left out; service date = earliest line date. Counts only, no IDs printed.

  python rad_holdout.py exp_rad_v7_strict_api_s42 --label LABEL_V7_STRICT --out holdout_v7_api.csv \
      --fixed-cut 0.9104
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


def avg_precision(y, s):
    """average precision (area under the precision-recall curve), ties handled like sklearn"""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    last = np.r_[np.diff(s) != 0, True]            # last index of each tied score
    tp = np.cumsum(y)[last]
    fp = np.cumsum(~y)[last]
    prec, rec = tp / (tp + fp), tp / max(y.sum(), 1)
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def roc_auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    r = pd.Series(s).rank().values
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def conf(y, s, cut):
    f = s >= cut
    tp, fp = int((f & y).sum()), int((f & ~y).sum())
    fn, tn = int((~f & y).sum()), int((~f & ~y).sum())
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "recall": round(tp / max(tp + fn, 1), 4), "precision": round(tp / max(tp + fp, 1), 4)}


def three_way(y, s, t_flag, t_low):
    req, low = s >= t_flag, s < t_low
    ab = ~req & ~low
    P = max(int(y.sum()), 1)
    tp, miss, pab = int((req & y).sum()), int((low & y).sum()), int((ab & y).sum())
    return {"t_flag": round(t_flag, 4), "t_low": round(t_low, 4), "n_rows": len(y), "n_required": int(req.sum()),
            "n_abstain": int(ab.sum()), "n_not_required": int(low.sum()), "abstain_rate": round(ab.mean(), 4),
            "coverage": round(1 - ab.mean(), 4), "precision_required": round(tp / max(req.sum(), 1), 4),
            "recall_required": round(tp / P, 4), "miss_rate_not_required": round(miss / max(low.sum(), 1), 5),
            "missed_positives": miss, "share_positives_cleared": round(miss / P, 4),
            "positive_rate_abstained": round(pab / max(ab.sum(), 1), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run folder with test_preds.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--test-year", type=int, default=2026)
    ap.add_argument("--label", default="LABEL_V7_STRICT")
    ap.add_argument("--recall", nargs="+", type=float, default=[0.85, 0.8948])
    ap.add_argument("--tune-months", type=int, default=1, help="first N months of the test window choose the cut-off")
    ap.add_argument("--fixed-cut", nargs="*", type=float, default=[], help="cut-offs to apply to all test services")
    ap.add_argument("--low-recall", type=float, default=None, help="e.g. 0.97: add the three-way view (t_flag / t_low)")
    ap.add_argument("--tune-file", default=None, help="val_preds.parquet from pa_exp_rad_val.py (time-based validation)")
    ap.add_argument("--cpt-from", type=int, default=70010)
    ap.add_argument("--cpt-to", type=int, default=79999)
    a = ap.parse_args()
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)

    fs, p = (pafs.S3FileSystem(), a.data.replace("s3://", "")) if a.data.startswith("s3://") else (pafs.LocalFileSystem(), os.path.abspath(a.data))
    lab_tab = ds.dataset(p, filesystem=fs, format="parquet").to_table(columns=["CSN", a.label]).to_pandas()
    lab_tab["k_csn"] = key(lab_tab.CSN)
    v = key(lab_tab[a.label]).str.upper()
    lab_tab["lab"] = np.where(v.isin(TRUE_V), 2, np.where(v.isin(FALSE_V), 1, 0))

    t = pd.read_parquet(f"{a.run}/test_preds.parquet")
    t = t.loc[:, ~t.columns.duplicated()]
    pc = [c for c in t.columns if c.startswith("p_")][0]
    t["k_csn"], t["k_cpt"] = key(t.CSN), key(t.FINAL_CPT).str.upper()
    n = pd.to_numeric(t.k_cpt.where(t.k_cpt.str.fullmatch(r"\d{5}")), errors="coerce")
    t = t[n.between(a.cpt_from, a.cpt_to)].copy()
    rows = pd.to_numeric(t.SRC_ROW, errors="coerce")
    if "SRC_YEAR" in t:
        rows = rows.where(pd.to_numeric(t.SRC_YEAR, errors="coerce") == a.test_year)
    ok = rows.notna() & rows.between(0, len(lab_tab) - 1)
    r = rows[ok].astype(int).values
    match = (lab_tab.k_csn.values[r] == t.k_csn[ok].values).mean()
    print(f"{a.run}: radiology test lines {len(t):,} | labels found by SRC_ROW {ok.mean():.1%} | CSN match {match:.1%}")
    if match < 0.99:
        raise SystemExit("SRC_ROW does not line up with --data")
    t["lab"] = 0
    t.loc[ok, "lab"] = lab_tab.lab.values[r]
    t["date"] = pd.to_datetime(t.SVC_DATE, errors="coerce")
    t["prim"] = key(t.FILING_ORDER_C).eq("1") if "FILING_ORDER_C" in t else True

    g = t.groupby(["k_csn", "k_cpt"])
    S = g.agg(s_max=(pc, "max"), has_prim=("prim", "max"), lab=("lab", "max"), date=("date", "min"))
    S["s_primary"] = t[t.prim].groupby(["k_csn", "k_cpt"])[pc].max().reindex(S.index)
    S["s_primary"] = S.s_primary.where(S.has_prim, S.s_max)
    S = S[S.lab > 0].reset_index(drop=True)                 # labelled services only; IDs dropped
    S["y"] = S.lab == 2
    start = S.date.min().to_period("M").to_timestamp()
    split = start + pd.DateOffset(months=a.tune_months)
    tune, hold = S[S.date < split], S[S.date >= split]
    print(f"services {len(S):,} (PA {int(S.y.sum()):,}) | tune {start:%Y-%m-%d}..{split - pd.Timedelta(days=1):%Y-%m-%d}: "
          f"{len(tune):,} (PA {int(tune.y.sum()):,}) | held out from {split:%Y-%m-%d}: {len(hold):,} (PA {int(hold.y.sum()):,})")

    out = []
    for rule in ["max", "primary"]:
        s, y = S[f"s_{rule}"].values, S.y.values
        out.append({"view": "A. capability (all test services)", "scoring": rule, "services": len(S), "PA": int(y.sum()),
                    "AUC_PR": round(avg_precision(y, s), 4), "ROC_AUC": round(roc_auc(y, s), 4), "PA_rate": round(y.mean(), 4)})
        for c in a.fixed_cut:
            out.append({"view": "C. fixed cut-off (all test services)", "scoring": rule, "cut": c, "services": len(S),
                        "PA": int(y.sum()), **conf(y, s, c)})
        ts, ty = tune[f"s_{rule}"].values, tune.y.values
        hs, hy = hold[f"s_{rule}"].values, hold.y.values
        for rc in a.recall:
            cut = float(np.quantile(ts[ty], 1 - rc))           # chosen on the tune month(s) only
            oracle = float(np.quantile(hs[hy], 1 - rc))        # chosen on the held-out months (what rad_score does)
            out.append({"view": "B. cut-off from tune month(s), applied to later months", "scoring": rule,
                        "target_recall": rc, "cut": round(cut, 4), "services": len(hold), "PA": int(hy.sum()), **conf(hy, hs, cut)})
            out.append({"view": "B'. oracle: cut-off chosen on the later months themselves", "scoring": rule,
                        "target_recall": rc, "cut": round(oracle, 4), "services": len(hold), "PA": int(hy.sum()), **conf(hy, hs, oracle)})
        if a.low_recall:
            rc = a.recall[0]
            tf, tl = float(np.quantile(ts[ty], 1 - rc)), float(np.quantile(ts[ty], 1 - a.low_recall))
            out.append({"view": f"E. three-way, cut-offs from tune month(s) ({rc:.0%} / {a.low_recall:.0%}), applied to later months",
                        "scoring": rule, **three_way(hy, hs, tf, tl)})
    if a.tune_file:
        v = pd.read_parquet(a.tune_file)
        v["k_csn"], v["k_cpt"] = key(v.CSN), key(v.FINAL_CPT).str.upper()
        nn = pd.to_numeric(v.k_cpt.where(v.k_cpt.str.fullmatch(r"\d{5}")), errors="coerce")
        v = v[nn.between(a.cpt_from, a.cpt_to)].copy()
        v["prim"] = key(v.FILING_ORDER_C).eq("1") if "FILING_ORDER_C" in v else True
        gv = v.groupby(["k_csn", "k_cpt"])
        V = gv.agg(s_max=("p", "max"), has_prim=("prim", "max"), y=("y", "max"))
        V["s_primary"] = v[v.prim].groupby(["k_csn", "k_cpt"])["p"].max().reindex(V.index)
        V["s_primary"] = V.s_primary.where(V.has_prim, V.s_max)
        V = V.reset_index(drop=True)
        V["y"] = V.y.astype(float) > 0.5
        dt = pd.to_datetime(v.SVC_DATE, errors="coerce")
        print(f"validation file: {len(v):,} radiology lines ({dt.min():%Y-%m-%d}..{dt.max():%Y-%m-%d}), "
              f"{len(V):,} services (PA {int(V.y.sum()):,})")
        for rule in ["max", "primary"]:
            vs, vy = V[f"s_{rule}"].values, V.y.values
            s, y = S[f"s_{rule}"].values, S.y.values
            out.append({"view": "D0. validation (time-based) capability", "scoring": rule, "services": len(V), "PA": int(vy.sum()),
                        "AUC_PR": round(avg_precision(vy, vs), 4), "ROC_AUC": round(roc_auc(vy, vs), 4), "PA_rate": round(vy.mean(), 4)})
            for rc in a.recall:
                cut = float(np.quantile(vs[vy], 1 - rc))
                out.append({"view": "D. cut-off from time-based validation, applied to all test months", "scoring": rule,
                            "target_recall": rc, "cut": round(cut, 4), "services": len(S), "PA": int(y.sum()), **conf(y, s, cut)})
                out.append({"view": "D'. oracle: cut-off chosen on all test months", "scoring": rule, "target_recall": rc,
                            "cut": round(float(np.quantile(s[y], 1 - rc)), 4), "services": len(S), "PA": int(y.sum()),
                            **conf(y, s, float(np.quantile(s[y], 1 - rc)))})
            if a.low_recall:
                rc = a.recall[0]
                tf, tl = float(np.quantile(vs[vy], 1 - rc)), float(np.quantile(vs[vy], 1 - a.low_recall))
                out.append({"view": f"E-val. three-way, cut-offs from time-based validation ({rc:.0%} / {a.low_recall:.0%}), applied to all test months",
                            "scoring": rule, **three_way(y, s, tf, tl)})
    R = pd.DataFrame(out)
    for c in ["TP", "FP", "FN", "TN", "n_rows", "n_required", "n_abstain", "n_not_required", "missed_positives"]:
        if c in R:
            R[c] = R[c].astype("Int64")
    R.to_csv(a.out, index=False)
    for v_, grp in R.groupby("view", sort=False):
        print(f"\n== {v_}\n{grp.dropna(axis=1, how='all').drop(columns='view').to_string(index=False)}")
    print(f"\n-> {a.out}")
    os._exit(0)


if __name__ == "__main__":
    main()
