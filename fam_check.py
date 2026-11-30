"""
fam_check.py - where do a model's false alarms sit, family by family?  (generalised em_check, counts only)

Services = CSN + CPT. Score = primary-line scoring by default (highest score among the service's filing-order-1 lines;
highest of any line when it has none) - the rule adopted in the secondary-claim analysis. --scoring max = old rule.
Cut-off = --recall on ALL test services.

PART A (always) - every CPT family:
  A1_family          TP / FP / FN / precision / FP share per family
  A2_train_rate_FP   FP per family x training PA rate of the same plan + CPT (primary lines, dos < --train-end)
  A3_train_rate_TP   same for TP
    -> FP on combinations that were rarely PA in training = the model over-rides plan history (fixable with
       plan x CPT rates); FP on combinations that usually WERE PA = labels / policy, not fixable by the model.

PART B (with --family X [Y ...] or --cpts c1 c2 ...) - detail for that group:
  B1_by_cpt, B2_by_plan, B3_by_specialty, B4_by_pos   TP / FP / FN / precision
  B5_visit_context   relabelled passenger (orig LABEL_V6 TRUE, now not PA) / other PA service on the visit / alone
  B6_train_rate      the A2 bins for this group only, TP and FP side by side
  B7_monthly         PA rate per month of the group, top-5 FP plans (train + test months, primary lines)

  nohup python -u fam_check.py --run exp_feat_core_s42 --out fam_core --family CARDIO > run_fam_core.log 2>&1 &
  nohup python -u fam_check.py --run exp_feat_core_s42 --out fam_core_imag --family IMAG --recall-within > run_fam_imag.log 2>&1 &
    (--recall-within: cut-off chosen on the selected family's own services, e.g. 85% of radiology PA)
  families: EM IMAG SURG THERAPY INFUSION CARDIO MED LAB ANES HCPCS_J HCPCS_A HCPCS_Q ... (build_pa_history.family)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.fs as pafs

from build_pa_history import family

V8 = "s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{year}_std.parquet"
TRUE_SET = {"TRUE", "1", "1.0"}
BINS, LABELS = [-0.01, 0.05, 0.2, 0.5, 0.8, 1.0], ["<5%", "5-20%", "20-50%", "50-80%", ">80%"]


def key(s):
    return s.astype(object).where(s.notna(), None).map(lambda v: "" if v is None else str(v)) \
        .str.strip().str.replace(r"^(\d+)\.0$", r"\1", regex=True)


def clean_uniques(s):
    """clean payor / plan names once per distinct value (millions of rows, few thousand names)"""
    codes, uniq = pd.factorize(s.astype(object).fillna(""))
    u = pd.Series(uniq, dtype=object).astype(str).str.upper().str.replace(r"\bAS OF\b.*$", "", regex=True) \
        .str.replace(r"\s+", " ", regex=True).str.strip()
    return pd.Series(u.values[codes], index=s.index)


def dataset(path):
    fs, p = (pafs.S3FileSystem(), path.replace("s3://", "")) if path.startswith("s3://") else (pafs.LocalFileSystem(), os.path.abspath(path))
    return ds.dataset(p, filesystem=fs, format="parquet")


def cm_table(x, by, top=None):
    c = x.groupby(by, observed=True).cm.value_counts().unstack(fill_value=0).reindex(columns=["TP", "FP", "FN", "TN"], fill_value=0)
    c["precision"] = (c.TP / (c.TP + c.FP).replace(0, np.nan)).round(3)
    c["recall"] = (c.TP / (c.TP + c.FN).replace(0, np.nan)).round(3)
    c["FP_share"] = (c.FP / max(int(c.FP.sum()), 1)).round(3)
    c = c.sort_values("FP", ascending=False)
    return c.head(top) if top else c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--family", nargs="*", default=[])
    ap.add_argument("--cpts", nargs="*", default=[])
    ap.add_argument("--scoring", choices=["primary", "max"], default="primary")
    ap.add_argument("--base-path", default=V8)
    ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025, 2026])
    ap.add_argument("--test-year", type=int, default=2026)
    ap.add_argument("--train-end", default="2026-05-01", help="the core 'full' model trained on everything before May 2026")
    ap.add_argument("--recall", type=float, default=0.85)
    ap.add_argument("--recall-within", action="store_true",
                    help="choose the cut-off on the selected family only (as rad_score.py does), not on all services")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_colwidth", 60)

    # ---- test services, scored by the chosen rule
    t = pd.read_parquet(f"{a.run}/test_preds.parquet")
    t = t.loc[:, ~t.columns.duplicated()]
    p = [c for c in t.columns if c.startswith("p_")][0]
    t["k_csn"], t["k_cpt"] = key(t.CSN), key(t.FINAL_CPT).str.upper()
    t["prim"] = key(t.FILING_ORDER_C).eq("1") if "FILING_ORDER_C" in t else True
    t["has_prim"] = t.groupby(["k_csn", "k_cpt"]).prim.transform("max")
    el = t if a.scoring == "max" else t[t.prim | ~t.has_prim]
    top = el.sort_values(p, ascending=False).drop_duplicates(["k_csn", "k_cpt"])     # the line that sets the score
    S = t.groupby(["k_csn", "k_cpt"]).y.max().astype(bool).rename("y").reset_index() \
        .merge(top[["k_csn", "k_cpt", p, "SRC_ROW"] + (["SRC_YEAR"] if "SRC_YEAR" in top else [])].rename(columns={p: "s"}),
               on=["k_csn", "k_cpt"])
    cut = float(np.quantile(S.s[S.y], 1 - a.recall))
    S["cm"] = np.select([S.y & (S.s >= cut), ~S.y & (S.s >= cut), S.y], ["TP", "FP", "FN"], "TN")
    S["fam"] = S.k_cpt.map(family)
    print(f"{a.run} | scoring {a.scoring} | cut {cut:.4f} | TP {(S.cm == 'TP').sum():,} | FP {(S.cm == 'FP').sum():,} | services {len(S):,}")

    # ---- columns of the scoring line, from the test-year file by SRC_ROW
    dt = dataset(a.base_path.format(year=a.test_year))
    want = [c for c in ["CSN", "PAYOR", "PLAN", "SPECIALTY", "PLACE_OF_SERVICE_CODE", "LABEL_V6"] if c in dt.schema.names]
    rows = pd.to_numeric(S.SRC_ROW, errors="coerce")
    if "SRC_YEAR" in S:
        rows = rows.where(pd.to_numeric(S.SRC_YEAR, errors="coerce") == a.test_year)
    ok = rows.notna()
    tab = dt.to_table(columns=want).take(rows[ok].astype(int).values).to_pandas()
    tab.index = S.index[ok]
    match = (key(tab.CSN).values == S.k_csn[ok].values).mean()
    print(f"scoring line fetched by SRC_ROW for {ok.mean():.1%} of services; CSN matches {match:.1%}")
    if match < 0.99:
        raise SystemExit("SRC_ROW does not line up with the test-year file - is --base-path the file the run used?")
    S["plan"] = (clean_uniques(tab.PAYOR) + " | " + clean_uniques(tab.PLAN)).reindex(S.index)
    S["spec"] = key(tab.SPECIALTY).reindex(S.index) if "SPECIALTY" in tab else "?"
    S["pos"] = key(tab.PLACE_OF_SERVICE_CODE).reindex(S.index) if "PLACE_OF_SERVICE_CODE" in tab else "?"
    S["orig"] = key(tab.LABEL_V6).str.upper().isin(TRUE_SET).reindex(S.index).fillna(False) if "LABEL_V6" in tab else False
    del tab

    sel = S.fam.isin(a.family) | S.k_cpt.isin([c.upper() for c in a.cpts])
    sel_cpts = set(S.k_cpt[sel])
    if a.recall_within and sel.any():                   # cut-off from the selected group's own PA services
        cut = float(np.quantile(S.s[sel & S.y], 1 - a.recall))
        S["cm"] = np.select([S.y & (S.s >= cut), ~S.y & (S.s >= cut), S.y], ["TP", "FP", "FN"], "TN")
        print(f"cut-off re-chosen within the selected group: {cut:.4f} | group TP {((S.cm == 'TP') & sel).sum():,} | "
              f"group FP {((S.cm == 'FP') & sel).sum():,}  (part A below uses this cut-off too)")

    # ---- training PA rate per plan + CPT (primary lines, service level), and monthly rates for the selected group
    agg, mon = [], []
    for y in a.years:
        t0 = time.time()
        d = dataset(a.base_path.format(year=y))
        cols = [c for c in ["CSN", "FINAL_CPT", "SERVICEDATE", "PAYOR", "PLAN", "LABEL_V6_PAX", "FILING_ORDER_C"] if c in d.schema.names]
        x = d.to_table(columns=cols).to_pandas()
        if "FILING_ORDER_C" in x:
            x = x[key(x.FILING_ORDER_C).eq("1")]
        x["dos"] = pd.to_datetime(x.SERVICEDATE, errors="coerce")
        x["k_csn"], x["k_cpt"] = key(x.CSN), key(x.FINAL_CPT).str.upper()
        x["plan"] = clean_uniques(x.PAYOR) + " | " + clean_uniques(x.PLAN)
        x["yl"] = key(x.LABEL_V6_PAX).str.upper().isin(TRUE_SET)
        sv = x.groupby(["k_csn", "k_cpt", "plan"], sort=False).agg(y=("yl", "max"), dos=("dos", "min")).reset_index()
        tr = sv[sv.dos < a.train_end]
        agg.append(tr.groupby(["plan", "k_cpt"]).y.agg(["sum", "count"]))
        if sel_cpts:
            m = sv[sv.k_cpt.isin(sel_cpts)].assign(month=lambda z: z.dos.dt.to_period("M").astype(str))
            mon.append(m.groupby(["plan", "month"]).y.agg(["sum", "count"]))
        print(f"[{y}] primary lines {len(x):,} | services {len(sv):,} (before train end {len(tr):,}) | {time.time() - t0:.0f}s")
        del d, x, sv, tr
    R = pd.concat(agg).groupby(level=[0, 1]).sum()
    R = R.assign(rate_train=R["sum"] / R["count"], n_train=R["count"])[["rate_train", "n_train"]].reset_index()
    S = S.merge(R, on=["plan", "k_cpt"], how="left")
    S["train_rate"] = pd.cut(S.rate_train, BINS, labels=LABELS).astype(object).where(S.n_train >= 20, "unseen/<20")

    out = {}
    out["A1_family"] = cm_table(S, "fam")
    order = LABELS + ["unseen/<20"]
    for cmv, name in (("FP", "A2_train_rate_FP"), ("TP", "A3_train_rate_TP")):
        z = pd.crosstab(S.fam[S.cm == cmv], S.train_rate[S.cm == cmv]).reindex(columns=order, fill_value=0)
        z["total"] = z.sum(axis=1)
        z = z.sort_values("total", ascending=False)
        z.loc["ALL"] = z.sum()
        z["share_<20%"] = ((z["<5%"] + z["5-20%"]) / z.total.replace(0, np.nan)).round(3)
        out[name] = z

    if sel.any():
        G = S[sel].copy()
        visit_pa = (S.y & ~sel).groupby(S.k_csn).any()
        G["context"] = np.select([G.orig & ~G.y, G.k_csn.map(visit_pa).fillna(False).astype(bool)],
                                 ["relabelled passenger (orig TRUE)", "other PA service on visit"], "alone or with non-PA services")
        out["B1_by_cpt"] = cm_table(G, "k_cpt", 25)
        out["B2_by_plan"] = cm_table(G, "plan", 20)
        out["B3_by_specialty"] = cm_table(G, "spec", 20)
        out["B4_by_pos"] = cm_table(G, "pos", 10)
        out["B5_visit_context"] = cm_table(G, "context")
        b6 = pd.crosstab(G.train_rate, G.cm).reindex(index=order, columns=["TP", "FP", "FN", "TN"], fill_value=0)
        b6["precision"] = (b6.TP / (b6.TP + b6.FP).replace(0, np.nan)).round(3)
        out["B6_train_rate"] = b6
        if mon:
            M = pd.concat(mon).groupby(level=[0, 1]).sum().reset_index()
            top5 = out["B2_by_plan"].index[:5]
            M = M[M.plan.isin(top5)]
            out["B7_monthly"] = (M.assign(r=M["sum"] / M["count"]).pivot(index="month", columns="plan", values="r").round(4))
        print(f"\nselected group: {len(G):,} services | TP {(G.cm == 'TP').sum():,} | FP {(G.cm == 'FP').sum():,}")

    for k, v in out.items():
        v.to_csv(f"{a.out}/{k}.csv")
        print(f"\n== {k}\n{v.to_string()}")
    print(f"\noutputs -> {a.out}/ (counts and rates only)")
    os._exit(0)


if __name__ == "__main__":
    main()
