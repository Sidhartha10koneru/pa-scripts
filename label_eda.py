"""
label_eda.py - numbers for the leadership deck: how the labels were built, and radiology EDA on LABEL_V7_STRICT.
Counts and rates only (no IDs, no auth values).

  L1_label_steps        value counts of each labelling column on radiology lines (LEVEL1_RAW_LABEL, LEVEL1_LABEL,
                        LEVEL2_LABEL, GROUP_LABEL, LABEL_V6, LABEL_V7, LABEL_V7_STRICT ...) - shows the stages
  L2_step_to_final      crosstab of each stage against LABEL_V7_STRICT (what each stage becomes in the final label)
  L3_evidence           per final label: share of lines with an auth number, with an Acuity/denial code, both, neither
  L4_reasons            RELABEL_REASON_V7 (and RELABEL_REASON) counts per final label (top 15)
  L5_group_vote         groups (GROUP_GUID): unanimous vs mixed TRUE/FALSE/AMBIGUOUS lines, and the final label
  L6_v7_vs_v6           LABEL_V6 x LABEL_V7_STRICT (what "strict" changed)
  E1_by_year            radiology lines and services per year; service label mix and PA rate (V7 strict)
  E2_top_cpts           top 15 CPTs by services, PA rate (V7 strict, labelled services)
  E3_top_payers         top 15 payers (cleaned PAYOR) by services, PA rate
  E4_top_plans          top 15 payer | plan by services, PA rate
  Q1_quality_codes      all procedures: lines with a quality code (CPT ending in F / IS_QUALITY_CODE), share, label mix

  nohup python -u label_eda.py --out label_eda > run_label_eda.log 2>&1 &
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.fs as pafs

V8 = "s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{year}_std.parquet"
STAGES = ["LEVEL1_RAW_LABEL", "LEVEL1_LABEL", "LEVEL2_LABEL", "GROUP_LABEL", "LABEL_V6", "LABEL_V7", "LABEL_V7_STRICT"]
NO_AUTH = r"^(|NONE|NA|N/A|NAR|NULL|NAN|0+|NO AUTH.*|NOT REQ.*|N\.?A\.?|AUTH NOT REQ.*|NO PA.*|RFRL REQD)$"


def key(s):
    return s.astype(object).where(s.notna(), None).map(lambda v: "" if v is None else str(v)) \
        .str.strip().str.replace(r"^(\d+)\.0$", r"\1", regex=True)


def fmap(s, fn):
    codes, uniq = pd.factorize(s.astype(object).fillna(""))
    return pd.Series(pd.Series(uniq, dtype=object).map(fn).values[codes], index=s.index)


def clean(v):
    import re
    return re.sub(r"\s+", " ", re.sub(r"\bAS OF\b.*$", "", str(v).upper())).strip()


def lab3(v):
    v = str(v).strip().upper()
    return "TRUE" if v in ("TRUE", "1", "1.0") else "FALSE" if v in ("FALSE", "0", "0.0") else "AMBIGUOUS"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-path", default=V8)
    ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025, 2026])
    ap.add_argument("--label", default="LABEL_V7_STRICT")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 50)

    parts, qual = [], []
    for y in a.years:
        t0 = time.time()
        p = a.base_path.format(year=y)
        fs, pp = (pafs.S3FileSystem(), p.replace("s3://", "")) if p.startswith("s3://") else (pafs.LocalFileSystem(), os.path.abspath(p))
        d = ds.dataset(pp, filesystem=fs, format="parquet")
        names = d.schema.names
        # quality codes, all procedures
        qc = [c for c in ["FINAL_CPT", "IS_QUALITY_CODE", a.label] if c in names]
        q = d.to_table(columns=qc).to_pandas()
        cpt = fmap(q.FINAL_CPT, lambda v: str(v).strip().upper())
        isq = cpt.str.fullmatch(r"\d{4}F")
        if "IS_QUALITY_CODE" in q:
            isq = isq | pd.to_numeric(q.IS_QUALITY_CODE, errors="coerce").fillna(0).eq(1)
        lab = fmap(q[a.label], lab3) if a.label in q else pd.Series("?", index=q.index)
        qual.append(pd.crosstab(isq.rename("quality_code"), lab).assign(year=y))
        del q, cpt, lab
        # radiology lines
        cols = [c for c in ["CSN", "FINAL_CPT", "SERVICEDATE", "PAYOR", "PLAN", "GROUP_GUID", "GROUP_SIZE", "N_TRUE", "N_FALSE", "N_AMBIGUOUS",
                            "LINE_AUTHORIZATION_NUMBER", "ACUITY_AUTH_CODES", "CARC", "RELABEL_REASON", "RELABEL_REASON_V7"] + STAGES
                if c in names]
        try:
            x = d.to_table(columns=cols, filter=(ds.field("FINAL_CPT") >= "70010") & (ds.field("FINAL_CPT") <= "79999")).to_pandas()
        except Exception:
            x = d.to_table(columns=cols).to_pandas()
        x["cpt"] = fmap(x.FINAL_CPT, lambda v: str(v).strip().upper().replace(".0", ""))
        n = pd.to_numeric(x.cpt.where(x.cpt.str.fullmatch(r"\d{5}")), errors="coerce")
        x = x[n.between(70010, 79999)].copy()
        x["year"] = y
        parts.append(x)
        print(f"[{y}] all lines {int(qual[-1].drop(columns='year').values.sum()):,} | radiology lines {len(x):,} | {time.time() - t0:.0f}s")
    X = pd.concat(parts, ignore_index=True)
    del parts
    X["final"] = fmap(X[a.label], lab3)
    out = {}

    st = [c for c in STAGES if c in X]
    out["L1_label_steps"] = pd.concat({c: fmap(X[c], lambda v: str(v).strip().upper() or "(blank)").value_counts() for c in st}, axis=1).fillna(0).astype(int)
    rows = []
    for c in st:
        if c == a.label:
            continue
        t = pd.crosstab(fmap(X[c], lambda v: str(v).strip().upper() or "(blank)"), X.final)
        t.index = [f"{c} = {i}" for i in t.index]
        rows.append(t)
    if rows:
        out["L2_step_to_final"] = pd.concat(rows).fillna(0).astype(int)

    au = fmap(X.LINE_AUTHORIZATION_NUMBER, lambda v: str(v).strip().upper().rstrip(",. ")) if "LINE_AUTHORIZATION_NUMBER" in X else pd.Series("", index=X.index)
    has_auth = ~au.str.fullmatch(NO_AUTH) & au.str.contains(r"\d")
    code = fmap(X.ACUITY_AUTH_CODES, lambda v: str(v).strip(" ,;")) if "ACUITY_AUTH_CODES" in X else pd.Series("", index=X.index)
    has_code = code.str.contains(r"\d")
    ev = np.select([has_auth & has_code, has_auth, has_code], ["auth number + denial code", "auth number only", "denial code only"], "neither")
    t = pd.crosstab(pd.Series(ev, index=X.index, name="evidence"), X.final)
    out["L3_evidence"] = t.join((t / t.sum()).round(3), rsuffix="_share")

    for c in ["RELABEL_REASON_V7", "RELABEL_REASON"]:
        if c in X:
            r = pd.crosstab(fmap(X[c], lambda v: str(v).strip() or "(blank)"), X.final)
            out[f"L4_reasons_{c}"] = r.loc[r.sum(axis=1).sort_values(ascending=False).index].head(15)

    if {"GROUP_GUID", "N_TRUE", "N_FALSE", "N_AMBIGUOUS"} <= set(X.columns):
        g = X.drop_duplicates("GROUP_GUID")
        nt, nf, na = (pd.to_numeric(g[c], errors="coerce").fillna(0) for c in ["N_TRUE", "N_FALSE", "N_AMBIGUOUS"])
        kind = np.select([(nt > 0) & (nf == 0) & (na == 0), (nf > 0) & (nt == 0) & (na == 0), (na > 0) & (nt == 0) & (nf == 0)],
                         ["all lines TRUE", "all lines FALSE", "all lines AMBIGUOUS"], "mixed")
        out["L5_group_vote"] = pd.crosstab(pd.Series(kind, index=g.index, name="group lines"), g.final, margins=True)

    if "LABEL_V6" in X:
        out["L6_v7_vs_v6"] = pd.crosstab(fmap(X.LABEL_V6, lab3).rename("LABEL_V6"), X.final.rename(a.label), margins=True)

    # service level EDA
    X["k_csn"] = key(X.CSN)
    X["yl"] = X.final.map({"TRUE": 2, "FALSE": 1, "AMBIGUOUS": 0})
    X["payer"] = fmap(X.PAYOR, clean)
    X["plan"] = X.payer + " | " + fmap(X.PLAN, clean)
    S = X.groupby(["k_csn", "cpt"]).agg(yl=("yl", "max"), year=("year", "first"), payer=("payer", "first"), plan=("plan", "first")).reset_index()
    S["lab"] = S.yl.map({2: "TRUE", 1: "FALSE", 0: "AMBIGUOUS"})

    def rate_tab(by, top=None):
        t = pd.crosstab(S[by], S.lab).reindex(columns=["TRUE", "FALSE", "AMBIGUOUS"], fill_value=0)
        t["services"] = t.sum(axis=1)
        t["PA_rate"] = (t.TRUE / (t.TRUE + t.FALSE).replace(0, np.nan)).round(4)
        t["ambiguous_share"] = (t.AMBIGUOUS / t.services).round(3)
        t = t.sort_values("services", ascending=False)
        return t.head(top) if top else t

    e1 = rate_tab("year").sort_index()
    e1.insert(0, "lines", X.groupby("year").size())
    out["E1_by_year"] = e1
    out["E2_top_cpts"] = rate_tab("cpt", 15)
    out["E3_top_payers"] = rate_tab("payer", 15)
    out["E4_top_plans"] = rate_tab("plan", 15)

    Q = pd.concat(qual).groupby("quality_code").sum(numeric_only=True).drop(columns="year", errors="ignore")
    Q["lines"] = Q.sum(axis=1)
    Q["share_of_lines"] = (Q.lines / Q.lines.sum()).round(4)
    out["Q1_quality_codes"] = Q

    for k, v in out.items():
        v.to_csv(f"{a.out}/{k}.csv")
        print(f"\n== {k}\n{v.to_string()}")
    print(f"\noutputs -> {a.out}/ (counts and rates only)")
    os._exit(0)


if __name__ == "__main__":
    main()
