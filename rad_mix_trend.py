"""
rad_mix_trend.py - deck numbers for the CPT / payer / plan slides (radiology, label V7 strict). Counts and rates only.

Service = CSN + CPT; PA if any line TRUE, else not PA if any line FALSE, else ambiguous (left out of PA rates).
Payer = PAYOR upper-cased, trailing "AS OF ..." removed (as on the deck). Plan = payer | cleaned PLAN.

For each level (cpt, payer, plan) it writes and prints:
  <level>_top        top --top by services: services, labelled, PA, PA_rate
  <level>_svc_year   services per year for the top --trend-top
  <level>_rate_year  PA rate per year (%) for the same items
  <level>_rate_year_topPA   PA rate per year for the top --trend-top by number of PA services (CT/MRI, not mammograms)

  nohup python -u rad_mix_trend.py --out rad_mix_trend > run_rad_mix_trend.log 2>&1 &
"""
import argparse
import os
import re
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.fs as pafs

V8 = "s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{year}_std.parquet"


def fmap(s, fn):
    codes, uniq = pd.factorize(s.astype(object).fillna(""))
    return pd.Series(pd.Series(uniq, dtype=object).map(fn).values[codes], index=s.index)


def clean(v):
    return re.sub(r"\s+", " ", re.sub(r"\bAS OF\b.*$", "", str(v).upper())).strip()


def lab3(v):
    v = str(v).strip().upper()
    return 2 if v in ("TRUE", "1", "1.0") else 1 if v in ("FALSE", "0", "0.0") else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-path", default=V8)
    ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025, 2026])
    ap.add_argument("--label", default="LABEL_V7_STRICT")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--trend-top", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 45)

    parts = []
    for y in a.years:
        t0 = time.time()
        p = a.base_path.format(year=y)
        fs, pp = (pafs.S3FileSystem(), p.replace("s3://", "")) if p.startswith("s3://") else (pafs.LocalFileSystem(), os.path.abspath(p))
        d = ds.dataset(pp, filesystem=fs, format="parquet")
        cols = [c for c in ["CSN", "FINAL_CPT", "PAYOR", "PLAN", a.label] if c in d.schema.names]
        try:
            x = d.to_table(columns=cols, filter=(ds.field("FINAL_CPT") >= "70010") & (ds.field("FINAL_CPT") <= "79999")).to_pandas()
        except Exception:
            x = d.to_table(columns=cols).to_pandas()
        x["cpt"] = fmap(x.FINAL_CPT, lambda v: str(v).strip().upper().replace(".0", ""))
        n = pd.to_numeric(x.cpt.where(x.cpt.str.fullmatch(r"\d{5}")), errors="coerce")
        x = x[n.between(70010, 79999)].copy()
        x["year"] = y
        x["k_csn"] = fmap(x.CSN, lambda v: re.sub(r"^(\d+)\.0$", r"\1", str(v).strip()))
        x["yl"] = fmap(x[a.label], lab3)
        x["payer"] = fmap(x.PAYOR, clean)
        x["plan"] = x.payer + " | " + fmap(x.PLAN, clean)
        parts.append(x[["k_csn", "cpt", "year", "yl", "payer", "plan"]])
        print(f"[{y}] radiology lines {len(x):,} ({time.time() - t0:.0f}s)")
    X = pd.concat(parts, ignore_index=True)
    S = X.groupby(["k_csn", "cpt"], sort=False).agg(yl=("yl", "max"), year=("year", "first"),
                                                     payer=("payer", "first"), plan=("plan", "first")).reset_index(drop=False)
    S = S.drop(columns="k_csn")                               # no IDs from here on
    S["pa"] = S.yl == 2
    S["lab"] = S.yl > 0
    print(f"services {len(S):,} | labelled {int(S.lab.sum()):,} | PA {int(S.pa.sum()):,}")

    for lvl in ["cpt", "payer", "plan"]:
        g = S.groupby(lvl)
        t = pd.DataFrame({"services": g.size(), "labelled": g.lab.sum(), "PA": g.pa.sum()})
        t["PA_rate"] = (t.PA / t.labelled.replace(0, np.nan)).round(4)
        t["share_of_services"] = (t.services / len(S)).round(4)
        t = t.sort_values("services", ascending=False)
        t.head(50).to_csv(f"{a.out}/{lvl}_top.csv")
        top = t.head(a.trend_top).index
        Z = S[S[lvl].isin(top)]
        sv = Z.pivot_table(index=lvl, columns="year", values="pa", aggfunc="size", fill_value=0).reindex(top)
        gy = Z.groupby([lvl, "year"])
        rt = (gy.pa.sum() / gy.lab.sum().replace(0, np.nan)).unstack().reindex(top)
        sv.to_csv(f"{a.out}/{lvl}_svc_year.csv")
        rt.round(4).to_csv(f"{a.out}/{lvl}_rate_year.csv")
        show = t.head(a.top).copy()
        show.index = [str(i)[:45] for i in show.index]
        print(f"\n== {lvl}: top {a.top} by services\n{show[['services', 'PA', 'PA_rate', 'share_of_services']].to_string()}")
        sv.index = [str(i)[:45] for i in sv.index]
        rt.index = [str(i)[:45] for i in rt.index]
        print(f"\n== {lvl}: services per year (top {a.trend_top})\n{sv.to_string()}")
        print(f"\n== {lvl}: PA rate per year, % (top {a.trend_top})\n{(rt * 100).round(1).to_string()}")
        topa = t.sort_values("PA", ascending=False).head(a.trend_top).index      # items with most PA services
        Z = S[S[lvl].isin(topa)]
        gy = Z.groupby([lvl, "year"])
        rp = (gy.pa.sum() / gy.lab.sum().replace(0, np.nan)).unstack().reindex(topa)
        sp = Z.pivot_table(index=lvl, columns="year", values="pa", aggfunc="size", fill_value=0).reindex(topa)
        rp.round(4).to_csv(f"{a.out}/{lvl}_rate_year_topPA.csv"); sp.to_csv(f"{a.out}/{lvl}_svc_year_topPA.csv")
        rp.index = [str(i)[:45] for i in rp.index]
        print(f"\n== {lvl}: PA rate per year, % (top {a.trend_top} by number of PA services)\n{(rp * 100).round(1).to_string()}")
    print(f"\noutputs -> {a.out}/ (counts and rates only)")
    os._exit(0)


if __name__ == "__main__":
    main()
