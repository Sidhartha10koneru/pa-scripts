"""
rad_edges.py - look at the "edge" errors of a radiology model: are they model errors or label problems?  Counts + a
small sample per group (CSN on screen, no patient fields; raw auth numbers never printed - only present / shape).

Services = CSN + CPT; score = primary-line rule (default) or --scoring max; cut-off for --recall within the run.
Training PA rate of the same plan + CPT = primary radiology lines before --train-end (as fam_check.py).

Groups
  G1  FN on plan + CPT that was > 80% PA in training     (history says PA, model scored low)
  G2  FP on plan + CPT that was > 80% PA in training     (history says PA, label says no)
  G3  FN on plan + CPT that was <  5% PA in training     (history says no, label says PA)
  G4  screening codes 75571 / 71271 (FP vs TP)

Per group (vs a reference group: TP in the same bin for G1/G2, all PA for G3, TP for G4):
  <g>_evidence    label evidence over ALL lines of the service, AMBIGUOUS lines included:
                  auth number on any line, any AMBIGUOUS line, original LABEL_V6 TRUE (relabelled by passenger rule),
                  passenger / visit-level-auth flags, denial codes present, secondary claim present, lines per service
  <g>_codes       most common CARC / RARC / Acuity codes and relabel reasons
  <g>_features    feature values that differ most from the reference (POS, specialty, product, modifier, DX3, quantity)
  <g>_plans       top plans;  <g>_cpts  top CPTs
  <g>_sample.csv  up to --n services: CSN, CPT, plan, score, label flags, auth shape, codes  (EFS only)

  nohup python -u rad_edges.py --run exp_rad_v6_pax_api_s42 --out edges_api > run_edges_api.log 2>&1 &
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
TRUE_V, FALSE_V = {"TRUE", "1", "1.0"}, {"FALSE", "0", "0.0"}
NO_AUTH = r"^(|NONE|NA|N/A|NAR|NULL|NAN|0+|NO AUTH.*|NOT REQ.*|N\.?A\.?|AUTH NOT REQ.*|NO PA.*|RFRL REQD)$"
SCREEN = ["75571", "71271"]
FEATS = ["PLACE_OF_SERVICE_CODE", "SPECIALTY", "PRODUCT_NAME", "FINAL_MODIFIERS", "DX3", "QUANTITY"]


def key(s):
    return s.astype(object).where(s.notna(), None).map(lambda v: "" if v is None else str(v)) \
        .str.strip().str.replace(r"^(\d+)\.0$", r"\1", regex=True)


def clean_uniques(s):
    codes, uniq = pd.factorize(s.astype(object).fillna(""))
    u = pd.Series(uniq, dtype=object).astype(str).str.upper().str.replace(r"\bAS OF\b.*$", "", regex=True) \
        .str.replace(r"\s+", " ", regex=True).str.strip()
    return pd.Series(u.values[codes], index=s.index)


def shape(v):
    s = re.sub(r"[0-9]", "9", re.sub(r"[A-Z]", "A", v))
    s = re.sub(r"[^A9]", "-", s)
    return " ".join(f"{m.group(0)[0]}{len(m.group(0))}" if m.group(0)[0] != "-" else "-" for m in re.finditer(r"(.)\1*", s))


def dataset(path):
    fs, p = (pafs.S3FileSystem(), path.replace("s3://", "")) if path.startswith("s3://") else (pafs.LocalFileSystem(), os.path.abspath(path))
    return ds.dataset(p, filesystem=fs, format="parquet")


def rad_lines(d, cols, lo, hi):
    try:
        t = d.to_table(columns=cols, filter=(ds.field("FINAL_CPT") >= str(lo)) & (ds.field("FINAL_CPT") <= str(hi))).to_pandas()
    except Exception:
        t = d.to_table(columns=cols).to_pandas()
    t["k_cpt"] = key(t.FINAL_CPT).str.upper()
    n = pd.to_numeric(t.k_cpt.where(t.k_cpt.str.fullmatch(r"\d{5}")), errors="coerce")
    return t[n.between(lo, hi)].copy()


def share_table(G, R, col, top=10):
    a = G[col].astype(str).value_counts(normalize=True)
    b = R[col].astype(str).value_counts(normalize=True)
    t = pd.DataFrame({"group_share": a, "ref_share": b}).fillna(0)
    t["diff"] = t.group_share - t.ref_share
    t["group_n"] = G[col].astype(str).value_counts().reindex(t.index).fillna(0).astype(int)
    return t.reindex(t["diff"].abs().sort_values(ascending=False).index).head(top).round(3).assign(feature=col)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scoring", choices=["primary", "max"], default="primary")
    ap.add_argument("--recall", type=float, default=0.85)
    ap.add_argument("--base-path", default=V8)
    ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025, 2026])
    ap.add_argument("--test-year", type=int, default=2026)
    ap.add_argument("--train-end", default="2026-05-01")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--cpt-from", type=int, default=70010)
    ap.add_argument("--cpt-to", type=int, default=79999)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 50)

    # ---- services, scores, outcome
    t = pd.read_parquet(f"{a.run}/test_preds.parquet")
    t = t.loc[:, ~t.columns.duplicated()]
    p = [c for c in t.columns if c.startswith("p_")][0]
    t["k_csn"], t["k_cpt"] = key(t.CSN), key(t.FINAL_CPT).str.upper()
    n = pd.to_numeric(t.k_cpt.where(t.k_cpt.str.fullmatch(r"\d{5}")), errors="coerce")
    t = t[n.between(a.cpt_from, a.cpt_to)].copy()
    t["prim"] = key(t.FILING_ORDER_C).eq("1") if "FILING_ORDER_C" in t else True
    t["has_prim"] = t.groupby(["k_csn", "k_cpt"]).prim.transform("max")
    el = t if a.scoring == "max" else t[t.prim | ~t.has_prim]
    top = el.sort_values(p, ascending=False).drop_duplicates(["k_csn", "k_cpt"])
    keep = ["k_csn", "k_cpt", p, "SRC_ROW"] + [c for c in ["SRC_YEAR", "Primary_DX", "DX3"] if c in top]
    S = t.groupby(["k_csn", "k_cpt"]).y.max().astype(bool).rename("y").reset_index().merge(top[keep].rename(columns={p: "s"}), on=["k_csn", "k_cpt"])
    cut = float(np.quantile(S.s[S.y], 1 - a.recall))
    S["cm"] = np.select([S.y & (S.s >= cut), ~S.y & (S.s >= cut), S.y], ["TP", "FP", "FN"], "TN")
    if "DX3" not in S:
        S["DX3"] = key(S.Primary_DX).str.upper().str.replace(".", "", regex=False).str[:3] if "Primary_DX" in S else "?"
    print(f"{a.run} | scoring {a.scoring} | cut {cut:.4f} | services {len(S):,} | " + " ".join(f"{k} {v:,}" for k, v in S.cm.value_counts().items()))

    # ---- test-year radiology lines: scoring-line features + label evidence over all lines (AMBIGUOUS included)
    dt = dataset(a.base_path.format(year=a.test_year))
    names = dt.schema.names
    want = [c for c in ["CSN", "FINAL_CPT", "PAYOR", "PLAN", "PLACE_OF_SERVICE_CODE", "SPECIALTY", "PRODUCT_NAME", "FINAL_MODIFIERS",
                        "QUANTITY", "FILING_ORDER_C", "LABEL_V6", "LABEL_V6_PAX", "LABEL_V7_STRICT", "LINE_AUTHORIZATION_NUMBER",
                        "ACUITY_AUTH_CODES", "CARC", "RARC", "VISIT_LEVEL_AUTH", "IS_PASSENGER", "RELABEL_REASON", "RELABEL_REASON_V7"]
            if c in names]
    print("evidence columns:", want)
    D = rad_lines(dt, want, a.cpt_from, a.cpt_to)
    D["row"] = np.arange(len(D))
    D["k_csn"] = key(D.CSN)
    D = D[D.k_csn.isin(set(S.k_csn))].copy()
    lab = key(D.LABEL_V6_PAX).str.upper()
    D["ambig"] = ~lab.isin(TRUE_V | FALSE_V)
    D["orig_true"] = key(D.LABEL_V6).str.upper().isin(TRUE_V) if "LABEL_V6" in D else False
    au = key(D.LINE_AUTHORIZATION_NUMBER).str.upper().str.replace(r"[\s,.]+$", "", regex=True) if "LINE_AUTHORIZATION_NUMBER" in D else pd.Series("", index=D.index)
    D["auth"] = au.where(~au.str.fullmatch(NO_AUTH) & au.str.contains(r"\d"), "")
    for c in ["CARC", "RARC", "ACUITY_AUTH_CODES", "RELABEL_REASON", "RELABEL_REASON_V7"]:
        D[c] = key(D[c]) if c in D else ""
    D["vla"] = pd.to_numeric(D.VISIT_LEVEL_AUTH, errors="coerce").fillna(0).eq(1) if "VISIT_LEVEL_AUTH" in D else False
    D["pax"] = pd.to_numeric(D.IS_PASSENGER, errors="coerce").fillna(0).eq(1) if "IS_PASSENGER" in D else False
    D["sec"] = ~key(D.FILING_ORDER_C).eq("1") if "FILING_ORDER_C" in D else False
    j = lambda s: " ; ".join(sorted(set(v for v in s if v))[:4])
    E = D.groupby(["k_csn", "k_cpt"]).agg(lines=("row", "size"), any_ambig=("ambig", "max"), any_orig_true=("orig_true", "max"),
                                         any_auth=("auth", lambda s: bool((s != "").any())), n_auth=("auth", lambda s: len(set(s) - {""})),
                                         auth_shape=("auth", lambda s: next((shape(v) for v in s if v), "")),
                                         carc=("CARC", j), rarc=("RARC", j), acuity=("ACUITY_AUTH_CODES", j),
                                         relabel=("RELABEL_REASON", j), relabel_v7=("RELABEL_REASON_V7", j),
                                         vla=("vla", "max"), pax=("pax", "max"), has_secondary=("sec", "max")).reset_index()
    E["any_code"] = (E.carc + E.rarc + E.acuity).str.len() > 0
    S = S.merge(E, on=["k_csn", "k_cpt"], how="left")
    # scoring-line features: SRC_ROW is the row number in the FULL test-year file, so take() from the unfiltered file
    rows = pd.to_numeric(S.SRC_ROW, errors="coerce")
    if "SRC_YEAR" in S:
        rows = rows.where(pd.to_numeric(S.SRC_YEAR, errors="coerce") == a.test_year)
    ok = rows.notna()
    fc = ["CSN", "PAYOR", "PLAN"] + [f for f in FEATS if f in names]
    F = dt.to_table(columns=fc).take(rows[ok].astype(int).values).to_pandas()
    F.index = S.index[ok]
    match = (key(F.CSN).values == S.k_csn[ok].values).mean()
    for c in fc[1:]:
        S[c] = F[c].reindex(S.index)
    S["plan"] = clean_uniques(S.PAYOR) + " | " + clean_uniques(S.PLAN)
    print(f"scoring line found for {ok.mean():.1%} of services | CSN match {match:.1%}")
    if match < 0.99:
        raise SystemExit("SRC_ROW does not line up with the test-year file")
    del D, F

    # ---- training PA rate per plan + CPT (primary radiology lines, service level)
    agg = []
    for y in a.years:
        t0 = time.time()
        d = dataset(a.base_path.format(year=y))
        cols = [c for c in ["CSN", "FINAL_CPT", "SERVICEDATE", "PAYOR", "PLAN", "LABEL_V6_PAX", "FILING_ORDER_C"] if c in d.schema.names]
        x = rad_lines(d, cols, a.cpt_from, a.cpt_to)
        if "FILING_ORDER_C" in x:
            x = x[key(x.FILING_ORDER_C).eq("1")]
        x = x[pd.to_datetime(x.SERVICEDATE, errors="coerce") < a.train_end]
        v = key(x.LABEL_V6_PAX).str.upper()
        x = x[v.isin(TRUE_V | FALSE_V)].assign(yl=v.isin(TRUE_V), k_csn=key(x.CSN), plan=clean_uniques(x.PAYOR) + " | " + clean_uniques(x.PLAN))
        sv = x.groupby(["k_csn", "k_cpt", "plan"]).yl.max().reset_index()
        agg.append(sv.groupby(["plan", "k_cpt"]).yl.agg(["sum", "count"]))
        print(f"[{y}] training radiology services {len(sv):,} | {time.time() - t0:.0f}s")
    R = pd.concat(agg).groupby(level=[0, 1]).sum()
    R = R.assign(rate_train=R["sum"] / R["count"], n_train=R["count"])[["rate_train", "n_train"]].reset_index()
    S = S.merge(R, on=["plan", "k_cpt"], how="left")
    ok_n = S.n_train >= 20
    S["bin"] = np.select([~ok_n, S.rate_train < 0.05, S.rate_train > 0.8], ["rare", "<5%", ">80%"], "5-80%")

    groups = {"G1_FN_high": (S.cm.eq("FN") & S.bin.eq(">80%"), S.cm.eq("TP") & S.bin.eq(">80%")),
              "G2_FP_high": (S.cm.eq("FP") & S.bin.eq(">80%"), S.cm.eq("TP") & S.bin.eq(">80%")),
              "G3_FN_low": (S.cm.eq("FN") & S.bin.eq("<5%"), S.y),
              "G4_screen_FP": (S.cm.eq("FP") & S.k_cpt.isin(SCREEN), S.cm.eq("TP") & S.k_cpt.isin(SCREEN))}
    ev_cols = ["any_auth", "any_ambig", "any_orig_true", "pax", "vla", "any_code", "has_secondary"]
    out = {}
    for g, (m, ref) in groups.items():
        G, Rf = S[m], S[ref]
        print(f"\n######## {g}: {len(G):,} services (reference {len(Rf):,})")
        if not len(G):
            continue
        ev = pd.DataFrame({"group": G[ev_cols].fillna(False).astype(bool).mean(), "reference": Rf[ev_cols].fillna(False).astype(bool).mean()}).round(3)
        ev.loc["lines_per_service (mean)"] = [G.lines.mean(), Rf.lines.mean()]
        ev.loc["score (median)"] = [G.s.median(), Rf.s.median()]
        out[f"{g}_evidence"] = ev.round(3)
        cd = []
        for c in ["carc", "rarc", "acuity", "relabel", "relabel_v7"]:
            vc = G[c].fillna("").astype(str)
            vc = vc[vc.str.strip(" ;,") != ""].value_counts().head(6)
            cd += [{"field": c, "value": k, "services": int(v)} for k, v in vc.items()]
        out[f"{g}_codes"] = pd.DataFrame(cd)
        out[f"{g}_features"] = pd.concat([share_table(G, Rf, f, 5) for f in FEATS if f in S])
        out[f"{g}_plans"] = G.plan.value_counts().head(10).rename("services").to_frame()
        out[f"{g}_cpts"] = G.k_cpt.value_counts().head(10).rename("services").to_frame()
        smp = G.sort_values("s", ascending=(g.startswith("G1") or g.startswith("G3"))).head(a.n)
        smp[["k_csn", "k_cpt", "plan", "PLACE_OF_SERVICE_CODE", "SPECIALTY", "s", "cm", "rate_train", "n_train", "lines", "any_ambig",
             "any_orig_true", "pax", "vla", "has_secondary", "any_auth", "n_auth", "auth_shape", "carc", "rarc", "acuity", "relabel"]] \
            .round(3).to_csv(f"{a.out}/{g}_sample.csv", index=False)
        for k in [f"{g}_evidence", f"{g}_codes", f"{g}_features", f"{g}_plans", f"{g}_cpts"]:
            out[k].to_csv(f"{a.out}/{k}.csv")
            print(f"\n== {k}\n{out[k].to_string()}")
    sc = S[S.k_cpt.isin(SCREEN) & S.cm.isin(["TP", "FP"])].groupby(["k_cpt", "plan"]).cm.value_counts().unstack(fill_value=0)
    sc = sc.reindex(columns=["TP", "FP"], fill_value=0)
    sc["precision"] = (sc.TP / (sc.TP + sc.FP)).round(3)
    sc = sc.sort_values("FP", ascending=False).head(20)
    sc.to_csv(f"{a.out}/G4_screen_by_plan.csv")
    print(f"\n== G4_screen_by_plan\n{sc.to_string()}")
    print(f"\noutputs -> {a.out}/  (samples have CSNs: keep on EFS)")
    os._exit(0)


if __name__ == "__main__":
    main()



nohup python -u rad_edges.py --run exp_rad_v6_pax_api_s42 --out edges_api > run_edges_api.log 2>&1 &
