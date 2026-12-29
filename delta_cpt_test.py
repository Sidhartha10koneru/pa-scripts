"""delta_cpt_test.py - is the CPT family working for radiology codes the model has NOT seen?

Delta  = radiology CPT codes (70010-79999, 5 digits) found in our claims (cpt_inventory.csv, any year) or on the UHC
         published PA list, MINUS the codes the model knows (its FINAL_CPT values: codes on >= 20 training lines).
         Split into "in our data but rare" and "never in our data (UHC list only)".
Label  = ASSUMED, not ground truth: advanced imaging (CT / MR / PET / nuclear / 3D post-processing, by the modality
         rule) => PA expected; other radiology => no PA expected. Tests whether the family routes codes as intended.

Test A  CPT only      : each delta code scored with every other field blank.
Test B  context panel : each delta code scored in the N most common real request contexts (payer, plan, place of
                        service, product + the most common diagnosis / specialty / age of that context), May-Jul 2026.
Control               : the most-used KNOWN advanced-imaging codes, scored the same way - what a known code gets.
Each context's real advanced-imaging PA rate (known codes, test period) is reported next to the results, because
"advanced imaging needs PA" holds at some payers and not others.

Run from Global_prd_rules (reads only; ~5-10 min, mostly reading the test year from S3):
  python -u bo_plus_work/delta_cpt_test.py                       # all delta codes, v3 package
  python -u bo_plus_work/delta_cpt_test.py --sample 0.5          # 50% of the delta, stratified by family
Writes delta_cpt_by_code.csv, delta_cpt_by_family.csv, delta_cpt_contexts.csv - CPT codes, payer/plan names and
aggregates only (no CSN, patient or provider fields).
"""
import sys

sys.dont_write_bytecode = True
import argparse  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.fs as pafs  # noqa: E402

DATA = "s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{year}_std.parquet"
RAW = ["FINAL_CPT", "PLACE_OF_SERVICE_CODE", "PAYOR", "PLAN", "Primary_DX", "SPECIALTY", "PRODUCT_NAME",
       "BIRTH_DATE", "SERVICEDATE"]
CTX = ["PAYOR", "PLAN", "PLACE_OF_SERVICE_CODE", "PRODUCT_NAME"]
BLANK = {"", "NAN", "NONE", "NULL", "<NA>", "NAT"}
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def norm(s):
    return s.astype(str).str.strip().str.upper().str.replace(r"^(\d+)\.0+$", r"\1", regex=True)


def in_range(s):
    n = pd.to_numeric(s.where(s.str.fullmatch(r"\d{5}")), errors="coerce")
    return n.between(70010, 79999)


def first_cpt_col(df):
    for c in df.columns:
        if "cpt" in c.lower() or "code" in c.lower():
            return c
    return df.columns[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default="pa_model_bo_v3")
    ap.add_argument("--run", default="exp_rad_v7_strict_api_bo2prodA1v_s42", help="for the real test contexts")
    ap.add_argument("--inventory", default="pa_model_bo_v1/cpt_inventory.csv")
    ap.add_argument("--uhc", default="pa_model_bo_v1/uhc_unknown_cpt_scores.csv")
    ap.add_argument("--snapshot", default="2026-05-01")
    ap.add_argument("--contexts", type=int, default=15)
    ap.add_argument("--controls", type=int, default=20)
    ap.add_argument("--sample", type=float, default=1.0, help="share of the delta to test, stratified by family")
    a = ap.parse_args()
    pkg = os.path.abspath(a.pkg)
    sys.path.insert(0, pkg)
    import rad_family_v2 as rf
    from pa_predict_bo_v2 import PAPredictorBOv2
    m = PAPredictorBOv2(os.path.join(pkg, "model_bo"), os.path.join(pkg, "bo_code"), snapshot=a.snapshot)
    tf, tl = m.t_flag, m.t_low
    known = set(norm(pd.Series(m.cats["FINAL_CPT"])))

    # ---- delta
    inv = pd.read_csv(a.inventory, dtype=str)
    inv["CPT"] = norm(inv[first_cpt_col(inv)])
    yr = [c for c in inv.columns if c.startswith("rows_")]
    inv["rows_all"] = inv[yr].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) if yr else np.nan
    inv = inv[in_range(inv.CPT)]
    uhc = pd.read_csv(a.uhc, dtype=str) if os.path.exists(a.uhc) else pd.DataFrame(columns=["cpt"])
    uhc_codes = set(norm(uhc[first_cpt_col(uhc)])) if len(uhc) else set()
    uhc_codes = {c for c in uhc_codes if in_range(pd.Series([c])).iloc[0]}
    codes = sorted((set(inv.CPT) | uhc_codes) - known)
    rows = inv.set_index("CPT")["rows_all"]
    D = pd.DataFrame({"cpt": codes})
    D["source"] = np.where(D.cpt.isin(inv.CPT), "in our data (rare)", "UHC list only (never in our data)")
    D["rows_in_data"] = D.cpt.map(rows).fillna(0).astype(int)
    D["on_uhc_list"] = D.cpt.isin(uhc_codes)
    D["modality"] = D.cpt.map(lambda c: rf.modality(c)[0] or "not covered")
    D["family"] = np.where(D.modality.isin(list(rf.ADVANCED_MODALITIES)), "advanced imaging",
                           np.where(D.modality == "not covered", "not covered", "radiology other"))
    D["expected"] = np.where(D.family == "advanced imaging", "PA", "no PA")
    if a.sample < 1:
        D = D.groupby("family", group_keys=False).apply(lambda g: g.sample(frac=a.sample, random_state=42))
    print(f"model knows {len(known):,} CPT values; radiology codes in inventory {inv.CPT.nunique():,}, on UHC list "
          f"{len(uhc_codes)}; delta tested {len(D):,} (sample {a.sample:.0%})")
    print(D.groupby(["family", "source"]).size().rename("codes").to_string())

    # ---- real contexts from the test period
    t = pd.read_parquet(os.path.join(a.run, "test_preds.parquet"))
    t = t.loc[:, ~t.columns.duplicated()]
    if "SRC_YEAR" in t:
        t = t[pd.to_numeric(t.SRC_YEAR, errors="coerce") == 2026]
    raw = pd.read_parquet(DATA.format(year=2026).replace("s3://", ""), columns=RAW, filesystem=pafs.S3FileSystem())
    r = raw.iloc[pd.to_numeric(t.SRC_ROW).astype(int).values].reset_index(drop=True)
    del raw
    r["y"] = pd.to_numeric(t["y"]).astype(int).values
    dob, dos = pd.to_datetime(r.BIRTH_DATE, errors="coerce"), pd.to_datetime(r.SERVICEDATE, errors="coerce")
    r["PAT_AGE"] = ((dos.dt.year - dob.dt.year) - ((dos.dt.month * 100 + dos.dt.day) < (dob.dt.month * 100 + dob.dt.day))
                    .astype(int)).where(lambda x: x.between(0, 120)).clip(upper=90)
    for c in CTX + ["Primary_DX", "SPECIALTY"]:
        r[c] = r[c].astype(str)
    r = r[~r.PRODUCT_NAME.str.strip().str.upper().isin(BLANK)]
    r["CPT"] = norm(r.FINAL_CPT)
    r["adv"] = r.CPT.map(lambda c: rf.modality(c)[0] in rf.ADVANCED_MODALITIES)
    top = r.groupby(CTX).size().sort_values(ascending=False).head(a.contexts).index
    C = []
    for k in top:
        g = r.set_index(CTX).loc[k]
        ga = g[g.adv]
        C.append({**dict(zip(CTX, k)), "Primary_DX": g.Primary_DX.mode().iat[0], "SPECIALTY": g.SPECIALTY.mode().iat[0],
                  "PAT_AGE": float(g.PAT_AGE.median()), "QUANTITY": 1, "test_lines": len(g),
                  "adv_lines": len(ga), "adv_PA_rate_real": round(ga.y.mean(), 3) if len(ga) else np.nan})
    C = pd.DataFrame(C)
    ctx_recs = C[CTX + ["Primary_DX", "SPECIALTY", "PAT_AGE", "QUANTITY"]].to_dict("records")

    # ---- controls: most-used known advanced codes in the test period
    ka = r[r.adv & r.CPT.isin(known)].CPT.value_counts().head(a.controls).index.tolist()

    def score(code_list, recs):
        out = m.predict([{**rec, "FINAL_CPT": c} for c in code_list for rec in recs])
        n = len(recs)
        return [out[i * n:(i + 1) * n] for i in range(len(code_list))]

    dec = lambda s: "PA required" if s >= tf else ("PA not required" if s < tl else "Review")  # noqa: E731
    blank_rec = [{"FINAL_CPT": None}]
    for name, frame in (("delta", D), ("control", pd.DataFrame({"cpt": ka}))):
        A = score(frame.cpt.tolist(), blank_rec)
        B = score(frame.cpt.tolist(), ctx_recs)
        frame["A_cpt_only_score"] = [round(x[0]["score"], 4) for x in A]
        frame["A_cpt_only_decision"] = [x[0]["decision"] for x in A]
        frame["A_family_used"] = [x[0]["cpt_family"] for x in A]
        frame["B_mean_score"] = [round(np.mean([o["score"] for o in x]), 4) for x in B]
        for lab in ("PA required", "Review", "PA not required"):
            frame[f"B_share_{lab.replace(' ', '_')}"] = [round(np.mean([o["decision"] == lab for o in x]), 3) for x in B]
        if name == "control":
            Ctl = frame
            for j, col in enumerate(C.index):
                C.loc[col, "known_adv_mean_score"] = round(np.mean([x[j]["score"] for x in B]), 4)
        else:
            for j, col in enumerate(C.index):
                for fam in ("advanced imaging", "radiology other"):
                    sel = [x[j]["score"] for x, f in zip(B, D.family) if f == fam]
                    C.loc[col, f"unknown_{fam.split()[0]}_mean_score"] = round(np.mean(sel), 4) if sel else np.nan

    # ---- summaries
    D["A_matches_expected"] = np.where(D.expected == "PA", D.A_cpt_only_decision != "PA not required",
                                       D.A_cpt_only_decision == "PA not required")
    D["B_matches_expected_share"] = np.where(D.expected == "PA", 1 - D["B_share_PA_not_required"],
                                             D["B_share_PA_not_required"])
    F = D.groupby("family").agg(codes=("cpt", "size"), expected=("expected", "first"),
                                A_mean_score=("A_cpt_only_score", "mean"),
                                A_matches_expected=("A_matches_expected", "mean"),
                                B_mean_score=("B_mean_score", "mean"),
                                B_share_PA_required=("B_share_PA_required", "mean"),
                                B_share_review=("B_share_Review", "mean"),
                                B_share_cleared=("B_share_PA_not_required", "mean"),
                                B_matches_expected=("B_matches_expected_share", "mean")).round(3)
    ctl = pd.DataFrame([{"codes": len(Ctl), "expected": "PA", "A_mean_score": Ctl.A_cpt_only_score.mean(),
                         "B_mean_score": Ctl.B_mean_score.mean(), "B_share_PA_required": Ctl.B_share_PA_required.mean(),
                         "B_share_review": Ctl.B_share_Review.mean(), "B_share_cleared": Ctl.B_share_PA_not_required.mean()}],
                       index=["CONTROL: known advanced codes"]).round(3)
    F = pd.concat([F, ctl])
    print(f"\ncut-offs {tf:.4f} / {tl:.4f}; snapshot {a.snapshot}; {len(C)} contexts")
    print("\n== BY FAMILY (A = CPT only, B = context panel; 'matches' uses the ASSUMED label)\n" + F.to_string())
    print("\n== CONTEXTS (real advanced-imaging PA rate in May-Jul 2026 vs model scores)\n" +
          C.drop(columns=["Primary_DX", "SPECIALTY", "QUANTITY"]).to_string(index=False))
    off = D[~D.A_matches_expected | (D.B_matches_expected_share < 0.5)]
    print(f"\n== CODES NOT MATCHING THE ASSUMED LABEL ({len(off)})\n" +
          off[["cpt", "family", "modality", "source", "on_uhc_list", "A_cpt_only_score", "A_cpt_only_decision",
               "B_mean_score", "B_share_PA_required", "B_share_PA_not_required"]].head(40).to_string(index=False))
    pd.concat([D.assign(kind="delta"), Ctl.assign(kind="control")]).to_csv("delta_cpt_by_code.csv", index=False)
    F.to_csv("delta_cpt_by_family.csv")
    C.to_csv("delta_cpt_contexts.csv", index=False)
    print("\nwritten delta_cpt_by_code.csv, delta_cpt_by_family.csv, delta_cpt_contexts.csv")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()


python -u bo_plus_work/delta_cpt_test.py > delta_cpt_test.log 2>&1; grep -A40 "== BY FAMILY" delta_cpt_test.log | head -60; grep -A45 "== CODES NOT MATCHING" delta_cpt_test.log | head -50
