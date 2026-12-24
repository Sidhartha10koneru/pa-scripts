"""product_missing_check.py - how much does a missing product name move the v2 model?

Scores the 2026 test lines through the v2 package twice: as recorded, and with PRODUCT_NAME blanked on every line
(as if the request never carried it). Same model, same 1 May 2026 snapshot, v2 cut-offs. Reports:
  [1] how often product is blank in the real test data, and the PA rate blank vs present
  [2] what the model does with a blank: is there a blank category in training, which product values exist
  [3] blanking product on lines that HAD one: score change, decision flips (3 x 3), AUC-PR, missed PA, false alarms
  [4] the same by product (top 12 by volume) - where the swings come from
Services = CSN + CPT, primary line (filing order 1) else highest score, May-Jul 2026.
Aggregates only (product names, counts, rates): no CSN, patient or provider fields written or printed.

Run from Global_prd_rules (reads only; ~10-15 min, mostly reading the test year from S3):
  nohup python -u bo_plus_work/product_missing_check.py > product_missing_check.log 2>&1 &          # v2 package
  python -u bo_plus_work/product_missing_check.py --model-run exp_rad_v7_strict_api_bo2prodA1_s42 --blank both
     (a retrained run, scored from its own model folder + saved 'test' snapshot, cut-offs set on May the deck's way)
--blank product | pos | both  (default product). Writes product_missing_check[_<tag>].csv and ..._by_product.csv.
"""
import sys

sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.fs as pafs  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

DATA = "s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{year}_std.parquet"
RAW = ["FINAL_CPT", "FINAL_MODIFIERS", "PLACE_OF_SERVICE_CODE", "PAYOR", "PLAN", "Primary_DX", "SPECIALTY",
       "SERVICEPROVIDERNPI", "PRODUCT_NAME", "QUANTITY", "BIRTH_DATE", "SERVICEDATE"]
BLANKS = {"", "NAN", "NONE", "NULL", "<NA>", "NAT"}
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def key(s):
    return s.astype(str).str.strip().str.upper().str.replace(r"^(\d+)\.0+$", r"\1", regex=True)


def is_blank(s):
    return s.isna() | s.astype(str).str.strip().str.upper().isin(BLANKS)


def services(t, p):
    d = pd.DataFrame({"CSN": key(t.CSN), "CPT": key(t.FINAL_CPT), "y": t["_y"].values, "p": p,
                      "prim": key(t.FILING_ORDER_C).eq("1").values if "FILING_ORDER_C" in t else False,
                      "row": np.arange(len(t))})
    d = d.sort_values(["CSN", "CPT", "prim", "p"], ascending=[True, True, False, False])
    g = d.groupby(["CSN", "CPT"], sort=False)
    s = g.head(1).set_index(["CSN", "CPT"])
    s["y"] = g.y.max()
    return s


def decide(p, tf, tl):
    return np.where(p >= tf, "PA required", np.where(p < tl, "PA not required", "Review"))


def at_recall(y, p, r):
    cut = np.sort(p[y])[::-1][int(np.ceil(r * y.sum())) - 1]
    f = p >= cut
    return int((f & ~y).sum()), round(int((f & y).sum()) / max(int(f.sum()), 1), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default="pa_model_bo_v2")
    ap.add_argument("--run", default="exp_rad_v7_strict_api_bo2rule_s42")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--snapshot", default="2026-05-01")
    ap.add_argument("--model-run", help="score a retrained run folder instead of the package (its models/ + backoff/)")
    ap.add_argument("--blank", choices=["product", "pos", "both"], default="product")
    a = ap.parse_args()
    pkg = os.path.abspath(a.pkg)
    sys.path.insert(0, pkg)
    import rad_family_v2
    rad_family_v2.patch(os.path.join(pkg, "bo_code"))
    from pa_predict_bo import PAPredictorBO
    from pa_predict import norm, MISSING

    if a.model_run:
        a.run = a.model_run
        tp = pd.read_parquet(os.path.join(a.run + "_primary_test", "test_preds.parquet"),
                             columns=["CSN", "SVC_DATE", "FINAL_CPT", "y", "p_lgb_ctx_full"])
        tp = tp[pd.to_datetime(tp.SVC_DATE).dt.to_period("M") == pd.Period("2026-05")]
        sv = tp.groupby(["CSN", "FINAL_CPT"]).agg(y=("y", "max"), p=("p_lgb_ctx_full", "max"))
        pos = np.sort(sv.p[sv.y == 1].values)[::-1]
        tf, tl = (float(pos[int(np.ceil(q * len(pos))) - 1]) for q in (0.85, 0.97))
        m = PAPredictorBO(os.path.join(a.run, "models"), os.path.join(pkg, "bo_code"),
                          lookup_dir=os.path.join(a.run, "backoff"), snapshot="test", t_flag=tf, t_low=tl)
        print(f"scoring run {a.run} (its own model + saved test snapshot), cut-offs set on May: {tf:.4f} / {tl:.4f}")
    else:
        c = json.load(open(os.path.join(pkg, "model_bo", "cutoffs.json")))
        tf, tl = c["t_flag"], c["t_low"]
        m = PAPredictorBO(os.path.join(pkg, "model_bo"), os.path.join(pkg, "bo_code"),
                          lookup_dir=os.path.join(pkg, "model_bo", "lookups"), snapshot=a.snapshot, t_flag=tf, t_low=tl)
    tag = ("" if not a.model_run else "_" + os.path.basename(a.model_run.rstrip("/"))) + ("" if a.blank == "product" else "_" + a.blank)
    fields = {"product": ["PRODUCT_NAME"], "pos": ["PLACE_OF_SERVICE_CODE"],
              "both": ["PRODUCT_NAME", "PLACE_OF_SERVICE_CODE"]}[a.blank]
    out = []

    # ---- test lines + raw inputs (same rebuild as the package build)
    t = pd.read_parquet(os.path.join(a.run, "test_preds.parquet"))
    t = t.loc[:, ~t.columns.duplicated()]
    if "SRC_YEAR" in t:
        t = t[pd.to_numeric(t.SRC_YEAR, errors="coerce") == a.year]
    t = t.reset_index(drop=True)
    t["_y"] = pd.to_numeric(t["y"]).astype(int)
    path = a.data.format(year=a.year)
    fs = pafs.S3FileSystem() if path.startswith("s3://") else None
    raw = pd.read_parquet(path.replace("s3://", "") if fs else path, columns=RAW, filesystem=fs)
    r = raw.iloc[pd.to_numeric(t.SRC_ROW).astype(int).values].reset_index(drop=True)
    del raw
    dob, dos = pd.to_datetime(r.BIRTH_DATE, errors="coerce"), pd.to_datetime(r.SERVICEDATE, errors="coerce")
    age = (dos.dt.year - dob.dt.year) - ((dos.dt.month * 100 + dos.dt.day) < (dob.dt.month * 100 + dob.dt.day)).astype(int)
    r["PAT_AGE"] = age.where(age.between(0, 120)).clip(upper=90)
    r = r.drop(columns=["BIRTH_DATE", "SERVICEDATE"])
    print(f"test lines {len(t):,}, cut-offs {tf:.4f} / {tl:.4f}, blanking {fields}", flush=True)

    # ---- [1] blank product in the real data
    blank = is_blank(r.PRODUCT_NAME).values
    y = t._y.values.astype(bool)
    print(f"\n[1] product blank on {blank.mean():.2%} of test lines ({blank.sum():,}); PA rate blank "
          f"{y[blank].mean():.2%} vs present {y[~blank].mean():.2%}")
    out += [{"section": "1 data", "measure": "test lines with blank product", "value": int(blank.sum())},
            {"section": "1 data", "measure": "share of test lines blank", "value": round(float(blank.mean()), 4)},
            {"section": "1 data", "measure": "PA rate, product blank", "value": round(float(y[blank].mean()), 4) if blank.any() else None},
            {"section": "1 data", "measure": "PA rate, product present", "value": round(float(y[~blank].mean()), 4)}]

    # ---- [2] what the model holds for product
    cats = m.cats.get("PRODUCT_NAME", [])
    blank_cats = [c for c in cats if norm(c) in BLANKS or norm(c) == MISSING]
    print(f"\n[2] model knows {len(cats)} product values; blank-like categories in training: {blank_cats or 'none'}")
    print("    (a request with no product is matched to that category if there is one, else treated as missing)")
    out.append({"section": "2 model", "measure": "product values known / blank-like ones",
                "value": f"{len(cats)} / {blank_cats or 'none'}"})

    # ---- [3] score as recorded vs product blanked
    recs = r.to_dict("records")
    p0 = np.array([o["score"] for o in m.predict(recs)])
    ref = pd.to_numeric(t["p_lgb_ctx_full"]).values
    print(f"\n    check: as-recorded scores vs run's test predictions, max |diff| {np.abs(p0 - ref).max():.2e}", flush=True)
    for rec in recs:
        for f in fields:
            rec[f] = None
    p1 = np.array([o["score"] for o in m.predict(recs)])

    s0, s1 = services(t, p0), services(t, p1)
    s1 = s1.loc[s0.index]
    had = ~blank[s0.row.values]                       # services whose chosen line HAD a product
    ys = s0.y.values.astype(bool)
    d0, d1 = decide(s0.p.values, tf, tl), decide(s1.p.values, tf, tl)
    dif = np.abs(s1.p.values - s0.p.values)
    print(f"\n[3] services {len(s0):,} (PA {ys.sum():,}); with a product recorded {had.sum():,}")
    rows = []
    for name, p in (("as recorded", s0.p.values), (f"{a.blank} blanked", s1.p.values)):
        dd = decide(p, tf, tl)
        rows.append({"scoring": name, "AUC_PR": round(average_precision_score(ys, p), 4),
                     "AUC_PR_product_recorded": round(average_precision_score(ys[had], p[had]), 4),
                     "flagged": int((dd == "PA required").sum()), "review": int((dd == "Review").sum()),
                     "PA_cleared(missed)": int(((dd == "PA not required") & ys).sum()),
                     "false_alarms": int(((dd == "PA required") & ~ys).sum()),
                     "FP@85%recall": at_recall(ys, p, 0.85)[0], "precision@85%recall": at_recall(ys, p, 0.85)[1]})
    R = pd.DataFrame(rows)
    print(R.to_string(index=False))
    flips = pd.crosstab(pd.Series(d0[had], name="as recorded"), pd.Series(d1[had], name="product blanked"))
    print(f"\n    decisions on services that had a product (rows: as recorded, cols: blanked)\n{flips}")
    ch = (d0 != d1) & had
    print(f"\n    decision changed: {ch.sum():,} of {had.sum():,} ({ch.sum() / max(had.sum(), 1):.1%}); "
          f"PA services now cleared: {int((ch & ys & (d1 == 'PA not required')).sum())}; "
          f"score change mean {dif[had].mean():.3f}, 90th pct {np.quantile(dif[had], 0.9):.3f}, "
          f"max {dif[had].max():.3f}; changed by > 0.2: {(dif[had] > 0.2).mean():.1%}")
    out += [{"section": "3 blanked", "measure": f"{k} ({row['scoring']})", "value": v}
            for row in rows for k, v in row.items() if k != "scoring"]
    out += [{"section": "3 blanked", "measure": "decision changed (services that had a product)", "value": int(ch.sum())},
            {"section": "3 blanked", "measure": "share changed", "value": round(float(ch.sum() / max(had.sum(), 1)), 4)},
            {"section": "3 blanked", "measure": "PA services cleared after blanking", "value": int((ch & ys & (d1 == "PA not required")).sum())},
            {"section": "3 blanked", "measure": "mean |score change|", "value": round(float(dif[had].mean()), 4)},
            {"section": "3 blanked", "measure": "90th pct |score change|", "value": round(float(np.quantile(dif[had], 0.9)), 4)},
            {"section": "3 blanked", "measure": "share with |change| > 0.2", "value": round(float((dif[had] > 0.2).mean()), 4)}]

    # ---- [4] by product
    prod = r.PRODUCT_NAME.astype(str).values[s0.row.values]
    B = pd.DataFrame({"product": prod, "had": had, "y": ys, "d0": d0, "d1": d1, "dif": dif})[had]
    by = B.groupby("product").agg(services=("y", "size"), PA_rate=("y", "mean"), mean_abs_change=("dif", "mean"),
                                  decisions_changed=("d0", lambda s: int((s != B.loc[s.index, "d1"]).sum())),
                                  PA_cleared_after=("y", lambda s: int((s & (B.loc[s.index, "d1"] == "PA not required")
                                                                         & (B.loc[s.index, "d0"] != "PA not required")).sum())))
    by["share_changed"] = (by.decisions_changed / by.services).round(3)
    by = by.sort_values("services", ascending=False).round(3)
    print("\n[4] by product (top 12 by services)\n" + by.head(12).to_string())
    pd.DataFrame(out).to_csv(f"product_missing_check{tag}.csv", index=False)
    by.to_csv(f"product_missing_by_product{tag}.csv")
    print(f"\nwritten product_missing_check{tag}.csv, product_missing_by_product{tag}.csv (aggregates and product names only)")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
