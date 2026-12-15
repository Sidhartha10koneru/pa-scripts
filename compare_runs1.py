"""compare_runs.py - demo back-off run vs the current_plus retrain, side by side, from the CSVs each run saved.
Aggregates only (no CSN / patient IDs printed or written).

Run from Global_prd_rules:
  python -u compare_runs.py
  python -u compare_runs.py --old exp_rad_v7_strict_api_bo2_s42 --new exp_rad_v7_strict_api_bo2plus_s42
Compares <run>/ (all lines) and <run>_primary_test/ (primary only, comparable with the benchmark), and the
scores of the CPTs whose family changed (rad_family.EXTRA_ADVANCED). Writes compare_runs.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd

MOVED = [(75580, 75580), (76376, 76377), (74261, 74263), (77011, 77014), (77021, 77022)]
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)


def read(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def side_by_side(old, new, keys, label, show=None):
    if old is None or new is None:
        print(f"  ({label}: file missing in one run)")
        return None
    if "TP" in old.columns:          # operating points: keep the rows that carry a confusion matrix
        old, new = old[old.TP.notna()], new[new.TP.notna()]
    keys = keys + [c for c in old.columns if c not in keys and not pd.api.types.is_numeric_dtype(old[c]) and c in new.columns]
    num = [c for c in old.columns if c not in keys and pd.api.types.is_numeric_dtype(old[c]) and c in new.columns]
    if show:
        num = [c for c in num if c in show]
    m = old[keys + num].merge(new[keys + num], on=keys, suffixes=("_old", "_new"))
    for c in num:
        m[f"{c}_diff"] = m[f"{c}_new"] - m[f"{c}_old"]
    cols = keys + [x for c in num for x in (f"{c}_old", f"{c}_new", f"{c}_diff")]
    print(m[cols].round(4).to_string(index=False))
    if len(m) > len(old):
        print(f"  (note: {len(m)} merged rows for {len(old)} - keys not unique)")
    m.insert(0, "table", label)
    return m


def col(df, names):
    return next((c for c in names if c in df.columns), None)


def moved_check(old_dir, new_dir):
    po, pn = os.path.join(old_dir, "test_preds.parquet"), os.path.join(new_dir, "test_preds.parquet")
    if not (os.path.exists(po) and os.path.exists(pn)):
        print("  (test_preds.parquet missing)"); return
    o, n = pd.read_parquet(po), pd.read_parquet(pn)
    c_cpt, c_y = col(o, ["FINAL_CPT", "cpt", "CPT"]), col(o, ["y", "label", "pa_label", "LABEL"])
    c_p = col(o, ["p_lgb_ctx_full", "lgb_ctx_full", "p", "score", "pred", "prob"])
    if not (c_cpt and c_y and c_p):
        print(f"  could not find cpt / label / score columns; columns are: {list(o.columns)}"); return
    k = [c for c in ("CSN", "SVC_DATE", "FINAL_CPT", "FINAL_MODIFIERS", "SRC_ROW") if c in o.columns and c in n.columns]
    if len(o) != len(n) or not k:
        print(f"  row counts differ ({len(o):,} vs {len(n):,}) or no join keys - skipping"); return
    n = o[k].merge(n[k + [c_p]], on=k, how="left")             # align rows (IDs used for the join only, never printed)
    if n[c_p].isna().any():
        print(f"  {int(n[c_p].isna().sum()):,} rows did not match between runs - skipping"); return
    cpt = o[c_cpt].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    num = pd.to_numeric(cpt, errors="coerce")
    moved = np.zeros(len(o), bool)
    for lo, hi in MOVED:
        moved |= ((num >= lo) & (num <= hi)).values
    d = pd.DataFrame({"cpt": cpt, "y": o[c_y].astype(int).values, "old": o[c_p].values, "new": n[c_p].values})
    d["group"] = np.where(moved, "moved CPTs", "all other CPTs")
    g = d.groupby("group").apply(lambda x: pd.Series({
        "lines": len(x), "PA": int(x.y.sum()), "mean_score_old": x.old.mean(), "mean_score_new": x.new.mean(),
        "max_abs_change": (x.new - x.old).abs().max()}), include_groups=False)
    print(g.round(4).to_string())
    per = d[moved].groupby("cpt").agg(lines=("y", "size"), PA=("y", "sum"), old=("old", "mean"), new=("new", "mean"))
    if len(per):
        print("\n  moved CPTs in the test set (mean score per code):")
        print(per.round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="exp_rad_v7_strict_api_bo2_s42")
    ap.add_argument("--new", default="exp_rad_v7_strict_api_bo2plus_s42")
    a = ap.parse_args()
    out = []
    for suffix, title in (("_primary_test", "PRIMARY-ONLY TEST (comparable with the benchmark)"), ("", "ALL LINES TEST")):
        od, nd = a.old + suffix, a.new + suffix
        print(f"\n######## {title}: {od}  vs  {nd}")
        print("\n== metrics (AP = AUC-PR)")
        out.append(side_by_side(read(f"{od}/metrics.csv"), read(f"{nd}/metrics.csv"), ["model"], f"metrics{suffix}",
                                show=["AP_svc", "AUC_svc", "AP_enc", "AP_line", "brier_enc", "ECE_enc"]))
        print("\n== operating points (precision / FP / FN at 80/90/95% recall)")
        op = read(f"{od}/operating_points.csv")
        keys = [k for k in ("unit", "model", "target") if op is not None and k in op.columns]
        out.append(side_by_side(op, read(f"{nd}/operating_points.csv"), keys, f"operating_points{suffix}",
                                show=["threshold", "precision", "TP", "FP", "FN"]))
        if suffix:
            print("\n== CPTs whose family changed (new) vs all others - test-set scores")
            moved_check(od, nd)
    pd.concat([m for m in out if m is not None], ignore_index=True).to_csv("compare_runs.csv", index=False)
    print("\nwritten compare_runs.csv (aggregates only)")


if __name__ == "__main__":
    main()
