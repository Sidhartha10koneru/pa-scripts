"""unknown_lines_check.py - how did the demo and v2 models decide the REAL test services whose CPT the model has no value
for (unknown_cpt: never seen in training, or on fewer than 20 training lines)? Compared with their true labels.

Services = CSN + CPT, primary-only test (<run>_primary_test/test_preds.parquet, the deck's set), May-Jul 2026.
Each model with its own cut-offs (read from the run the deck's way: May services, 85% / 97% recall).
Aggregates only: counts per CPT code, no CSN / patient fields printed or written.

Run from Global_prd_rules (reads only):
  python -u bo_plus_work/unknown_lines_check.py
Writes unknown_lines_check.csv (per model x family x decision) and unknown_lines_by_cpt.csv (per CPT code).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
pd.set_option("display.width", 220)
P = "p_lgb_ctx_full"


def key(s):
    return s.astype(str).str.strip().str.upper().str.replace(r"^(\d+)\.0+$", r"\1", regex=True)


def services(run):
    t = pd.read_parquet(os.path.join(run + "_primary_test", "test_preds.parquet"),
                        columns=["CSN", "SVC_DATE", "FINAL_CPT", "y", P])
    t["CPT"] = key(t.FINAL_CPT)
    s = t.groupby([key(t.CSN).rename("C"), "CPT"]).agg(y=("y", "max"), p=(P, "max"), date=("SVC_DATE", "min"))
    return s.reset_index()


def cutoffs(s):
    m = s[pd.to_datetime(s.date).dt.to_period("M") == pd.Period("2026-05")]
    pos = np.sort(m.p[m.y == 1].values)[::-1]
    pick = lambda r: float(pos[int(np.ceil(r * len(pos))) - 1])  # noqa: E731
    return pick(0.85), pick(0.97)


def decide(p, tf, tl):
    return np.where(p >= tf, "PA required", np.where(p < tl, "PA not required", "Review"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-run", default="exp_rad_v7_strict_api_bo2_s42")
    ap.add_argument("--new-run", default="exp_rad_v7_strict_api_bo2rule_s42")
    ap.add_argument("--rule", default="bo_plus_work")
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.rule))
    import rad_family_v2 as rf

    rows, by_cpt = [], []
    for name, run in (("demo", a.demo_run), ("v2", a.new_run)):
        cats = json.load(open(os.path.join(run, "models", "lgb_ctx_full_categories.json")))
        known = set(key(pd.Series(cats["FINAL_CPT"])))
        s = services(run)
        tf, tl = cutoffs(s)
        s["unknown_cpt"] = ~s.CPT.isin(known)
        s["decision"] = decide(s.p.values, tf, tl)
        s["family_rule"] = s.CPT.map(lambda c: {None: "outside range / not covered"}.get(
            rf.modality(c)[0], "advanced" if rf.modality(c)[0] in rf.ADVANCED_MODALITIES else "other"))
        u = s[s.unknown_cpt]
        print(f"\n== {name}: {run}  cut-offs {tf:.4f} / {tl:.4f}  services {len(s):,}  "
              f"unknown-CPT services {len(u):,} ({len(u) / len(s):.2%}), PA {int(u.y.sum())} ({u.y.mean():.1%})")
        for fam, g in [("ALL unknown", u)] + list(u.groupby("family_rule")):
            pa, flag, rev, clr = g.y == 1, g.decision == "PA required", g.decision == "Review", g.decision == "PA not required"
            r = {"model": name, "family": fam, "services": len(g), "PA": int(pa.sum()),
                 "flagged": int(flag.sum()), "review": int(rev.sum()), "cleared": int(clr.sum()),
                 "TP": int((flag & pa).sum()), "FP": int((flag & ~pa).sum()),
                 "PA_in_review": int((rev & pa).sum()), "missed_PA_cleared": int((clr & pa).sum()),
                 "precision_flagged": round((flag & pa).sum() / max(flag.sum(), 1), 3),
                 "recall_flagged": round((flag & pa).sum() / max(pa.sum(), 1), 3),
                 "recall_flag_or_review": round(((flag | rev) & pa).sum() / max(pa.sum(), 1), 3)}
            rows.append(r)
        bc = u.groupby(["CPT", "family_rule"]).agg(services=("y", "size"), PA=("y", "sum"), mean_score=("p", "mean"),
                                                   flagged=("decision", lambda d: int((d == "PA required").sum())),
                                                   cleared=("decision", lambda d: int((d == "PA not required").sum())))
        by_cpt.append(bc.assign(model=name).reset_index())
    R = pd.DataFrame(rows)
    print("\n== UNKNOWN-CPT SERVICES: decisions vs true labels (primary-only test, May-Jul 2026)\n" + R.to_string(index=False))
    B = pd.concat(by_cpt).pivot_table(index=["CPT", "family_rule"], columns="model",
                                       values=["services", "PA", "mean_score", "flagged", "cleared"]).round(3)
    B.columns = [f"{m}_{v}" for v, m in B.columns]
    B = B.reset_index().sort_values("v2_services" if "v2_services" in B else B.columns[2], ascending=False)
    print("\n== BY CPT (top 30 by services)\n" + B.head(30).to_string(index=False))
    R.to_csv("unknown_lines_check.csv", index=False)
    B.to_csv("unknown_lines_by_cpt.csv", index=False)
    print("\nwritten unknown_lines_check.csv, unknown_lines_by_cpt.csv (aggregates and CPT codes only)")


if __name__ == "__main__":
    main()
