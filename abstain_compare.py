"""abstain_compare.py - the deck's test-set slide (confusion matrix with review) and abstain slide, for the frozen
model AND the back-off (PA history) model, computed the same way. Aggregates only (no CSN).

Method (as in the deck): services (CSN + CPT), radiology, V7 strict, primary-line score, May-Jul 2026.
  t_flag = highest score keeping >= 85% of May 2026 PA services flagged
  t_low  = highest score keeping >= 97% of May 2026 PA services above it
  score >= t_flag -> PA required;  score < t_low -> PA not required;  otherwise -> review (abstain)
The frozen row must reproduce the deck (TP 9,204, FN 292, review 1,333 / 2,854, FP 2,409, TN 126,627);
if it does, the back-off row is directly comparable.

Run from the folder that holds share/ and scores/ (where registry_rows.py ran):
  python -u abstain_compare.py
"""
import numpy as np
import pandas as pd

MODELS = [("Frozen (API fields, V7 strict)", "share/frozen_v7_api_service_scores.parquet"),
          ("Back-off (+ PA history)", "scores/v7_api_bo_service_scores.parquet")]
SCORE = "score_primary"


def cut_at_recall(y, p, r):
    return float(np.sort(p[y])[::-1][int(np.ceil(r * y.sum())) - 1])


rows = []
for name, f in MODELS:
    s = pd.read_parquet(f)
    y, p = s.y.values.astype(bool), s[SCORE].values.astype(float)
    tune = (s.set == "tune").values
    tf, tl = cut_at_recall(y[tune], p[tune], 0.85), cut_at_recall(y[tune], p[tune], 0.97)
    req, notr = p >= tf, p < tl
    rev = ~req & ~notr
    pa, npa = y.sum(), (~y).sum()
    tp, fn, rv_pa = (req & y).sum(), (notr & y).sum(), (rev & y).sum()
    fp, tn, rv_n = (req & ~y).sum(), (notr & ~y).sum(), (rev & ~y).sum()
    fn_single = (~req & y).sum()                      # without abstain: one cut-off (t_flag), review = cleared
    r = {"Model": name, "Services": len(y), "PA": int(pa), "t_flag": round(tf, 4), "t_low": round(tl, 4),
         "TP": int(tp), "TP_%": 100 * tp / pa, "FN": int(fn), "FN_%": 100 * fn / pa,
         "Review_PA": int(rv_pa), "Review_PA_%": 100 * rv_pa / pa,
         "FP": int(fp), "FP_%": 100 * fp / npa, "TN": int(tn), "TN_%": 100 * tn / npa,
         "Review_notPA": int(rv_n), "Review_notPA_%": 100 * rv_n / npa,
         "Review_total": int(rv_pa + rv_n), "Review_%_of_services": 100 * (rv_pa + rv_n) / len(y),
         "Review_PA_share_%": 100 * rv_pa / max(rv_pa + rv_n, 1),
         "Precision_%": 100 * tp / (tp + fp), "Recall_decided_%": 100 * tp / (tp + fn),
         "Recall_no_abstain_%": 100 * tp / pa, "Coverage_%": 100 * (1 - (rv_pa + rv_n) / len(y)),
         "FN_no_abstain": int(fn_single), "FN_no_abstain_%_of_services": 100 * fn_single / len(y),
         "FN_with_abstain_%_of_services": 100 * fn / len(y),
         "Correct_on_decided_%": 100 * (tp + tn) / (tp + tn + fp + fn)}
    rows.append(r)

res = pd.DataFrame(rows).set_index("Model").T
pd.set_option("display.width", 200)
fmt = res.copy().astype(object)
for k in fmt.index:
    fmt.loc[k] = [f"{v:,.4f}" if k.startswith("t_") else (f"{v:,.1f}" if "%" in k else f"{int(v):,}") for v in res.loc[k]]
print(fmt.to_string())
res.to_csv("abstain_compare.csv")
print("\nwritten abstain_compare.csv (aggregates only)")
