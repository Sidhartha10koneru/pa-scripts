"""
registry_rows.py - model-registry rows (TP / FP / FN / TN / precision / recall) for the frozen model and the
back-off model, two ways, written as CSV (aggregates only, no CSN):

  registry_may_cutoff.csv   cut-off chosen on May 2026 (highest score with >= 85% recall on May services),
                            applied unchanged, reported on May-Jul 2026 (the deck / demo method)
  registry_85_recall.csv    cut-off at exactly 85% recall on May-Jul 2026 itself (the registry method)

Both: services (CSN + CPT), radiology, V7 strict, no review band (one cut-off).

  python registry_rows.py
"""
import numpy as np
import pandas as pd

MODELS = [("API fields V7 strict", "share/frozen_v7_api_service_scores.parquet"),
          ("API fields V7 strict + back-off", "scores/v7_api_bo_service_scores.parquet")]
SCORING = [("score_max", "Highest line"), ("score_primary", "Primary line")]


def cut_at_recall(y, p, r=0.85):
    return float(np.sort(p[y])[::-1][int(np.ceil(r * y.sum())) - 1])


def row(name, lab, t, y, p, how):
    f = p >= t
    tp, fp, fn, tn = int((f & y).sum()), int((f & ~y).sum()), int((~f & y).sum()), int((~f & ~y).sum())
    return {"Model": name, "Scoring": lab, "Cut-off method": how, "Cut-off": round(t, 4), "TP": tp, "FP": fp,
            "FN": fn, "TN": tn, "Services": len(y), "PA": int(y.sum()),
            "Precision": round(tp / (tp + fp), 4), "Recall": round(tp / y.sum(), 4)}


may, full = [], []
for name, f in MODELS:
    s = pd.read_parquet(f)
    for sc, lab in SCORING:
        y, p = s.y.values.astype(bool), s[sc].values.astype(float)
        tune = (s.set == "tune").values
        t_may = cut_at_recall(y[tune], p[tune])
        may.append(row(name, lab, t_may, y, p, "85% recall on May 2026, reported May-Jul 2026"))
        full.append(row(name, lab, cut_at_recall(y, p), y, p, "85% recall on May-Jul 2026"))

for rows, out in ((may, "registry_may_cutoff.csv"), (full, "registry_85_recall.csv")):
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    print(f"\n{out}\n{d.drop(columns='Cut-off method').to_string(index=False)}")
