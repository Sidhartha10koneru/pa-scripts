"""
teammate_check.py - re-create our three-way numbers with the TEAMMATE's own functions (copied from pademo.ipynb:
threshold_curve, find_threshold, threshold_summary - logic unchanged) on our service-level score files.

Input: files from export_service_scores.py (columns: set = tune/test, y, score_max, score_primary).
Cut-offs are chosen on set == "tune" (recall_85 -> t_flag, recall_<low> -> t_low) and applied to set == "test".

  python teammate_check.py share/frozen_v7_api_service_scores.parquet share/tval_v7_api_service_scores.parquet --low 97
  python teammate_check.py share/frozen_v7_api_service_scores.parquet --low 97 --eval tune,test --out teammate_check_may_jul.json
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


# ---------------- teammate's functions (from pademo.ipynb, unchanged logic) ----------------
def threshold_curve(y, y_hat) -> pd.DataFrame:
    """Precision/recall/F1 at every candidate threshold (predict positive if score >= t)."""
    y = np.asarray(y, dtype=bool)
    p, r, t = precision_recall_curve(y, y_hat)
    p, r = p[:-1], r[:-1]                                   # align with thresholds
    f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return pd.DataFrame({"threshold": t, "precision": p, "recall": r, "f1": f1})


def find_threshold(df: pd.DataFrame, strategy: str = "f1", y_col: str = "y", score_col: str = "y_hat") -> dict:
    """strategy: "f1" | "recall_<pct>"; recall_X -> the HIGHEST threshold whose recall >= X%."""
    curve = threshold_curve(df[y_col], df[score_col])
    if strategy == "f1":
        row = curve.loc[curve["f1"].idxmax()]
    elif strategy.startswith("recall_"):
        target = float(strategy.split("_", 1)[1]) / 100
        ok = curve[curve["recall"] >= target]
        if ok.empty:
            raise ValueError(f"recall {target:.2f} not reachable")
        row = ok.loc[ok["threshold"].idxmax()]
    else:
        raise ValueError(f"unknown strategy: {strategy}")
    return {"strategy": strategy, **row.to_dict()}


def threshold_summary(df: pd.DataFrame, t_flag: float, t_low: float, y_col: str = "y", score_col: str = "y_hat") -> dict:
    assert t_low <= t_flag, "t_low must be <= t_flag"
    div = lambda a, b: float(a / b) if b else 0.0
    y = df[y_col].to_numpy(dtype=bool)
    s = df[score_col].to_numpy(dtype=float)
    req, nreq = s >= t_flag, s < t_low
    abst = ~req & ~nreq
    n, n_pos = len(y), int(y.sum())
    n_req, n_nr, n_abs = int(req.sum()), int(nreq.sum()), int(abst.sum())
    tp, fp = int((y & req).sum()), int((~y & req).sum())
    fn, tn = int((y & nreq).sum()), int((~y & nreq).sum())
    pos_abs = int((y & abst).sum())
    nd = tp + fp + fn + tn
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "t_flag": float(t_flag), "t_low": float(t_low),
        "decisions": {
            "n_rows": n, "n_required": n_req, "n_abstain": n_abs, "n_not_required": n_nr,
            "abstain_rate": div(n_abs, n), "coverage": div(nd, n),
            "precision_required": div(tp, n_req), "recall_required": div(tp, n_pos),
            "miss_rate_not_required": div(fn, n_nr), "missed_positives": fn,
            "share_positives_cleared": div(fn, n_pos), "positive_rate_abstained": div(pos_abs, n_abs),
        },
        "decided_only": {
            "n_decided": nd, "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision_required": prec, "recall_required": rec,
            "f1_required": div(2 * prec * rec, prec + rec), "specificity": div(tn, tn + fp),
            "npv_not_required": div(tn, tn + fn), "false_negative_rate": div(fn, tp + fn),
            "accuracy": div(tp + tn, nd), "base_rate_decided": div(tp + fn, nd),
        },
    }
# --------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--flag", default="85", help="recall %% for t_flag")
    ap.add_argument("--low", default="97", help="recall %% for t_low (ask the teammate: 95 or 97)")
    ap.add_argument("--eval", default="test",
                    help="sets to report on, comma-separated: test (Jun-Jul) or tune,test (May-Jul). "
                         "Cut-offs are always chosen on tune (May).")
    ap.add_argument("--out", default="teammate_check.json")
    a = ap.parse_args()
    allres, rows = {}, []
    for f in a.files:
        df = pd.read_parquet(f)
        tune, test = df[df.set == "tune"], df[df.set.isin(a.eval.split(","))]
        for sc in ["score_max", "score_primary"]:
            tf = find_threshold(tune, f"recall_{a.flag}", score_col=sc)["threshold"]
            tl = find_threshold(tune, f"recall_{a.low}", score_col=sc)["threshold"]
            res = threshold_summary(test, tf, tl, score_col=sc)
            # without abstain: one cut-off (t_flag); everything below it is cleared as not required
            yv, sv = test.y.to_numpy(dtype=bool), test[sc].to_numpy(dtype=float)
            cl = sv < tf
            res["without_abstain"] = {"n_cleared": int(cl.sum()), "pa_wrongly_cleared": int((yv & cl).sum()),
                                      "pct_of_cleared": float((yv & cl).sum() / max(cl.sum(), 1)),
                                      "precision": float((yv & ~cl).sum() / max((~cl).sum(), 1)),
                                      "recall": float((yv & ~cl).sum() / max(yv.sum(), 1)), "n_pa": int(yv.sum())}
            allres[f"{f}::{sc}"] = res
            d = res["decisions"]
            rows.append({"file": f.split("/")[-1], "scoring": sc.replace("score_", ""),
                         "tune": f"{tune.svc_month.min()}..{tune.svc_month.max()}",
                         "test": f"{test.svc_month.min()}..{test.svc_month.max()}",
                         "t_flag": round(tf, 4), "t_low": round(tl, 4), "n_rows": d["n_rows"],
                         "precision_req": round(d["precision_required"], 4), "recall_req": round(d["recall_required"], 4),
                         "abstain_rate": round(d["abstain_rate"], 4), "PA_in_abstain": round(d["positive_rate_abstained"], 4),
                         "missed": d["missed_positives"], "miss_rate_nr": round(d["miss_rate_not_required"], 5),
                         "coverage": round(d["coverage"], 4),
                         "n_abstain": d["n_abstain"], "n_pa": res["without_abstain"]["n_pa"],
                         "missed_no_abstain": res["without_abstain"]["pa_wrongly_cleared"],
                         "n_cleared_no_abstain": res["without_abstain"]["n_cleared"]})
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    json.dump(allres, open(a.out, "w"), indent=2)
    print(f"\nfull JSON (incl. decided_only) -> {a.out}")


if __name__ == "__main__":
    main()
