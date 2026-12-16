"""uhc_unknown_test.py - the unknown-CPT test: score every code on a published PA list under ONE fixed request
context, with the demo back-off model and with the retrained modality-rule model, and compare decisions.

Each model is scored with ITS OWN families and ITS OWN May-1 snapshot (the one saved by its training run), and
with its OWN cut-offs, recomputed here the deck's way (services, primary line, May 2026: 85% / 97% recall).
The demo model must reproduce 0.7026 / 0.1606 - printed as a check.

The codes come from the file you pass (e.g. uhc_unknown_cpt_scores.csv); the list is used ONLY as a test, never as
a model input. Output: code-level scores and decisions only (no claim data).

Run from bo_plus_work (needs rad_family_v2.py here and the self-contained package for the predictor code):
  python -u uhc_unknown_test.py \
      --bo-code /home/sagemaker-user/user-default-efs/smukesh/repos/PriorAuth_AI/roughwork/smukesh/final \
      --codes ../pa_model_bo_v1/uhc_unknown_cpt_scores.csv
Options: --demo-run / --new-run (run folders), --pkg (folder with pa_predict.py + pa_predict_bo.py),
         --context context.json (request fields; default = the UHC Commercial demo context from the report).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)

CONTEXT = {"PAYOR": "UNITED HEALTHCARE", "PLAN": "UNITED HEALTHCARE COMMERCIAL 740800",
           "PRODUCT_NAME": "*Unspecified Plan", "PLACE_OF_SERVICE_CODE": "11", "Primary_DX": "Z13.6",
           "SPECIALTY": "Radiology", "QUANTITY": 1, "PAT_AGE": 62, "FINAL_MODIFIERS": "", "SERVICEPROVIDERNPI": ""}
REFERENCE_CPT = "75571"   # a known code in the same context, so both models' baseline is visible


def cutoffs(run):
    """deck method: services (CSN+CPT, max score), primary-only test predictions, May 2026, 85% / 97% recall"""
    t = pd.read_parquet(os.path.join(run + "_primary_test", "test_preds.parquet"),
                        columns=["CSN", "SVC_DATE", "FINAL_CPT", "y", "p_lgb_ctx_full"])
    t = t[pd.to_datetime(t.SVC_DATE).dt.to_period("M") == pd.Period("2026-05")]
    s = t.groupby(["CSN", "FINAL_CPT"]).agg(y=("y", "max"), p=("p_lgb_ctx_full", "max"))
    pos = np.sort(s.p[s.y == 1].values)[::-1]
    pick = lambda r: float(pos[int(np.ceil(r * len(pos))) - 1])  # noqa: E731
    return pick(0.85), pick(0.97)


def score(P, codes, ctx):
    recs = [{**ctx, "FINAL_CPT": c} for c in codes]
    sc = np.array([r["score"] for r in P.predict(recs)], dtype=float)
    fam = P.mapped(recs).cpt_family.astype(str).values
    known = np.isin(codes, list(P.cats.get("FINAL_CPT", [])))
    return sc, fam, known


def decide(p, tf, tl):
    return np.where(p >= tf, "PA required", np.where(p < tl, "PA not required", "Review"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bo-code", required=True)
    ap.add_argument("--codes", required=True, help="CSV with a cpt column (the published list)")
    ap.add_argument("--demo-run", default="../exp_rad_v7_strict_api_bo2_s42")
    ap.add_argument("--new-run", default="../exp_rad_v7_strict_api_bo2rule_s42")
    ap.add_argument("--new-family", default="rad_family_v2")
    ap.add_argument("--pkg", default="../pa_model_bo_v1")
    ap.add_argument("--context", help="JSON file with request fields (overrides the default UHC context)")
    ap.add_argument("--out", default="uhc_unknown_test.csv")
    a = ap.parse_args()

    ctx = {**CONTEXT, **(json.load(open(a.context)) if a.context else {})}
    codes = sorted(set(pd.read_csv(a.codes, dtype={"cpt": str}).cpt.astype(str).str.strip().str.upper()))
    sys.path.insert(0, os.getcwd())
    sys.path.insert(1, os.path.abspath(a.pkg))
    sys.path.insert(2, os.path.abspath(a.bo_code))
    from pa_predict_bo import PAPredictorBO

    out = pd.DataFrame({"cpt": codes})
    print(f"{len(codes)} codes; context: {ctx}\n")
    # demo FIRST (teammate's families, unpatched), then patch and load the new model
    for name, run, fam_mod in (("demo", a.demo_run, None), ("new", a.new_run, a.new_family)):
        if fam_mod:
            __import__(fam_mod).patch(a.bo_code)
        tf, tl = cutoffs(run)
        P = PAPredictorBO(os.path.join(run, "models"), a.bo_code, lookup_dir=os.path.join(run, "backoff"),
                          snapshot="test", t_flag=tf, t_low=tl)
        sc, fam, known = score(P, codes, ctx)
        ref = score(P, [REFERENCE_CPT], ctx)[0][0]
        print(f"{name:4s}: {run}  cut-offs {tf:.4f} / {tl:.4f}  snapshot as of {P.as_of()}  "
              f"reference {REFERENCE_CPT} scores {ref:.3f}")
        out[f"{name}_family"], out[f"{name}_score"], out[f"{name}_decision"] = fam, sc.round(4), decide(sc, tf, tl)
        out[f"{name}_cpt_known"] = known

    out["changed"] = out.demo_decision != out.new_decision
    out.to_csv(a.out, index=False)
    print("\nDECISIONS (demo -> new):")
    print(pd.crosstab(out.demo_decision, out.new_decision, margins=True).to_string())
    print("\nBY FAMILY (new): codes and decisions")
    print(pd.crosstab([out.demo_family, out.new_family], out.new_decision, margins=True).to_string())
    print("\nCODES WHOSE DECISION CHANGED:")
    cols = ["cpt", "demo_family", "new_family", "demo_score", "new_score", "demo_decision", "new_decision"]
    print(out[out.changed][cols].to_string(index=False) if out.changed.any() else "  none")
    print(f"\nwritten {a.out} (code-level scores only). The list is a TEST of published requirements, not labels: "
          "plan, age, state and date conditions are not applied.")


if __name__ == "__main__":
    main()
