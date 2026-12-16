"""family_rule_check.py - before any retraining: where does the modality rule (rad_family_v2) disagree with the
teammate's mapper, and does any of it touch the training data? Code lists and counts only - no claim fields.

Checks
  1. every code we know of - from training history (all years), the audit CSV and the UHC list - his family vs the
     rule family; every DISAGREEMENT is listed for a coder to confirm
  2. radiology codes (70010-79999) the range table does not cover (table needs completing)
  3. retrain needed?  = do changed codes have lines in the training history (their family history would change)
  4. the UHC 65 unknown codes: family before vs after

Run from the work folder (bo_plus_work), next to rad_family_v2.py:
  python -u family_rule_check.py \
      --bo-code /home/sagemaker-user/user-default-efs/smukesh/repos/PriorAuth_AI/roughwork/smukesh/final \
      --history ../exp_rad_v7_strict_api_bo2_s42/backoff/training_history.parquet \
      --uhc ../pa_model_bo_v1/uhc_unknown_cpt_scores.csv
Writes family_rule_check.csv.
"""
import argparse
import os
import sys

import pandas as pd

import rad_family_v2 as rf

pd.set_option("display.width", 200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bo-code", required=True)
    ap.add_argument("--history", required=True, help="training_history.parquet of the demo back-off run")
    ap.add_argument("--uhc", help="uhc_unknown_cpt_scores.csv (column cpt)")
    ap.add_argument("--extra", nargs="*", default=[], help="more CSVs with a cpt column (e.g. family_cpt_detail.csv)")
    ap.add_argument("--out", default="family_rule_check.csv")
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.bo_code))
    from shared_code import add_features as af              # NOT patched: we want his original family here
    if getattr(af.cpt_family, "_rad_v2", False):
        raise SystemExit("add_features is already patched - run this in a fresh process")

    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(a.history).schema_arrow.names)
    h = pd.read_parquet(a.history, columns=[c for c in ("cpt", "pa_label") if c in have])
    h["cpt"] = h["cpt"].astype(str).str.strip().str.upper()
    train = h.groupby("cpt").size().rename("training_lines")
    if "pa_label" in h:
        train = pd.concat([train, h.groupby("cpt").pa_label.mean().rename("training_pa_rate")], axis=1)

    codes = set(train.index)
    uhc = None
    if a.uhc:
        uhc = pd.read_csv(a.uhc, dtype={"cpt": str})
        codes |= set(uhc.cpt.astype(str).str.strip().str.upper())
    for f in a.extra:
        codes |= set(pd.read_csv(f, dtype={"cpt": str}).cpt.astype(str).str.strip().str.upper())

    t = pd.DataFrame({"cpt": sorted(codes)})
    t["his_family"] = [af.cpt_family(af.clean_cpt(c)) for c in t.cpt]
    mw = [rf.modality(c) for c in t.cpt]
    t["modality"], t["what"] = [m for m, _ in mw], [w for _, w in mw]
    t["rule_family"] = [rf.family_rule(c, f) for c, f in zip(t.cpt, t.his_family)]
    t["changed"] = t.his_family != t.rule_family
    t = t.merge(train, left_on="cpt", right_index=True, how="left")
    t["training_lines"] = t.training_lines.fillna(0).astype(int)
    t["in_radiology_range"] = [rf.modality(c)[0] is not None or (rf._num(c) is not None and rf.LO <= rf._num(c) <= rf.HI)
                               for c in t.cpt]
    t["in_uhc_list"] = t.cpt.isin(set(uhc.cpt.astype(str).str.strip().str.upper())) if uhc is not None else False
    t.to_csv(a.out, index=False)

    show = ["cpt", "what", "his_family", "rule_family", "training_lines"] + (
        ["training_pa_rate"] if "training_pa_rate" in t else []) + ["in_uhc_list"]
    ch = t[t.changed].sort_values("training_lines", ascending=False)
    print(f"1. codes checked: {len(t):,}; family CHANGED by the rule: {len(ch)}  (coder to confirm each)")
    for fam, g in ch.groupby("rule_family"):
        print(f"\n   -> now {fam}: {len(g)} codes")
        print(g[show].round(3).to_string(index=False))

    nc = t[t.in_radiology_range & t.modality.isna()]
    print(f"\n2. radiology codes the range table does NOT cover: {len(nc)}")
    if len(nc):
        print(nc[["cpt", "his_family", "training_lines"]].to_string(index=False))

    lines = int(ch.training_lines.sum())
    print(f"\n3. retrain needed? changed codes with training history: {int((ch.training_lines > 0).sum())} codes, "
          f"{lines:,} training lines -> {'YES (family history changes)' if lines else 'NO (only scoring changes)'}")

    if uhc is not None:
        u = t[t.in_uhc_list]
        print(f"\n4. UHC list ({len(u)} codes): family before -> after")
        print(pd.crosstab(u.his_family, u.rule_family, margins=True).to_string())
    print(f"\nwritten {a.out} (code lists and counts only)")


if __name__ == "__main__":
    main()
