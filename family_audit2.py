"""family_audit.py - would a more granular radiology CPT family help unknown CPTs? Checked on the data, no retraining.

The back-off model falls back to the CPT FAMILY when it has no history for an exact CPT. Today (teammate's
add_features.cpt_family) radiology has only two families: RADIOLOGY_ADVANCED_IMAGING (MRI/CT/PET/nuclear ranges)
and RADIOLOGY_OTHER (everything else). This script compares that with finer options:

  current      teammate's cpt_family (imported from bo_code/shared_code/add_features.py - unchanged)
  current_plus current + EXTRA_ADVANCED codes moved to RADIOLOGY_ADVANCED_IMAGING (targeted fix, still 2 families)
  prefix3      first 3 digits of the CPT (simple baseline)
  modality     CT / MRI / PET / NUC / US / XRAY / FLUORO / MAMMO / DEXA / IR / RADONC / UNLISTED ...
  mod_region   modality x body region (MRI_SPINE, CT_ABD, US_OB, ...)        <- the proposed granular family
  (modality / mod_region come from DRAFT_RANGES below: a draft from the CPT radiology section layout, to be
   reviewed by a coder / clinician - or replaced with CMS RBCS families via --rbcs)

Test = leave-one-CPT-out: for every radiology CPT, pretend it is unknown and predict its PA rate from the OTHER
CPTs in its family (and family x payer). A good family predicts an unseen code's PA rate well.
Family rates are smoothed toward the parent level (--smooth 20, like the back-off; mod_region -> modality).
  mae_cpt        volume-weighted |true CPT PA rate - family rate without that CPT|
  mae_joint      same per CPT x payer cell, from family x payer without that CPT
  mae_pa_heavy   mae_cpt over CPTs with PA rate >= 20% only (the codes a family must not hide)
  pa_lines_low   PA lines in CPTs whose leave-out family rate is < --low (default 2%): PA the family would hide
  fallback_cpts  CPTs whose family has < --min lines once the CPT is removed (mod_region -> modality, others -> radiology)

Aggregates only: CPT codes, payer names, counts and rates. No CSN, patient or claim IDs.

Run from pa_model_bo_v1 (or any clone that has bo_code/):
  PYTHONPATH=. python -u tools/family_audit.py                     # Jan 2024 - Apr 2026 (training period)
  PYTHONPATH=. python -u tools/family_audit.py --years 2025,2026   # quicker
  PYTHONPATH=. python -u tools/family_audit.py --rbcs rbcs.csv      # + CMS RBCS family as a 5th scheme
Writes family_compare.csv, family_summary.csv, family_cpt_detail.csv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

DATA = ("s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/"
        "ai_prior_auth_09282026_v3_{year}_std.parquet")

# DRAFT modality x region ranges for CPT 70010-79999 (first match wins, so specific ranges come first).
# Built from the CPT radiology section layout; REVIEW before using it for training.
DRAFT_RANGES = [
    # unlisted / special
    (76496, 76499, "UNLISTED", "UNLISTED"), (76999, 76999, "UNLISTED", "UNLISTED"), (78099, 78099, "UNLISTED", "UNLISTED"),
    (78199, 78199, "UNLISTED", "UNLISTED"), (78299, 78299, "UNLISTED", "UNLISTED"), (78399, 78399, "UNLISTED", "UNLISTED"),
    (78499, 78499, "UNLISTED", "UNLISTED"), (78599, 78599, "UNLISTED", "UNLISTED"), (78699, 78699, "UNLISTED", "UNLISTED"),
    (78799, 78799, "UNLISTED", "UNLISTED"), (78999, 78999, "UNLISTED", "UNLISTED"), (79999, 79999, "UNLISTED", "UNLISTED"),
    # head & neck
    (70450, 70498, "CT", "HEAD_NECK"), (70540, 70559, "MRI", "HEAD_NECK"), (70010, 70390, "XRAY", "HEAD_NECK"),
    # chest
    (71250, 71275, "CT", "CHEST"), (71550, 71555, "MRI", "CHEST"), (71045, 71130, "XRAY", "CHEST"),
    # spine & pelvis
    (72125, 72133, "CT", "SPINE"), (72141, 72159, "MRI", "SPINE"), (72191, 72194, "CT", "PELVIS"),
    (72195, 72198, "MRI", "PELVIS"), (72240, 72295, "FLUORO", "SPINE"), (72020, 72220, "XRAY", "SPINE_PELVIS"),
    # extremities
    (73200, 73206, "CT", "UPPER_EXT"), (73218, 73225, "MRI", "UPPER_EXT"), (73000, 73140, "XRAY", "UPPER_EXT"),
    (73700, 73706, "CT", "LOWER_EXT"), (73718, 73725, "MRI", "LOWER_EXT"), (73501, 73660, "XRAY", "LOWER_EXT"),
    # abdomen / GI / GU
    (74150, 74178, "CT", "ABDOMEN"), (74181, 74185, "MRI", "ABDOMEN"), (74261, 74263, "CT", "COLON"),
    (74712, 74713, "MRI", "FETAL"), (74018, 74022, "XRAY", "ABDOMEN"), (74210, 74363, "FLUORO", "GI"),
    (74400, 74485, "FLUORO", "GU"), (74710, 74775, "FLUORO", "GYN"),
    # heart, vessels
    (75557, 75565, "MRI", "HEART"), (75571, 75574, "CT", "HEART"), (75580, 75580, "CT", "HEART"), (75635, 75635, "CT", "VASCULAR"),
    (75600, 75989, "IR", "VASCULAR"),
    # other diagnostic radiology
    (76376, 76377, "POSTPROC", "3D"), (76380, 76380, "CT", "OTHER"), (76390, 76391, "MRI", "OTHER"),
    (76000, 76499, "FLUORO", "OTHER"),
    # ultrasound
    (76506, 76536, "US", "HEAD_NECK"), (76641, 76642, "US", "BREAST"), (76604, 76640, "US", "CHEST"),
    (76700, 76776, "US", "ABDOMEN"), (76800, 76800, "US", "SPINE"), (76801, 76828, "US", "OB"),
    (76830, 76857, "US", "PELVIS"), (76870, 76873, "US", "GENITAL"), (76881, 76886, "US", "EXTREMITY"),
    (76930, 76970, "US", "GUIDANCE"), (76975, 76998, "US", "OTHER"),
    # guidance, breast, bone
    (77001, 77003, "FLUORO", "GUIDANCE"), (77011, 77014, "CT", "GUIDANCE"), (77021, 77022, "MRI", "GUIDANCE"),
    (77046, 77049, "MRI", "BREAST"), (77053, 77067, "MAMMO", "BREAST"), (77078, 77078, "CT", "BONE_DENSITY"),
    (77080, 77086, "DEXA", "BONE_DENSITY"), (77071, 77077, "XRAY", "BONE"), (77001, 77099, "OTHER", "OTHER"),
    # radiation oncology
    (77261, 77799, "RADONC", "RADONC"),
    # nuclear medicine: PET first, then nuclear by system, then therapy
    (78429, 78434, "PET", "HEART"), (78459, 78459, "PET", "HEART"), (78491, 78492, "PET", "HEART"),
    (78608, 78609, "PET", "BRAIN"), (78811, 78816, "PET", "TUMOR"), (78451, 78454, "NUC", "HEART_SPECT"),
    (78414, 78499, "NUC", "HEART"), (78012, 78099, "NUC", "ENDOCRINE"), (78102, 78199, "NUC", "BLOOD"),
    (78201, 78299, "NUC", "GI"), (78300, 78399, "NUC", "BONE"), (78579, 78599, "NUC", "LUNG"),
    (78600, 78699, "NUC", "BRAIN"), (78700, 78799, "NUC", "GU"), (78800, 78999, "NUC", "OTHER"),
    (79005, 79999, "NUC_THERAPY", "THERAPY"),
]


# targeted amendment to the CURRENT scheme: CT/MR-based codes the teammate's ranges leave in RADIOLOGY_OTHER
# (found by the leave-one-CPT-out audit: high PA rate, hidden by the RADIOLOGY_OTHER fallback). Verify each code.
EXTRA_ADVANCED = [(75580, 75580),   # coronary FFR from CT angiography data (CT heart)
                  (76376, 76377),   # 3D rendering of CT / MR / US images
                  (74261, 74263),   # CT colonography
                  (77011, 77014),   # CT guidance
                  (77021, 77022)]   # MR guidance


def current_plus(fam, cpt):
    if fam == "RADIOLOGY_OTHER" and cpt.isdigit() and any(lo <= int(cpt) <= hi for lo, hi in EXTRA_ADVANCED):
        return "RADIOLOGY_ADVANCED_IMAGING"
    return fam


def draft_family(cpt):
    """CPT -> (modality, modality_region) from DRAFT_RANGES; non-numeric / out of range -> RAD_UNMAPPED"""
    if not (isinstance(cpt, str) and cpt.isdigit() and len(cpt) == 5):
        return "RAD_UNMAPPED", "RAD_UNMAPPED"
    c = int(cpt)
    for lo, hi, mod, reg in DRAFT_RANGES:
        if lo <= c <= hi:
            return mod, f"{mod}_{reg}"
    return "RAD_UNMAPPED", "RAD_UNMAPPED"


def load(a):
    cols = [a.cpt_col, a.payer_col, a.label_col, a.date_col]
    frames = []
    for y in a.years.split(","):
        uri = a.data.format(year=y)
        fs, path = pafs.FileSystem.from_uri(uri)
        t = pq.read_table(path, filesystem=fs, columns=cols)
        cpt = pc.utf8_trim_whitespace(pc.cast(t[a.cpt_col], "string"))
        lab = pc.utf8_upper(pc.cast(t[a.label_col], "string"))
        keep = pc.and_(pc.is_in(lab, value_set=__import__("pyarrow").array(["TRUE", "FALSE"])),
                       pc.and_(pc.greater_equal(cpt, "70010"), pc.less_equal(cpt, "79999")))
        t = t.filter(keep)
        d = t.to_pandas()
        print(f"  {y}: {len(d):,} radiology lines with a TRUE/FALSE label", flush=True)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["date"] = pd.to_datetime(d[a.date_col], errors="coerce")
    d = d[(d.date >= a.start) & (d.date <= a.end)]
    d["cpt"] = d[a.cpt_col].astype(str).str.strip().str.upper()
    d["payer"] = d[a.payer_col].astype(str).str.strip().str.upper().replace({"": "MISSING", "NAN": "MISSING", "NONE": "MISSING"})
    d["y"] = (d[a.label_col].astype(str).str.upper() == "TRUE").astype(int)
    return d[["cpt", "payer", "y"]]


def loo(cell, fam_col, key_cols, min_n, overall, k=0.0):
    """leave-one-CPT-out family rate for every row of cell (one row per cpt [x payer]);
    overall = fallback when the family is too small without the CPT (a number, or an array = parent level)"""
    g = cell.groupby([fam_col] + key_cols[1:], observed=True)[["n", "pa"]].transform("sum")
    rest_n, rest_pa = g.n - cell.n, g.pa - cell.pa
    ok = rest_n >= min_n
    parent = np.broadcast_to(np.asarray(overall, dtype=float), (len(cell),))
    smoothed = (rest_pa + k * parent) / (rest_n + k).where(ok | (k > 0), 1)   # shrink toward parent, like the back-off
    pred = np.where(ok, smoothed, parent)
    return pred, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--years", default="2024,2025,2026")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-04-30", help="last service date (training period end)")
    ap.add_argument("--bo-code", default="bo_code")
    ap.add_argument("--rbcs", help="optional CSV with columns cpt,rbcs_family (e.g. built from the CMS RBCS file)")
    ap.add_argument("--min", type=int, default=20, help="lines a family needs (without the CPT) to be usable")
    ap.add_argument("--smooth", type=float, default=20.0, help="shrink family rate toward its parent (0 = off)")
    ap.add_argument("--low", type=float, default=0.02, help="family rate below this would look 'not required'")
    ap.add_argument("--cpt-col", default="FINAL_CPT")
    ap.add_argument("--payer-col", default="PAYOR")
    ap.add_argument("--label-col", default="LABEL_V7_STRICT")
    ap.add_argument("--date-col", default="SERVICEDATE")
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.bo_code))
    from shared_code import add_features as af          # teammate's code, read only

    print("loading ...", flush=True)
    d = load(a)
    overall = d.y.mean()
    print(f"radiology lines {len(d):,}, PA rate {overall:.4f}, distinct CPTs {d.cpt.nunique():,}\n", flush=True)

    cpts = pd.DataFrame({"cpt": sorted(d.cpt.unique())})
    cpts["current"] = [af.cpt_family(af.clean_cpt(c)) for c in cpts.cpt]
    cpts["current_plus"] = [current_plus(f, c) for f, c in zip(cpts.current, cpts.cpt)]
    cpts["prefix3"] = cpts.cpt.str[:3]
    fam = [draft_family(c) for c in cpts.cpt]
    cpts["modality"], cpts["mod_region"] = [f[0] for f in fam], [f[1] for f in fam]
    schemes = ["current", "current_plus", "prefix3", "modality", "mod_region"]
    if a.rbcs:
        r = pd.read_csv(a.rbcs, dtype=str)
        cpts = cpts.merge(r[["cpt", "rbcs_family"]].drop_duplicates("cpt"), on="cpt", how="left")
        cpts["rbcs"] = cpts.rbcs_family.fillna("RBCS_UNMAPPED")
        schemes.append("rbcs")

    by_cpt = d.groupby("cpt").y.agg(n="size", pa="sum").reset_index().merge(cpts, on="cpt")
    by_cell = d.groupby(["cpt", "payer"]).y.agg(n="size", pa="sum").reset_index().merge(cpts, on="cpt")
    by_cpt["rate"] = by_cpt.pa / by_cpt.n
    by_cell["rate"] = by_cell.pa / by_cell.n

    rows, summ, parent1, parent2 = [], [], {}, {}
    for s in schemes:          # mod_region falls back to modality (like the back-off chain), others to radiology overall
        f1 = parent1.get("modality", overall) if s == "mod_region" else overall
        f2 = parent2.get("modality", overall) if s == "mod_region" else overall
        p1, ok1 = loo(by_cpt, s, ["cpt"], a.min, f1, a.smooth)
        p2, _ = loo(by_cell, s, ["cpt", "payer"], a.min, f2, a.smooth)
        parent1[s], parent2[s] = p1, p2
        by_cpt[f"loo_{s}"] = p1
        low = p1 < a.low
        heavy = (by_cpt.rate >= 0.2).values      # codes where PA is common: the ones we must not hide
        rows.append({"scheme": s, "families": by_cpt[s].nunique(),
                     "mae_cpt": float(np.average(np.abs(by_cpt.rate - p1), weights=by_cpt.n)),
                     "mae_joint": float(np.average(np.abs(by_cell.rate - p2), weights=by_cell.n)),
                     "mae_pa_heavy": float(np.average(np.abs(by_cpt.rate - p1)[heavy], weights=by_cpt.n[heavy])),
                     "pa_lines_low": int(by_cpt.pa[low].sum()),
                     "pa_lines_low_%": 100 * by_cpt.pa[low].sum() / by_cpt.pa.sum(),
                     "fallback_cpts": int((~ok1).sum())})
        f = by_cpt.groupby(s).apply(lambda g: pd.Series({
            "cpts": len(g), "lines": g.n.sum(), "pa_rate": g.pa.sum() / g.n.sum(),
            "cpt_rate_spread": float(np.sqrt(np.average((g.rate - g.pa.sum() / g.n.sum()) ** 2, weights=g.n))),
            "cpt_rate_min": g.rate.min(), "cpt_rate_max": g.rate.max()}), include_groups=False).reset_index()
        f.insert(0, "scheme", s)
        summ.append(f.rename(columns={s: "family"}))

    res = pd.DataFrame(rows).set_index("scheme")
    pd.set_option("display.width", 200)
    print("LEAVE-ONE-CPT-OUT: how well does the family predict an unseen CPT's PA rate? (lower = better)")
    print(res.round({"mae_cpt": 4, "mae_joint": 4, "pa_lines_low_%": 1}).to_string())
    summary = pd.concat(summ, ignore_index=True)
    print("\nproposed families (mod_region), largest first:")
    print(summary[summary.scheme == "mod_region"].sort_values("lines", ascending=False)
          .round(4).head(40).to_string(index=False))
    um = by_cpt[by_cpt.mod_region == "RAD_UNMAPPED"].sort_values("n", ascending=False)
    if len(um):
        print(f"\nCPTs not covered by DRAFT_RANGES: {len(um)} codes, {um.n.sum():,} lines - add them to the table:")
        print(um[["cpt", "n", "rate", "current"]].head(30).round(4).to_string(index=False))
    res.to_csv("family_compare.csv")
    summary.to_csv("family_summary.csv", index=False)
    by_cpt.drop(columns=["pa"]).to_csv("family_cpt_detail.csv", index=False)
    print("\nwritten family_compare.csv, family_summary.csv, family_cpt_detail.csv (aggregates only)")


if __name__ == "__main__":
    main()
