"""
pa_exp_rad.py - pa_exp_cat.py (ID columns categorical) trained and tested on ONE CPT range only (default radiology).

Everything else is unchanged: same loading, cleaning, labels (PA_LABEL_COL), split, features, early stopping.
The only change: right after loading, lines whose CPT is outside --cpt range are dropped (env PA_CPT_RANGE="70010 79999").
The drop is logged in removal_funnel.csv like every other step.
PAT_AGE in --extra-feats: age in whole years at the service date, derived from BIRTH_DATE on load (90+ grouped as 90);
the birth date itself is dropped immediately and never reaches the model or the outputs.

  PA_CPT_RANGE="70010 79999" PA_LABEL_COL=LABEL_V7_STRICT python pa_exp_rad.py baselines <same arguments as pa_experiments.py>
"""
import os

import pandas as pd

import pa_base_adapter as pb
import pa_exp_cat  # noqa: F401  (applies the categorical patch)
import pa_experiments as pe

LO, HI = (int(v) for v in os.environ.get("PA_CPT_RANGE", "70010 79999").split())
_load = pb.load


AGE = "PAT_AGE"          # derived feature: age in whole years at the service date, from BIRTH_DATE (date dropped at once)


def load(*args, **kwargs):
    args = list(args)
    cols = args[1] if len(args) > 1 else kwargs.get("cols")
    want_age = cols is not None and AGE in cols
    if want_age:                                         # PAT_AGE is not a column: read BIRTH_DATE instead
        cols = [("BIRTH_DATE" if c == AGE else c) for c in cols]
        if len(args) > 1:
            args[1] = cols
        else:
            kwargs["cols"] = cols
    d = _load(*args, **kwargs)
    if want_age:
        dob = pd.to_datetime(d["BIRTH_DATE"], errors="coerce")
        dos = pd.to_datetime(d[pb.DATE], errors="coerce")
        age = (dos.dt.year - dob.dt.year) - ((dos.dt.month * 100 + dos.dt.day) < (dob.dt.month * 100 + dob.dt.day)).astype(int)
        d[AGE] = age.where(age.between(0, 120)).clip(upper=90)          # 90+ grouped, as in HIPAA safe harbor
        d = d.drop(columns=["BIRTH_DATE"])
        print(f"  {AGE}: derived for {d[AGE].notna().mean():.1%} of lines (median {d[AGE].median():.0f}); BIRTH_DATE dropped")
    c = d[pb.CPT].astype(str).str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
    n = pd.to_numeric(c.where(c.str.fullmatch(r"\d{5}")), errors="coerce")
    keep = n.between(LO, HI).values
    print(f"  CPT range {LO}-{HI}: keeping {keep.sum():,} of {len(d):,} lines ({keep.mean():.1%})")
    d = d[keep].reset_index(drop=True)
    if hasattr(pb, "log_step"):
        pb.log_step("all", f"4b. CPT outside {LO}-{HI} dropped (single-family model)", d)
    return d


pb.load = load

if __name__ == "__main__":
    pe.main()


# A. Raghu's list only: 5 base + diagnosis, specialty, NPI, product, quantity, age
CORE_FEATS="Primary_DX SPECIALTY SERVICEPROVIDERNPI PRODUCT_NAME QUANTITY PAT_AGE" RUN_TAG=api LABELS=LABEL_V6_PAX \
  nohup bash run_rad.sh > run_rad_api.log 2>&1 &

# B. our core minus department and visit type (the two fields not on his list)
CORE_FEATS="Primary_DX SPECIALTY SERVICEPROVIDERNPI" RUN_TAG=nodept LABELS=LABEL_V6_PAX \
  nohup bash run_rad.sh > run_rad_nodept.log 2>&1 &


  python rad_score.py rad_v6pax=exp_rad_v6_pax_s42 rad_api=exp_rad_v6_pax_api_s42 rad_nodept=exp_rad_v6_pax_nodept_s42 --out rad_scores_api.csv
