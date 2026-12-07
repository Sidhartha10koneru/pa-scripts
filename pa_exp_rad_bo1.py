"""
pa_exp_rad_bo.py - the frozen PoC setup (pa_exp_rad_val.py: radiology, V7 strict, API fields, same split and seed)
PLUS the teammate's backoff features, computed by HIS code (shared_code/backoff_features.py, backoff_lookup.py),
imported unchanged. Only the column mapping from our data is ours.

How the features are made (his design, no leakage):
  training rows   backoff_features.add_backoff_features: each row gets smoothed PA rates of its cpt / payor / joint
                  groups from labelled history ending delay_days (30) before its own service date, over 3 / 6 / 12
                  month windows, rows of its own visit never counted. History = our training rows only.
  test rows       backoff_lookup snapshot as of the test start (day after the last training date), one row per
                  cpt x payor, unseen combinations backing off through the families: his --single-lookup.
  Test labels are never used.

Column mapping (env, defaults in brackets):
  PA_BO_CODE          folder that contains his shared_code/ package  (required)
  PA_BO_CHAINS        "cpt joint"   (his experiment rad_single_lookup_mod_npi_cal_abstain_r97_primary_only.json)
  PA_BO_WINDOWS       "3m 12m"      (his backoff_windows; 6m is computed by his code but not used as a feature)
  PA_BO_MIN_N_DEPTH   20            (his backoff_min_n_for_depth; delay 30, smoothing 20, trend on = his defaults)
  PA_BO_FAMILIES      his (default): cpt, cpt_family, payor, payor_family made by HIS loaders
                      (shared_code.add_features.load_cpt / load_payor_plan_lob) from our raw CPT, PAYOR, PLAN
                      ours: the switches below instead
  PA_BO_PAYOR         plan: payor = PAYOR_PLAN_CLEAN, payor_family = PAYOR_CLEAN (our own payer > plan hierarchy)
                      payer: payor = PAYOR_CLEAN, payor_family = from PA_BO_PAYOR_FAMILY
  PA_BO_CPT_FAMILY    prefix3: first 3 digits of the CPT  (placeholder until his definition is plugged in)
                      or "module:function" taking the frame and returning the family Series
  PA_BO_PAYOR_FAMILY  "module:function" (only with PA_BO_PAYOR=payer)

  RAD_SCRIPT=pa_exp_rad_bo.py PA_BO_CODE=<his final/ folder> RUN_TAG=api_bo CORE_FEATS="..." \
      LABELS=LABEL_V7_STRICT bash run_rad.sh

Everything else (data, split, features, seed, evaluation outputs) is identical to the frozen run.
"""
import importlib
import json
import os
import sys

import numpy as np
import pandas as pd

import pa_exp_rad_val  # noqa: F401  (radiology filter, PAT_AGE, categorical patch, val_preds)
import pa_base_adapter as pb
import pa_experiments as pe

CODE = os.environ.get("PA_BO_CODE")
if not CODE:
    raise SystemExit("set PA_BO_CODE to the folder that contains the teammate's shared_code/ package")
sys.path.insert(0, os.path.abspath(CODE))
from shared_code import backoff_features as bf  # noqa: E402
from shared_code import backoff_lookup as bl  # noqa: E402

CHAINS = os.environ.get("PA_BO_CHAINS", "cpt joint").split()
WINDOWS = os.environ.get("PA_BO_WINDOWS", "3m 12m").split()
FAMILIES = os.environ.get("PA_BO_FAMILIES", "his")
if FAMILIES == "his":
    from shared_code import add_features as af  # noqa: E402
PAYOR_MODE = os.environ.get("PA_BO_PAYOR", "plan")
CPT_FAMILY = os.environ.get("PA_BO_CPT_FAMILY", "prefix3")
PAYOR_FAMILY = os.environ.get("PA_BO_PAYOR_FAMILY", "")
CONFIG = {**bf.DEFAULT_CONFIG, "chains": CHAINS, "min_n_depth": int(os.environ.get("PA_BO_MIN_N_DEPTH", "20"))}
LABEL = "pa_label"
OUT_DIR = None
STATE = {}               # lookup + feature list of the model being trained


def _func(spec):
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def _text(s):
    """as his read_data: text, missing stays missing"""
    return s.astype("string").astype(object).where(s.notna(), np.nan)


def mapped(d):
    """our columns -> the names his code expects"""
    m = pd.DataFrame(index=d.index)
    m["dos"] = pd.to_datetime(d[pb.DATE], errors="coerce")
    m["csn"] = d[pb.CSN].astype(str)
    if FAMILIES == "his":
        need = [c for c in (pb.CPT, pb.PAYOR_NAME, pb.PLAN_NAME) if c not in d]
        if need:
            raise SystemExit(f"PA_BO_FAMILIES=his needs raw columns {need} in the training frame")
        h = pd.DataFrame({"cpt": _text(d[pb.CPT]), "payor": _text(d[pb.PAYOR_NAME]), "plan": _text(d[pb.PLAN_NAME])},
                         index=d.index)
        h = af.load_payor_plan_lob(af.load_cpt(h))
        for c in ("cpt", "cpt_family", "payor", "payor_family"):
            m[c] = h[c].astype(str).values
    elif PAYOR_MODE == "plan":
        m["payor"], m["payor_family"] = d[pb.PLAN_F].astype(str), d[pb.PAYOR_F].astype(str)
    else:
        m["payor"] = d[pb.PAYOR_F].astype(str)
        m["payor_family"] = _func(PAYOR_FAMILY)(d) if PAYOR_FAMILY else m["payor"]
    if FAMILIES != "his":
        m["cpt"] = d[pb.CPT].astype(str).str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
        m["cpt_family"] = m["cpt"].str[:3] if CPT_FAMILY == "prefix3" else _func(CPT_FAMILY)(d)
    if "SPECIALTY" in d:
        m["specialty"] = d["SPECIALTY"].astype(str)
    if "y" in d:
        m[LABEL] = d["y"].astype(int)
    return m


_train = pe.train_lgb
_apply = pb.apply_categories


def train_lgb(df, feats, rounds=2000):
    m = mapped(df)
    hist = bf.make_history(m[m[LABEL].notna()], LABEL, chains=CHAINS)
    f = bf.add_backoff_features(m.drop(columns=[LABEL]), hist, CONFIG)
    cols = [c for c in f.columns if c.startswith("bo_")
            and (c.endswith("_trend") or any(c.endswith(f"_{w}") for w in WINDOWS))]
    for c in cols:
        df[f"_bo_{c}"] = f[c].values
    as_of = (m["dos"].max() + pd.Timedelta(days=1)).normalize()          # test start: day after training ends
    d = os.path.join(OUT_DIR or "bo_lookups", "backoff")
    os.makedirs(d, exist_ok=True)
    # labelled training history, so later snapshots (as of Jun / Jul / Aug) can be rebuilt without retraining;
    # claim-level (csn, dos, label): stays on EFS with the run
    m[["dos", "csn", "cpt", "cpt_family", "payor", "payor_family", LABEL]].to_parquet(
        os.path.join(d, "training_history.parquet"), index=False)
    meta = bl.build_and_save_lookups(d, m, CONFIG, {"test": as_of}, label_col=LABEL)
    if not meta:
        raise SystemExit("backoff lookup could not be built")
    lookup = bl.BackoffLookup(pd.read_parquet(os.path.join(d, bl.lookup_file("test"))), meta, "test")
    STATE.update(cols=cols, lookup=lookup, as_of=as_of)
    json.dump({"chains": CHAINS, "windows": WINDOWS, "families": FAMILIES, "payor_mode": PAYOR_MODE, "cpt_family": CPT_FAMILY, "payor_family": PAYOR_FAMILY,
               "config": {k: v for k, v in CONFIG.items()}, "features": cols, "test_lookup_as_of": str(as_of.date())},
              open(os.path.join(d, "bo_run.json"), "w"), indent=1, default=str)
    print(f"   families ({FAMILIES}): {m.cpt_family.nunique():,} cpt families for {m.cpt.nunique():,} CPTs; "
          f"{m.payor_family.nunique():,} payor families for {m.payor.nunique():,} payors")
    print(f"   backoff features {len(cols)} columns ({', '.join(CHAINS)}); training rows from history "
          f"({len(hist):,} labelled rows, delay {CONFIG['delay_days']}d); test lookup as of {as_of.date()} -> {d}")
    try:
        mdl, cats = _train(df, feats, rounds)
    finally:
        df.drop(columns=[f"_bo_{c}" for c in cols], inplace=True)
    cats["__bo__"] = d
    return mdl, cats


def apply_categories(d, cats, cols):
    X = _apply(d, cats, cols)
    if "cols" not in STATE:
        return X
    bo = STATE["cols"]
    if all(f"_bo_{c}" in d.columns for c in bo):                        # training / validation rows
        for c in bo:
            X[c] = d[f"_bo_{c}"].values
    else:                                                                # test rows: frozen lookup as of test start
        F = STATE["lookup"].features(mapped(d))
        missing = [c for c in bo if c not in F.columns]
        if missing:
            print(f"   note: lookup has no {missing[:4]}... (left empty)")
        for c in bo:
            X[c] = F[c].values if c in F.columns else np.nan
    return X


pe.train_lgb = train_lgb
pb.apply_categories = apply_categories
pe.apply_categories = apply_categories

if __name__ == "__main__":
    if "--out" in sys.argv:
        OUT_DIR = sys.argv[sys.argv.index("--out") + 1]
        import shutil
        code = os.path.join(OUT_DIR, "code")
        os.makedirs(code, exist_ok=True)
        for f in (__file__, pa_exp_rad_val.__file__, bf.__file__, bl.__file__):
            shutil.copy(f, code)
    print(f"PA_BO: chains {CHAINS}, windows {WINDOWS}, min_n_depth {CONFIG['min_n_depth']}, families {FAMILIES}, payor mode {PAYOR_MODE}, cpt family {CPT_FAMILY}, code {CODE}")
    pe.main()
