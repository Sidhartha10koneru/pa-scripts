"""
pa_exp_rad_te.py - pa_exp_rad_val.py (radiology filter, PAT_AGE, categorical patch, saves val_preds) plus two
experiments aimed at the missed PA on small / renamed plans (FN analysis, Dec 2026):

1. PA_MIN_COUNT (default 20, as before): category values seen on fewer lines in training become missing.
   Lower it (e.g. 5) so small plans keep their own value instead of "missing".

2. PA_TE: history-rate features with back-off, so a rare plan still carries what is known about its payer and CPT.
   Fitted on the FIT rows of train_lgb only (never validation, never test); the fit rows themselves get
   out-of-fold values (5 folds grouped by visit) so a line never sees its own label.
     TE_CPT        PA rate of the CPT                       (prior: overall rate)
     TE_PAYER      PA rate of the payer                     (prior: overall rate)
     TE_PLAN       PA rate of the plan                      (prior: TE_PAYER of its payer)
     TE_PAYER_CPT  PA rate of payer x CPT                   (prior: TE_CPT)
     TE_PLAN_CPT   PA rate of plan x CPT                    (prior: TE_PAYER_CPT)
     N_PLAN, N_PAYER_CPT, N_PLAN_CPT   log(1 + training lines) so the model knows how much history there is
   Each rate is smoothed: (PA lines + M * prior) / (lines + M), M = PA_TE_M (default 20).
   PA_TE="all" (default when set) or a list, e.g. PA_TE="TE_PLAN TE_PAYER_CPT N_PLAN". Unset = off.
   The fitted tables are saved next to the model (PA_TE_DIR, default <out>/models/te) so test scoring can be redone.

Everything else is unchanged. Run through run_rad.sh with RAD_SCRIPT=pa_exp_rad_te.py, e.g.

  RAD_SCRIPT=pa_exp_rad_te.py PA_MIN_COUNT=5 RUN_TAG=api_mc5 CORE_FEATS="..." LABELS=LABEL_V7_STRICT bash run_rad.sh
  RAD_SCRIPT=pa_exp_rad_te.py PA_TE=all RUN_TAG=api_te CORE_FEATS="..." LABELS=LABEL_V7_STRICT bash run_rad.sh
  RAD_SCRIPT=pa_exp_rad_te.py PA_TE=all PA_MIN_COUNT=5 RUN_TAG=api_te_mc5 ... bash run_rad.sh

Compare against the frozen run with the same tools: rad_holdout.py, export_service_scores.py, teammate_check.py,
rad_fp_fn.py. Settings are recorded in split_info.json ("env": every PA_* variable).
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import pa_exp_rad_val  # noqa: F401  (radiology filter, PAT_AGE, categorical patch, val_preds)
import pa_exp_cat
import pa_base_adapter as pb
import pa_experiments as pe

MIN_COUNT = int(os.environ.get("PA_MIN_COUNT", "20"))
_te_env = os.environ.get("PA_TE", "").strip()
ALL_TE = ["TE_CPT", "TE_PAYER", "TE_PLAN", "TE_PAYER_CPT", "TE_PLAN_CPT", "N_PLAN", "N_PAYER_CPT", "N_PLAN_CPT"]
TE_FEATS = [] if not _te_env else (ALL_TE if _te_env.lower() == "all" else _te_env.split())
assert all(f in ALL_TE for f in TE_FEATS), f"PA_TE: unknown names {set(TE_FEATS) - set(ALL_TE)}"
TE_M = float(os.environ.get("PA_TE_M", "20"))
CPT, PAYER, PLAN = pb.CPT, pb.PAYOR_F, pb.PLAN_F
_TABLES = {}          # path -> fitted tables (cache)


# ---------------------------------------------------------------- 1. min_count
def fit_categories(train, cols, min_count=None):
    cols = [c for c in cols if c not in ALL_TE]
    return pa_exp_cat.fit_categories(train, cols, MIN_COUNT)


pb.fit_categories = fit_categories
pe.fit_categories = fit_categories
if MIN_COUNT != 20:
    print(f"PA_MIN_COUNT = {MIN_COUNT}: category values with fewer training lines become missing")


# ---------------------------------------------------------------- 2. back-off history rates
def _k(s):
    return s.astype(str).str.strip().str.upper()


def fit_tables(d):
    """per-level counts from training lines only"""
    y = d.y.astype(float).values
    k = pd.DataFrame({"cpt": _k(d[CPT]).values, "payer": _k(d[PAYER]).values, "plan": _k(d[PLAN]).values, "y": y})
    T = {"global": pd.DataFrame({"pa": [y.sum()], "n": [len(y)]})}
    for name, keys in {"cpt": ["cpt"], "payer": ["payer"], "plan": ["payer", "plan"],
                       "payer_cpt": ["payer", "cpt"], "plan_cpt": ["payer", "plan", "cpt"]}.items():
        T[name] = k.groupby(keys).y.agg(pa="sum", n="size").reset_index()
    return T


def encode(d, T):
    """back-off rates for any frame, from tables fitted elsewhere"""
    k = pd.DataFrame({"cpt": _k(d[CPT]).values, "payer": _k(d[PAYER]).values, "plan": _k(d[PLAN]).values})
    g = T["global"].pa.iloc[0] / max(T["global"].n.iloc[0], 1)

    def level(name, keys, prior):
        m = k[keys].merge(T[name], on=keys, how="left")
        pa, n = m.pa.fillna(0).values, m.n.fillna(0).values
        return (pa + TE_M * prior) / (n + TE_M), n

    out = pd.DataFrame(index=d.index)
    te_cpt, _ = level("cpt", ["cpt"], g)
    te_payer, _ = level("payer", ["payer"], g)
    te_plan, n_plan = level("plan", ["payer", "plan"], te_payer)
    te_pc, n_pc = level("payer_cpt", ["payer", "cpt"], te_cpt)
    te_plc, n_plc = level("plan_cpt", ["payer", "plan", "cpt"], te_pc)
    vals = {"TE_CPT": te_cpt, "TE_PAYER": te_payer, "TE_PLAN": te_plan, "TE_PAYER_CPT": te_pc,
            "TE_PLAN_CPT": te_plc, "N_PLAN": np.log1p(n_plan), "N_PAYER_CPT": np.log1p(n_pc),
            "N_PLAN_CPT": np.log1p(n_plc)}
    for f in TE_FEATS:
        out[f] = vals[f]
    return out


def oof_encode(fit, folds=5):
    """out-of-fold values for the fitting rows: each fold encoded from the other folds only"""
    out = pd.DataFrame(index=fit.index, columns=TE_FEATS, dtype=float)
    for a, b in GroupKFold(n_splits=folds).split(fit, groups=fit[pb.CSN]):
        out.iloc[b] = encode(fit.iloc[b], fit_tables(fit.iloc[a])).values
    return out


_train = pe.train_lgb
_apply = pb.apply_categories
OUT_DIR = None


def train_lgb(df, feats, rounds=2000):
    if not TE_FEATS:
        return _train(df, feats, rounds)
    tr_i, va_i = pe.val_split(df)
    fit = df.iloc[tr_i]
    T = fit_tables(fit)
    # stored on df so apply_categories finds them for the fit / validation rows; test rows are encoded from T
    oof = oof_encode(fit)
    va = encode(df.iloc[va_i], T)
    for f in TE_FEATS:
        df[f"_te_{f}"] = np.nan
        df.iloc[tr_i, df.columns.get_loc(f"_te_{f}")] = oof[f].values
        df.iloc[va_i, df.columns.get_loc(f"_te_{f}")] = va[f].values
    path = os.path.join(OUT_DIR or os.environ.get("PA_TE_DIR", "te_tables"), f"te_{len(fit)}_{abs(hash(tuple(feats))) % 10**6}")
    os.makedirs(path, exist_ok=True)
    for name, t in T.items():
        t.to_parquet(f"{path}/{name}.parquet", index=False)
    _TABLES[path] = T
    print(f"   history-rate features {TE_FEATS} (M={TE_M:g}) fitted on {len(fit):,} fit lines; "
          f"fit rows out-of-fold; tables -> {path}")
    PENDING["path"] = path
    m, cats = _train(df, feats, rounds)
    cats["__te__"] = path
    PENDING.pop("path", None)
    for f in TE_FEATS:
        df.drop(columns=f"_te_{f}", inplace=True)
    return m, cats


PENDING = {}


def apply_categories(d, cats, cols):
    X = _apply(d, cats, [c for c in cols if c not in ALL_TE])
    if not TE_FEATS:
        return X
    path = cats.get("__te__") or PENDING.get("path")
    if path is None:
        raise SystemExit("history-rate features on, but no fitted tables found")
    if all(f"_te_{f}" in d.columns for f in TE_FEATS) and d[f"_te_{TE_FEATS[0]}"].notna().all():
        for f in TE_FEATS:
            X[f] = d[f"_te_{f}"].values                    # fit rows (out-of-fold) / validation rows
    else:
        T = _TABLES.get(path) or {n: pd.read_parquet(f"{path}/{n}.parquet")
                                  for n in ["global", "cpt", "payer", "plan", "payer_cpt", "plan_cpt"]}
        _TABLES[path] = T
        E = encode(d, T)
        for f in TE_FEATS:
            X[f] = E[f].values
    return X


pe.train_lgb = train_lgb
pb.apply_categories = apply_categories
pe.apply_categories = apply_categories

if __name__ == "__main__":
    if "--out" in sys.argv:
        OUT_DIR = os.path.join(sys.argv[sys.argv.index("--out") + 1], "models", "te")
        import shutil
        code = os.path.join(sys.argv[sys.argv.index("--out") + 1], "code")
        os.makedirs(code, exist_ok=True)              # pe.main snapshots only its own file + the adapter
        for f in (__file__, pa_exp_rad_val.__file__, pa_exp_cat.__file__, sys.modules["pa_exp_rad"].__file__):
            shutil.copy(f, code)
    if TE_FEATS:
        print(f"PA_TE: {TE_FEATS}")
    pe.main()
