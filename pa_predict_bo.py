"""
pa_predict_bo.py - score radiology services with the BACK-OFF model (frozen recipe + the teammate's back-off
features), choosing which back-off snapshot ("as of" date) supplies the recent PA-rate history.

Same input fields and cleaning as pa_predict.py (the frozen package); on top of that:
  1. raw cpt / payer / plan go through the teammate's own loaders (shared_code.add_features.load_cpt,
     load_payor_plan_lob) to get cpt, cpt_family, payor, payor_family, exactly as in training;
  2. the 12 bo_* features are read from the chosen snapshot (shared_code.backoff_lookup.BackoffLookup):
     one row per cpt x payor with smoothed PA rates over the 3 / 12 months before the snapshot date
     (labels at least 30 days old); unseen combinations back off to their families.
The model never changes; only the snapshot does. That is the "adapting without retraining" demo.

Needs the RAW payer and plan names (not already-cleaned keys), because the teammate's loaders clean them.

  from pa_predict_bo import PAPredictorBO
  m = PAPredictorBO("pa_demo_adaptive/model_bo", bo_code="pa_demo_adaptive/bo_code")   # lookups in model_bo/lookups

Separate from the frozen demo package (pa_demo/): it only imports pa_demo/pa_predict.py, never changes it.
  m.snapshots                     # e.g. ['2026-05-01', '2026-06-01', '2026-07-01', '2026-08-01']
  m.set_snapshot("2026-07-01")
  m.predict_one({"cpt": "70553", "payer": "Aetna", "plan": "Aetna Commercial", "pos": "11", "age": 54})
  m.across_snapshots({...})       # score, decision and key rates for every snapshot
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("PA_DEMO_DIR", os.path.join(os.path.dirname(HERE), "pa_demo")))
from pa_predict import PAPredictor  # noqa: E402  (the frozen package's cleaning, unchanged)

# cut-offs of the back-off model, chosen on May 2026 services (primary-line scoring) like the frozen ones:
# t_flag = highest score keeping 85% of May PA flagged, t_low = keeping 97% of May PA above it
T_FLAG_BO, T_LOW_BO = 0.7026, 0.1606
KEY_RATES = ["bo_cpt_rate_3m", "bo_cpt_rate_12m", "bo_joint_rate_3m", "bo_joint_rate_12m", "bo_joint_trend"]


def _text(v):
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    return str(v)


def _get(rec, names):
    low = {k.lower(): v for k, v in rec.items()}
    for n in names:
        if n in low:
            return low[n]
    return None


class PAPredictorBO(PAPredictor):
    def __init__(self, model_dir, bo_code, lookup_dir=None, snapshot=None, t_flag=T_FLAG_BO, t_low=T_LOW_BO):
        super().__init__(model_dir, t_flag=t_flag, t_low=t_low)
        self.cats.pop("__bo__", None)                    # run metadata saved with the categories, not a feature
        sys.path.insert(0, os.path.abspath(bo_code))
        from shared_code import add_features as af
        from shared_code import backoff_lookup as bl
        self.af, self.bl = af, bl
        self.lookup_dir = lookup_dir or os.path.join(model_dir, "lookups")
        self.meta = json.load(open(os.path.join(self.lookup_dir, bl.META_FILE)))
        self.snapshots = sorted(self.meta["lookups"])
        self.bo_cols = [f for f in self.feats if f.startswith("bo_")]
        self._cache = {}
        self.set_snapshot(snapshot or self.snapshots[-1])

    # ------------------------------------------------------------ snapshots
    def set_snapshot(self, name):
        if name not in self.meta["lookups"]:
            raise ValueError(f"no snapshot {name!r}; available {self.snapshots}")
        if name not in self._cache:
            snap = pd.read_parquet(os.path.join(self.lookup_dir, self.bl.lookup_file(name)))
            self._cache[name] = self.bl.BackoffLookup(snap, self.meta, name)
        self.snapshot, self.bo_lookup = name, self._cache[name]

    def as_of(self, name=None):
        return self.meta["lookups"][name or self.snapshot].get("as_of_date", name or self.snapshot)

    # ------------------------------------------------------------ back-off features
    def mapped(self, records):
        """raw cpt / payer / plan -> the teammate's cpt, cpt_family, payor, payor_family"""
        h = pd.DataFrame({"cpt": [_text(_get(r, ("cpt", "final_cpt"))) for r in records],
                          "payor": [_text(_get(r, ("payer", "payor"))) for r in records],
                          "plan": [_text(_get(r, ("plan",))) for r in records]}, dtype=object)
        h = self.af.load_payor_plan_lob(self.af.load_cpt(h))
        return pd.DataFrame({c: h[c].astype(str).values for c in ("cpt", "cpt_family", "payor", "payor_family")})

    def bo_features(self, records, mapped=None):
        F = self.bo_lookup.features(self.mapped(records) if mapped is None else mapped)
        return pd.DataFrame({c: (F[c].values if c in F.columns else np.full(len(F), np.nan)) for c in self.bo_cols})

    def frame(self, records):
        X, rows, unknown = super().frame(records)
        F = self.bo_features(records)
        for c in self.bo_cols:
            X[c] = F[c].values
        return X, rows, unknown

    def across_snapshots(self, record):
        """score, decision and key back-off rates of one service under every snapshot"""
        keep, out = self.snapshot, []
        try:
            for s in self.snapshots:
                self.set_snapshot(s)
                X, _, unknown = self.frame([record])
                p = float(self.booster.predict(X)[0])
                out.append({"snapshot": s, "score": p, "decision": str(self.decide(np.array([p]))[0]),
                            **{k: float(X[k].iloc[0]) for k in KEY_RATES if k in X}})
        finally:
            self.set_snapshot(keep)
        return out
