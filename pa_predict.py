"""
pa_predict.py - score ONE radiology service (or a batch) with the frozen PoC model, the way the model was trained.

Model   : final_poc_v1_v7strict_20261130/run/models/lgb_ctx_full.txt (+ lgb_ctx_full_categories.json)
          LightGBM, radiology CPT 70010-79999, label V7 strict, API fields only, trained Jan 2022 - Apr 2026.
Decision: three outcomes on the model score, cut-offs chosen on May 2026 services (primary-line scoring):
          score >= T_FLAG (0.9085)  -> "PA required"      (85% of PA caught on May)
          score <  T_LOW  (0.2812)  -> "PA not required"  (97% of PA above this on May)
          otherwise                 -> "Review"
          May-Jul 2026 result with these cut-offs: precision 79.3%, 2.9% sent to review, 292 of 10,829 PA missed.

Input fields (one dict per service; names are case-insensitive; anything missing is treated as unknown):
  cpt            FINAL_CPT, 5 digits, 70010-79999                     e.g. "70553"
  modifier       FINAL_MODIFIERS, blank if none                       e.g. "26", "RT", ""
  pos            PLACE_OF_SERVICE_CODE                                e.g. "11"
  payer          payer NAME as on the claim (cleaned here)            e.g. "Anthem BCBS"
  plan           plan NAME as on the claim (cleaned here)             e.g. "Anthem BCBS Blue Access"
  primary_dx     ICD-10, dots optional                                e.g. "M54.50"
  specialty      ordering / service specialty                         e.g. "Radiology"
  provider_npi   SERVICEPROVIDERNPI                                   e.g. "1234567890"
  product        PRODUCT_NAME                                         e.g. "*Unspecified Plan"
  quantity       units                                                e.g. 1
  age            patient age in whole years (90+ -> 90)               e.g. 54
  (training column names, e.g. FINAL_CPT / PAYOR / PLAN / PAT_AGE, are accepted too)

The same cleaning as training is applied: payer / plan upper-cased, spaces squeezed, "AS OF <date>" suffix dropped,
plan key = "<PAYER> | <PLAN>"; diagnosis upper-cased without dots, DX3 = first 3 characters; every categorical value
is matched to the training vocabulary; a value the model never saw (or saw on < 20 lines) becomes missing, exactly as
in training, and is listed in "unknown_fields" so the demo can show it.

Python:
  from pa_predict import PAPredictor
  m = PAPredictor("final_poc_v1_v7strict_20261130/run/models")
  m.predict_one({"cpt": "70553", "payer": "Aetna", "plan": "Aetna Commercial", "pos": "11", "age": 54})

Command line:
  python pa_predict.py --model-dir final_poc_v1_v7strict_20261130/run/models --cpt 70553 --payer Aetna \
      --plan "Aetna Commercial" --pos 11 --age 54
  python pa_predict.py --model-dir ... --export-vocab vocab.json     # allowed values per field, for drop-downs
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
import lightgbm as lgb

T_FLAG, T_LOW = 0.9085, 0.2812
CPT_LO, CPT_HI = 70010, 79999
MODEL_NAME = "lgb_ctx_full"
MISSING = "__MISSING__"

# input name (lower-case) -> training column
ALIASES = {
    "cpt": "FINAL_CPT", "final_cpt": "FINAL_CPT",
    "modifier": "FINAL_MODIFIERS", "modifiers": "FINAL_MODIFIERS", "final_modifiers": "FINAL_MODIFIERS",
    "pos": "PLACE_OF_SERVICE_CODE", "place_of_service": "PLACE_OF_SERVICE_CODE", "place_of_service_code": "PLACE_OF_SERVICE_CODE",
    "payer": "PAYOR", "payor": "PAYOR", "plan": "PLAN",
    "payor_clean": "PAYOR_CLEAN", "payor_plan_clean": "PAYOR_PLAN_CLEAN",
    "primary_dx": "Primary_DX", "dx": "Primary_DX", "diagnosis": "Primary_DX",
    "specialty": "SPECIALTY", "provider_npi": "SERVICEPROVIDERNPI", "npi": "SERVICEPROVIDERNPI",
    "serviceprovidernpi": "SERVICEPROVIDERNPI", "product": "PRODUCT_NAME", "product_name": "PRODUCT_NAME",
    "quantity": "QUANTITY", "units": "QUANTITY", "age": "PAT_AGE", "pat_age": "PAT_AGE",
}


def clean_name(v):
    """same as pa_base_adapter.clean_names"""
    s = str(v).upper()
    s = re.sub(r"\bAS OF\b.*$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def norm(v):
    """key used to match an input value to a training category"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return MISSING
    s = str(v).strip().upper()
    if s in ("", "NAN", "NONE", "NULL", "<NA>", "NAT"):
        return MISSING
    return re.sub(r"^(-?\d+)\.0+$", r"\1", s)


class PAPredictor:
    def __init__(self, model_dir, model_name=MODEL_NAME, t_flag=T_FLAG, t_low=T_LOW):
        self.booster = lgb.Booster(model_file=os.path.join(model_dir, f"{model_name}.txt"))
        self.cats = json.load(open(os.path.join(model_dir, f"{model_name}_categories.json")))
        self.cats.pop("__te__", None)
        self.feats = self.booster.feature_name()
        self.t_flag, self.t_low = t_flag, t_low
        # normalised value -> exact training category string, per categorical feature;
        # a blank in training was stored as text ("nan" / "None"): MISSING_AS gives the category a blank maps to
        self.lookup = {c: {norm(v): v for v in vals if norm(v) != MISSING} for c, vals in self.cats.items()}
        # "<NA>" first: pandas "string" columns store a blank as the text "<NA>" (place of service, product name)
        self.missing_as = {c: next((v for pref in ("<NA>", "nan", "NAN", "None", "NONE") for v in vals if v == pref), None)
                           for c, vals in self.cats.items()}
        self.exact = {c: set(vals) for c, vals in self.cats.items()}

    # ------------------------------------------------------------ inputs -> model frame
    def _row(self, rec):
        r = {ALIASES.get(k.lower(), k): v for k, v in rec.items()}
        def text(v):                                    # what pandas astype(str) gave in training
            return "None" if v is None else ("nan" if isinstance(v, float) and np.isnan(v) else str(v))
        if "PAYOR_CLEAN" not in r and "PAYOR" in r:
            r["PAYOR_CLEAN"] = clean_name(text(r["PAYOR"]))
        if "PAYOR_PLAN_CLEAN" not in r and "PAYOR_CLEAN" in r and "PLAN" in r:
            r["PAYOR_PLAN_CLEAN"] = r["PAYOR_CLEAN"] + " | " + clean_name(text(r["PLAN"]))
        if "Primary_DX" in r and norm(r["Primary_DX"]) != MISSING:
            dx = str(r["Primary_DX"]).upper().replace(".", "").strip()
            r["Primary_DX"] = dx
            r["DX3"] = dx[:3]
        return r

    def frame(self, records):
        rows = [self._row(r) for r in records]
        for r, raw in zip(rows, records):            # guard: a record with no field the model uses is a mistake
            if not any(f in r for f in self.feats):
                raise ValueError(f"no recognised input field in {list(raw)[:8]}; expected e.g. cpt, payer, plan, pos, age")
        X = pd.DataFrame(index=range(len(rows)))
        unknown = [[] for _ in rows]
        for f in self.feats:
            if f in self.cats:
                vals = []
                for i, r in enumerate(rows):
                    v = r.get(f)
                    raw = "None" if v is None else ("nan" if isinstance(v, float) and np.isnan(v) else str(v))
                    if v is pd.NA:
                        raw = "<NA>"
                    k = norm(v)
                    if raw in self.exact[f]:                    # exactly the text training saw (incl. "" / "nan")
                        hit = raw
                    else:
                        hit = self.missing_as[f] if k == MISSING else self.lookup[f].get(k)
                    if hit is None and k != MISSING:
                        unknown[i].append(f)
                    vals.append(hit)
                X[f] = pd.Categorical(vals, categories=self.cats[f])
            else:
                X[f] = pd.to_numeric(pd.Series([r.get(f) for r in rows]), errors="coerce")
                if f == "PAT_AGE":
                    X[f] = X[f].where(X[f].between(0, 120)).clip(upper=90)
        return X, rows, unknown

    # ------------------------------------------------------------ predictions
    def decide(self, p):
        return np.where(p >= self.t_flag, "PA required", np.where(p < self.t_low, "PA not required", "Review"))

    def predict(self, records):
        X, rows, unknown = self.frame(records)
        p = self.booster.predict(X)
        out = []
        for i, r in enumerate(rows):
            cpt = norm(r.get("FINAL_CPT"))
            in_scope = bool(re.fullmatch(r"\d{5}", cpt)) and CPT_LO <= int(cpt) <= CPT_HI
            out.append({"score": float(p[i]), "decision": str(self.decide(p[i:i + 1])[0]),
                        "in_scope": in_scope, "unknown_fields": unknown[i],
                        "t_flag": self.t_flag, "t_low": self.t_low})
        return out

    def predict_one(self, record):
        return self.predict([record])[0]

    # ------------------------------------------------------------ drop-down values
    def vocab(self):
        v = {f: [x for x in self.cats[f] if norm(x) != MISSING] for f in self.cats}
        plans = {}
        for k in self.cats.get("PAYOR_PLAN_CLEAN", []):
            if " | " in k:
                payer, plan = k.split(" | ", 1)
                plans.setdefault(payer, []).append(plan)
        v["plans_by_payer"] = plans
        v["numeric"] = [f for f in self.feats if f not in self.cats]
        v["thresholds"] = {"t_flag": self.t_flag, "t_low": self.t_low}
        return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="final_poc_v1_v7strict_20261130/run/models")
    ap.add_argument("--export-vocab")
    ap.add_argument("--json", help="file with one record or a list of records")
    for k in ("cpt", "modifier", "pos", "payer", "plan", "primary_dx", "specialty", "provider_npi", "product",
              "quantity", "age"):
        ap.add_argument(f"--{k.replace('_', '-')}", dest=k)
    a = ap.parse_args()
    m = PAPredictor(a.model_dir)
    if a.export_vocab:
        json.dump(m.vocab(), open(a.export_vocab, "w"), indent=1)
        print(f"vocabulary -> {a.export_vocab}  (features: {m.feats})")
        return
    if a.json:
        recs = json.load(open(a.json))
        recs = recs if isinstance(recs, list) else [recs]
        recs = [r["input"] if isinstance(r, dict) and isinstance(r.get("input"), dict) else r for r in recs]  # demo_cases.json
    else:
        recs = [{k: v for k, v in vars(a).items() if k not in ("model_dir", "export_vocab", "json") and v is not None}]
    for r, o in zip(recs, m.predict(recs)):
        print(json.dumps({"input": r, **o}, indent=1, default=str))


if __name__ == "__main__":
    main()
