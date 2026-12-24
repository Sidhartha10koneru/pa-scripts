"""
build_bo_v3.py - build pa_model_bo_v3/: v2 (modality-rule CPT families) retrained so a missing product / place of
service is learned as UNKNOWN, not as "no PA" (product_fix learn, run exp_rad_v7_strict_api_bo2prodA1v_s42),
packaged NEXT TO the demo and v2 packages, with the checks that must pass. Same steps as build_bo_v2.py, plus:
     [7] missing-field check: 76497 and 75571 scored with product / place of service / both removed

NOTHING existing is changed. Reads pa_model_bo_v1/ (code), pa_model_bo_v2/ (code to copy), the v2 run folder and rad_family_v2.py;
writes only the NEW --out folder. Before/after file manifests of the demo folders are compared at the end.

Steps
  0. refuse if --out exists; take manifests of the protected folders
  1. cut-offs of the v2 model, the deck's way (services, primary line, May 2026, 85% / 97% recall)
  2. assemble --out: v1 code + bo_code + tools (copies), rad_family_v2.py, pa_predict_bo_v2.py (new),
     model_bo/ = v2 run's model + categories + cutoffs.json; app / helper imports switched to the v2 predictor
  3. family check: every 70010-79999 code in the v2 training history carries the rule family
  4. [1] run parity: the model + its saved May-1 snapshot (scored like the run) vs the run's test predictions
     [2] snapshots 2026-05-01..08-01 rebuilt with the rule families -> model_bo/lookups (+ history_all.parquet);
         rebuilt 05-01 vs saved: must be identical
  5. [3] PACKAGE parity in a fresh Python process: pa_model_bo_v2 scored through PAPredictorBOv2.predict()
         (the app path, rule applied by the package itself) vs the run's test predictions
     [4] what-if with no new claims reproduces the snapshot; output carries cpt_family / unknown_cpt
     [5] unknown-code sanity (UHC context): 76497 -> advanced family, PA required; 75571 reference
     [6] v1 package, in its own process, still uses the existing families (76497 -> not advanced)
  6. manifests after == before; BUILD_REPORT.json + README.md

Run from Global_prd_rules (about 10-20 min, mostly reading the test year from S3):
  nohup python -u bo_plus_work/build_bo_v3.py > build_bo_v3.log 2>&1 &
Defaults: --v1 pa_model_bo_v1 --run exp_rad_v7_strict_api_bo2prodA1v_s42 --rule bo_plus_work/rad_family_v2.py
          --out pa_model_bo_v3
Claim-level files (history_all.parquet: CSN, dates, labels) stay on EFS, as in v1. Temporary check files are deleted.
"""
import sys

sys.dont_write_bytecode = True      # never leave __pycache__ in any folder we only read
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.fs as pafs  # noqa: E402

DATA = "s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{year}_std.parquet"
RAW = ["FINAL_CPT", "FINAL_MODIFIERS", "PLACE_OF_SERVICE_CODE", "PAYOR", "PLAN", "Primary_DX", "SPECIALTY",
       "SERVICEPROVIDERNPI", "PRODUCT_NAME", "QUANTITY", "BIRTH_DATE", "SERVICEDATE"]
PROTECTED = ["pa_demo", "pa_demo_adaptive", "pa_model_bo_v1", "pa_model_bo_v2", "final_poc_v1_v7strict_20261130",
             "exp_rad_v7_strict_api_bo2_s42", "exp_rad_v7_strict_api_bo2_s42_primary_test",
             "exp_rad_v7_strict_api_bo2rule_s42", "exp_rad_v7_strict_api_bo2rule_s42_primary_test"]
MODEL_NAME = "lgb_ctx_full"
EXPECT_CUTS = None                   # new run: cut-offs recorded, not compared
TOL, MAX_DIFF_LINES = 1e-4, 10       # parity_diag.py (2026-12-24): 1 of 161,607 lines off by 1.6e-5, no decision change
UHC = {"PAYOR": "UNITED HEALTHCARE", "PLAN": "UNITED HEALTHCARE COMMERCIAL 740800",
       "PRODUCT_NAME": "*Unspecified Plan", "PLACE_OF_SERVICE_CODE": "11", "Primary_DX": "Z13.6",
       "SPECIALTY": "Radiology", "QUANTITY": 1, "PAT_AGE": 62, "FINAL_MODIFIERS": "", "SERVICEPROVIDERNPI": ""}
# files from v1 NOT carried into v2: rolling_refresh.py is the v1 snapshot builder (v1 cut-offs built in)
SKIP_V1 = {"rolling_refresh.py", "README.md"}
REPORT = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}}


def say(*a):
    print(*a, flush=True)


def check(name, ok, detail):
    REPORT["checks"][name] = {"ok": bool(ok), **detail}
    say(f"{'OK  ' if ok else 'FAIL'} {name}: {detail}")
    return ok


def manifest(folders):
    m = {}
    for d in folders:
        for root, _, files in os.walk(d):
            for f in files:
                p = os.path.join(root, f)
                try:
                    s = os.stat(p)
                    m[p] = (s.st_size, s.st_mtime_ns)
                except FileNotFoundError:
                    pass
    return m


def key(s):
    return s.astype(str).str.strip().str.upper().str.replace(r"^(\d+)\.0+$", r"\1", regex=True)


def cutoffs(run):
    """deck method: services (CSN+CPT, max score) of the primary-line test predictions, May 2026, 85% / 97% recall"""
    t = pd.read_parquet(os.path.join(run + "_primary_test", "test_preds.parquet"),
                        columns=["CSN", "SVC_DATE", "FINAL_CPT", "y", "p_" + MODEL_NAME])
    t = t[pd.to_datetime(t.SVC_DATE).dt.to_period("M") == pd.Period("2026-05")]
    s = t.groupby(["CSN", "FINAL_CPT"]).agg(y=("y", "max"), p=("p_" + MODEL_NAME, "max"))
    pos = np.sort(s.p[s.y == 1].values)[::-1]
    pick = lambda r: float(pos[int(np.ceil(r * len(pos))) - 1])  # noqa: E731
    return pick(0.85), pick(0.97), int(len(s)), int((s.y == 1).sum())


PREDICTOR_V2 = '''"""
pa_predict_bo_v2.py - the back-off model v3 (file and class keep the v2 names so the app needs no change): same predictor as v1 (pa_predict_bo.py, unchanged copy), with
  1. CPT families by the modality rule (rad_family_v2.py) for codes 70010-79999 - the families the v2 model was
     trained with; codes outside the range keep the existing families;
  2. its own cut-offs, read from <model_dir>/cutoffs.json (set on May 2026 like v1's);
  3. two extra output fields: cpt_family (the family whose history the service backed off to) and unknown_cpt
     (CPT not among the model's CPT values: never seen, or on fewer than 20 training lines).

  from pa_predict_bo_v2 import PAPredictorBOv2
  m = PAPredictorBOv2("model_bo", bo_code="bo_code")             # snapshots in model_bo/lookups
  m.predict_one({"cpt": "76497", "payer": "...", "plan": "...", "pos": "11", "age": 62})

The rule is applied to the back-off code loaded in THIS Python process. Do not load the v1 predictor in the same
process (run v1 and v2 apps as separate processes / ports).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rad_family_v2  # noqa: E402
from pa_predict import norm  # noqa: E402
from pa_predict_bo import PAPredictorBO, _get  # noqa: E402

MODEL_VERSION = "bo_v3_modality_families_missing_field_robust"


def read_cutoffs(model_dir):
    c = json.load(open(os.path.join(model_dir, "cutoffs.json")))
    return float(c["t_flag"]), float(c["t_low"])


_DEFAULT = os.path.join(HERE, "model_bo")
T_FLAG_BO, T_LOW_BO = read_cutoffs(_DEFAULT) if os.path.exists(os.path.join(_DEFAULT, "cutoffs.json")) else (None, None)


class PAPredictorBOv2(PAPredictorBO):
    def __init__(self, model_dir, bo_code, lookup_dir=None, snapshot=None, t_flag=None, t_low=None):
        rad_family_v2.patch(bo_code)                     # BEFORE the back-off code is used
        tf, tl = read_cutoffs(model_dir)
        super().__init__(model_dir, bo_code, lookup_dir=lookup_dir, snapshot=snapshot,
                         t_flag=tf if t_flag is None else t_flag, t_low=tl if t_low is None else t_low)
        if not getattr(self.af.cpt_family, "_rad_v2", False):
            raise RuntimeError("modality-rule families are not active - the v2 model must not score without them")
        self.known_cpts = {norm(v) for v in self.cats.get("FINAL_CPT", [])}
        self.model_version = MODEL_VERSION

    def predict(self, records):
        out = super().predict(records)
        fam = self.mapped(records)["cpt_family"].values
        for o, r, f in zip(out, records, fam):
            o.update(cpt_family=str(f), unknown_cpt=norm(_get(r, ("cpt", "final_cpt"))) not in self.known_cpts,
                     model_version=MODEL_VERSION)
        return out

    def vocab(self):
        v = super().vocab()
        v["model_version"] = MODEL_VERSION
        return v
'''

PKG_CHECK = r'''
import sys
sys.dont_write_bytecode = True
import json, os
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from pa_predict_bo_v2 import PAPredictorBOv2
chk = sys.argv[1]
d = pd.read_parquet(os.path.join(chk, "records.parquet"))
ref = d.pop("_ref").values
recs = d.to_dict("records")
m = PAPredictorBOv2("model_bo", bo_code="bo_code", snapshot="2026-05-01")
out = m.predict(recs)
p = np.array([o["score"] for o in out])
dec = lambda x: np.where(x >= m.t_flag, 2, np.where(x < m.t_low, 0, 1))
res = {"parity_max_diff": float(np.abs(p - ref).max()), "lines": len(p),
       "lines_differing_gt_1e-9": int((np.abs(p - ref) > 1e-9).sum()), "decision_changes": int((dec(p) != dec(ref)).sum()),
       "t_flag": m.t_flag, "t_low": m.t_low, "snapshots": m.snapshots,
       "fields": sorted(out[0].keys()), "unknown_cpt_lines": int(sum(o["unknown_cpt"] for o in out))}
m.load_history(os.path.join("model_bo", "lookups", "history_all.parquet"))
res["whatif_max_diff"] = float(max(m.check_whatif(recs[i], "2026-05-01") for i in (0, len(recs) // 2, len(recs) - 1)))
ctx = json.loads(sys.argv[2])
u = m.predict([{**ctx, "FINAL_CPT": c} for c in ("76497", "75571")])
res["uhc"] = {c: {k: u[i][k] for k in ("score", "decision", "cpt_family", "unknown_cpt")} for i, c in enumerate(("76497", "75571"))}
miss = {}
for tag, drop in (("product", ["PRODUCT_NAME"]), ("pos", ["PLACE_OF_SERVICE_CODE"]), ("both", ["PRODUCT_NAME", "PLACE_OF_SERVICE_CODE"])):
    v = m.predict([{**{k: (None if k in drop else x) for k, x in ctx.items()}, "FINAL_CPT": c} for c in ("76497", "75571")])
    miss[tag] = {c: {"score": v[i]["score"], "decision": v[i]["decision"]} for i, c in enumerate(("76497", "75571"))}
res["missing_fields"] = miss
json.dump(res, open(os.path.join(chk, "pkg_result.json"), "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
'''

V1_CHECK = r'''
import sys
sys.dont_write_bytecode = True
import json, os
sys.path.insert(0, os.getcwd())
from pa_predict_bo import PAPredictorBO
m = PAPredictorBO("model_bo", bo_code="bo_code")
ctx = json.loads(sys.argv[1])
r = {**ctx, "FINAL_CPT": "76497"}
o = m.predict_one(r)
print(json.dumps({"family": str(m.mapped([r]).cpt_family.iloc[0]), "score": o["score"], "decision": o["decision"],
                  "t_flag": m.t_flag, "snapshot": m.snapshot}))
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", default="pa_model_bo_v1")
    ap.add_argument("--run", default="exp_rad_v7_strict_api_bo2prodA1v_s42")
    ap.add_argument("--rule", default="bo_plus_work/rad_family_v2.py")
    ap.add_argument("--out", default="pa_model_bo_v3")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--dates", nargs="+", default=["2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01"])
    a = ap.parse_args()
    v1, run, out = os.path.abspath(a.v1), os.path.abspath(a.run), os.path.abspath(a.out)

    # ---- 0
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists - pick another --out (never overwrite)")
    for p in (v1, run, a.rule, os.path.join(run, "models", MODEL_NAME + ".txt"), os.path.join(run, "backoff"),
              run + "_primary_test"):
        if not os.path.exists(p):
            raise SystemExit(f"not found: {p}")
    if os.path.basename(run) in PROTECTED:
        raise SystemExit("--run is the demo run; v3 must come from the product_fix learn run")
    protected = [os.path.abspath(p) for p in PROTECTED if os.path.isdir(p)] + [run]
    before = manifest(protected)
    say(f"protected folders (read only, checked at the end): {len(before):,} files in {[os.path.basename(p) for p in protected]}")
    REPORT.update(v1=v1, run=run, rule=os.path.abspath(a.rule), out=out)

    # ---- 1 cut-offs
    tf, tl, n_svc, n_pa = cutoffs(run)
    check("cutoffs", EXPECT_CUTS is None or (abs(tf - EXPECT_CUTS[0]) < 1e-3 and abs(tl - EXPECT_CUTS[1]) < 1e-3),
          {"t_flag": round(tf, 4), "t_low": round(tl, 4), "expected": EXPECT_CUTS, "may_services": n_svc, "may_pa": n_pa})
    rc = os.path.join(run, "bo_plus_change.json")
    pf = json.load(open(rc)).get("patches", {}).get("product_fix", {}) if os.path.exists(rc) else {}
    check("run_is_product_fix_learn", pf.get("mode") == "learn", {"product_fix": pf})

    # ---- 2 assemble
    os.makedirs(os.path.join(out, "model_bo", "lookups"))
    for f in sorted(os.listdir(v1)):
        s = os.path.join(v1, f)
        if f in SKIP_V1 or f.startswith(".") or f == "__pycache__" or f == "model_bo":
            continue
        if os.path.isdir(s):
            shutil.copytree(s, os.path.join(out, f), ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(s, os.path.join(out, f))
    shutil.copy2(a.rule, os.path.join(out, "rad_family_v2.py"))
    shutil.copy2(os.path.abspath(__file__), os.path.join(out, "tools", "build_bo_v3.py"))
    open(os.path.join(out, "pa_predict_bo_v2.py"), "w").write(PREDICTOR_V2)
    for f in (MODEL_NAME + ".txt", MODEL_NAME + "_categories.json"):
        shutil.copy2(os.path.join(run, "models", f), os.path.join(out, "model_bo", f))
    json.dump({"t_flag": round(tf, 6), "t_low": round(tl, 6), "method": "May 2026 services (CSN+CPT, primary line), "
               "t_flag keeps 85% of PA flagged, t_low keeps 97% above it", "run": os.path.basename(run)},
              open(os.path.join(out, "model_bo", "cutoffs.json"), "w"), indent=1)
    v1_model = sorted(set(os.listdir(os.path.join(v1, "model_bo"))) - {MODEL_NAME + ".txt", MODEL_NAME + "_categories.json", "lookups"})
    if v1_model:
        say(f"NOTE v1 model_bo/ also holds {v1_model} - not copied (v1-specific); tell me if the app needs any of them")
    for f in os.listdir(os.path.join(v1, "model_bo", "lookups")):
        if f.endswith("_cases.json"):            # example INPUTS for the app; stored scores inside are v1's
            shutil.copy2(os.path.join(v1, "model_bo", "lookups", f), os.path.join(out, "model_bo", "lookups", f))
    # app + helpers: use the v2 predictor and this folder's model
    switched, hard = [], []
    for f in sorted(os.listdir(out)):
        p = os.path.join(out, f)
        if not f.endswith(".py") or f in ("pa_predict_bo.py", "pa_predict_bo_v2.py", "pa_predict.py", "rad_family_v2.py"):
            continue
        s = open(p).read()
        n = s.replace("from pa_predict_bo import PAPredictorBO", "from pa_predict_bo_v2 import PAPredictorBOv2 as PAPredictorBO")
        n = n.replace('"pa_demo_adaptive/model_bo"', '"model_bo"').replace('"pa_demo_adaptive/bo_code"', '"bo_code"')
        if n != s:
            open(p, "w").write(n)
            switched.append(f)
        if re.search(r"0\.7026|0\.1606|T_FLAG_BO|T_LOW_BO", n):
            hard.append(f)
    say(f"switched to the v2 predictor: {switched}")
    if hard:
        say(f"NOTE v1 cut-offs or T_FLAG_BO named in {hard} - check those lines show v3 cut-offs")
    REPORT.update(switched=switched, cutoff_mentions=hard, v1_model_files_not_copied=v1_model)

    # ---- 3 + 4: score in THIS process with the package's own code (rule active)
    sys.path.insert(0, out)
    import rad_family_v2 as rf
    rf.patch(os.path.join(out, "bo_code"))
    from pa_predict import PAPredictor
    from pa_predict_bo import PAPredictorBO

    t = pd.read_parquet(os.path.join(run, "test_preds.parquet"))
    t = t.loc[:, ~t.columns.duplicated()]
    if "SRC_YEAR" in t:
        t = t[pd.to_numeric(t.SRC_YEAR, errors="coerce") == a.year]
    t = t.reset_index(drop=True)
    y = pd.to_numeric(t["y"]).astype(int).values
    path = a.data.format(year=a.year)
    fs = pafs.S3FileSystem() if path.startswith("s3://") else None
    raw = pd.read_parquet(path.replace("s3://", "") if fs else path, columns=RAW, filesystem=fs)
    r = raw.iloc[pd.to_numeric(t.SRC_ROW).astype(int).values].reset_index(drop=True)
    del raw
    dob, dos = pd.to_datetime(r.BIRTH_DATE, errors="coerce"), pd.to_datetime(r.SERVICEDATE, errors="coerce")
    age = (dos.dt.year - dob.dt.year) - ((dos.dt.month * 100 + dos.dt.day) < (dob.dt.month * 100 + dob.dt.day)).astype(int)
    r["PAT_AGE"] = age.where(age.between(0, 120)).clip(upper=90)
    r = r.drop(columns=["BIRTH_DATE", "SERVICEDATE"])
    recs = r.to_dict("records")
    ref = pd.to_numeric(t["p_" + MODEL_NAME]).values
    say(f"test lines {len(t):,} ({dos.min().date()} .. {dos.max().date()})")

    bo_dir = os.path.join(run, "backoff")
    config = json.load(open(os.path.join(bo_dir, "bo_run.json")))["config"]
    P = PAPredictorBO(os.path.join(out, "model_bo"), os.path.join(out, "bo_code"), lookup_dir=bo_dir, snapshot="test")
    Xb, _, _ = PAPredictor.frame(P, recs)
    M = P.mapped(recs)

    def score(pred):
        X = Xb.copy()
        F = pred.bo_features(None, mapped=M)
        for c in pred.bo_cols:
            X[c] = F[c].values
        return pred.booster.predict(X)

    hist = pd.read_parquet(os.path.join(bo_dir, "training_history.parquet"))
    test_hist = M.assign(dos=dos.dt.normalize().values, csn=t.CSN.astype(str).values, pa_label=y)

    # 3 family check on training history + test months
    def fam_bad(h):
        u = h[["cpt", "cpt_family"]].drop_duplicates()
        mod = u.cpt.map(lambda c: rf.modality(c)[0])
        exp = np.where(mod.isna(), None, np.where(mod.isin(list(rf.ADVANCED_MODALITIES)), rf.ADVANCED, rf.OTHER))
        bad = u[mod.notna().values & (u.cpt_family.values != exp)]
        return int(mod.notna().sum()), bad
    n_h, bad_h = fam_bad(hist)
    n_t, bad_t = fam_bad(test_hist)
    check("families", bad_h.empty and bad_t.empty,
          {"range_codes_training_history": n_h, "range_codes_test": n_t,
           "mismatch_training": bad_h.head(10).values.tolist(), "mismatch_test": bad_t.head(10).values.tolist()})

    p_saved = score(P)
    dd = np.abs(p_saved - ref)
    d1 = float(dd.max())
    dec = lambda x: np.where(x >= tf, 2, np.where(x < tl, 0, 1))  # noqa: E731
    flips = int((dec(p_saved) != dec(ref)).sum())
    check("run_parity", (d1 < 1e-9) or (d1 < TOL and int((dd > 1e-9).sum()) <= MAX_DIFF_LINES and flips == 0),
          {"max_abs_diff": d1, "lines_differing_gt_1e-9": int((dd > 1e-9).sum()), "decision_changes": flips,
           "lines": len(ref), "snapshot": P.as_of(), "tolerance": f"<= {MAX_DIFF_LINES} lines, each < {TOL}, 0 decision changes"})

    lk = os.path.join(out, "model_bo", "lookups")
    hist = pd.concat([hist, test_hist[hist.columns]], ignore_index=True)
    meta = P.bl.build_and_save_lookups(lk, hist, config, {d: pd.Timestamp(d) for d in a.dates}, label_col="pa_label")
    hist.to_parquet(os.path.join(lk, "history_all.parquet"), index=False)
    R = PAPredictorBO(os.path.join(out, "model_bo"), os.path.join(out, "bo_code"), lookup_dir=lk, snapshot=a.dates[0])
    d2 = float(np.abs(score(R) - p_saved).max())
    check("snapshot_rebuild", d2 < 1e-9, {"max_abs_diff_vs_saved": d2, "snapshots": sorted(meta["lookups"])})

    # ---- 5 package checks in fresh processes
    chk = os.path.join(out, "_check")
    os.makedirs(chk)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        r.assign(_ref=ref).to_parquet(os.path.join(chk, "records.parquet"), index=False)
        open(os.path.join(chk, "pkg_check.py"), "w").write(PKG_CHECK)
        say("package check (fresh process, app path) ...")
        cp = subprocess.run([sys.executable, os.path.join(chk, "pkg_check.py"), chk, json.dumps(UHC)], cwd=out, env=env,
                            capture_output=True, text=True)
        say(cp.stdout[-3000:], cp.stderr[-3000:])
        res = json.load(open(os.path.join(chk, "pkg_result.json"))) if cp.returncode == 0 else {}
        pm = res.get("parity_max_diff", 1)
        check("package_parity", pm < 1e-9 or (pm < TOL and res.get("lines_differing_gt_1e-9", 99) <= MAX_DIFF_LINES
                                              and res.get("decision_changes", 1) == 0),
              {k: res.get(k) for k in ("parity_max_diff", "lines_differing_gt_1e-9", "decision_changes", "lines",
                                       "t_flag", "t_low", "snapshots")})
        check("package_whatif_and_fields", res.get("whatif_max_diff", 1) < 1e-9
              and {"cpt_family", "unknown_cpt", "model_version"} <= set(res.get("fields", [])),
              {"whatif_max_diff": res.get("whatif_max_diff"), "fields": res.get("fields"),
               "unknown_cpt_lines_in_test": res.get("unknown_cpt_lines")})
        u = res.get("uhc", {})
        a76 = u.get("76497", {})
        check("unknown_code_76497", a76.get("cpt_family") == rf.ADVANCED and a76.get("decision") == "PA required"
              and a76.get("unknown_cpt") is True, {"76497": a76, "75571 (reference)": u.get("75571")})
        mf = res.get("missing_fields", {})
        same = all(mf.get(t, {}).get(c, {}).get("decision") == u.get(c, {}).get("decision")
                   for t in ("product", "pos", "both") for c in ("76497", "75571"))
        check("missing_field_decisions_unchanged", bool(mf) and same,
              {"with_all_fields": {c: u.get(c, {}).get("decision") for c in ("76497", "75571")}, "removed": mf})
    finally:
        shutil.rmtree(chk, ignore_errors=True)       # held claim inputs: never left behind

    v1chk = os.path.join(out, "tools", "_v1_check.py")
    open(v1chk, "w").write(V1_CHECK)
    cp = subprocess.run([sys.executable, v1chk, json.dumps(UHC)], cwd=v1, env=env, capture_output=True, text=True)
    os.remove(v1chk)
    try:
        v1r = json.loads(cp.stdout.strip().splitlines()[-1])
    except Exception:
        v1r = {"error": (cp.stdout + cp.stderr)[-1500:]}
    check("v1_unchanged_behaviour", v1r.get("family") not in (None, rf.ADVANCED) and abs(v1r.get("t_flag", 0) - 0.7026) < 1e-4,
          {"v1_76497": v1r})

    # ---- 6
    after = manifest(protected)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    check("protected_folders_unchanged", not changed, {"files_checked": len(before), "changed": changed[:20]})

    ok = all(c["ok"] for c in REPORT["checks"].values())
    REPORT.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), all_checks_passed=ok)
    json.dump(REPORT, open(os.path.join(out, "BUILD_REPORT.json"), "w"), indent=1, default=str)
    open(os.path.join(out, "README.md"), "w").write(readme(tf, tl, ok, a.dates))
    say(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED - do not use this package; send me build_bo_v3.log'}")
    say(f"written {out}")
    sys.stdout.flush()
    os._exit(0 if ok else 1)


def readme(tf, tl, ok, dates):
    return f"""# Radiology PA - back-off model v3 (modality families + missing-field robust)

Built {time.strftime('%Y-%m-%d')} by tools/build_bo_v3.py. Checks: {'ALL PASSED' if ok else 'FAILED - do not use'}
(BUILD_REPORT.json). Separate from the demo and from v2: pa_demo/, pa_demo_adaptive/, pa_model_bo_v1/, pa_model_bo_v2/
are not changed.

## What differs from v2
- Same recipe as v2 (modality-rule CPT families for 70010-79999), retrained with product_fix learn:
  - training-period visits with a blank product were dropped (a record type: blank product + blank place of service,
    0.1% PA - not what a request without product looks like);
  - a blank product / place of service is MISSING, not the category '<NA>';
  - product and place of service were each blanked on a random 20% of training lines, so the model learned from real
    requests what to predict when the field is unknown.
- Cut-offs: PA required >= {tf:.4f}, PA not required < {tl:.4f}, set on May 2026 the same way.
- Output fields as v2 (cpt_family, unknown_cpt, model_version). Predictor file and class keep the v2 names
  (pa_predict_bo_v2.py, PAPredictorBOv2) so the app runs unchanged.

## Run
    streamlit run adaptive_app.py --server.port 8504        # own process/port, apart from v1 and v2 apps

## Evidence (primary-line test May-Jul 2026, single seed; measured on the line-drop run, this build uses whole visits)
- Field removed from every request -> true-PA services wrongly cleared:
  product: v2 8,076 -> v3 ~17 · place of service: v2 507 -> ~1 · both: v2 10,463 -> ~17
- With all fields: AUC-PR on services with a product recorded 0.8885 (v2) -> ~0.886; PA missed 341 -> ~319;
  false alarms ~+280 and reviews ~+740 vs v2, mostly the blank record-type lines v2 cleared because it had learned
  "blank = no PA".
- Alternatives tested: keep the blank lines (A2: 1,197 PA cleared when both fields missing), drop product (B: weaker
  where product is recorded, 181 PA cleared when place of service missing).

## Known limits
- Parity: package scores equal the trained model's on 161,606 of 161,607 test lines; one line differs by 1.6e-5
  (score 0.0001, no decision change). Accepted with a tolerance (<= 10 lines, each < 1e-4, 0 decision changes).
- Single seed; exact false-alarm differences are approximate.
- Unknown-CPT limits as v2 (Category III / HCPCS unchanged, radiation oncology family, no coder review).
- Example cases in model_bo/lookups/*_cases.json are v1's inputs.

Claim-level history (model_bo/lookups/history_all.parquet) stays on EFS / shared S3 only.
"""

if __name__ == "__main__":
    main()
