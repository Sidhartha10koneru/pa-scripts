"""make_v2_zip.py - zip pa_model_bo_v2/ so it can be run on the office laptop. Reads the package, writes only the zip.

  full (default): everything the app needs, including model_bo/lookups/history_all.parquet (claim-level history:
                  CSN, dates, labels) and *_cases.json (example inputs with diagnosis / NPI / age).
                  Office laptop only - no personal storage, no email, no GitHub.
  lite          : scoring only (Python API + smoke test); leaves out history_all.parquet and *_cases.json.
                  The Streamlit app needs history_all.parquet, so it will not start from the lite zip.

Run from Global_prd_rules:
  python -u bo_plus_work/make_v2_zip.py            # -> pa_model_bo_v2_full_<date>.zip
  python -u bo_plus_work/make_v2_zip.py --lite     # -> pa_model_bo_v2_lite_<date>.zip
Adds to the zip (not to the folder): requirements_local.txt (versions used on SageMaker), smoke_test.py, RUN_LOCAL.md.
"""
import sys

sys.dont_write_bytecode = True
import argparse  # noqa: E402
import fnmatch  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from importlib import metadata  # noqa: E402

PKGS = ["lightgbm", "pandas", "numpy", "pyarrow", "scikit-learn", "streamlit"]
SKIP_ALWAYS = ["*/__pycache__/*", "*.pyc", "*/.ipynb_checkpoints/*", "*/_check/*"]
SKIP_LITE = ["*/model_bo/lookups/history_all.parquet", "*_cases.json"]

SMOKE = '''"""smoke_test.py - run inside pa_model_bo_v2/:  python smoke_test.py
Scores 76497 (never seen in training) and 75571 (known) in one fixed UHC context with the 1 May 2026 snapshot and
compares with the scores the build produced on SageMaker. A difference usually means other package versions:
install requirements_local.txt."""
import sys
sys.dont_write_bytecode = True
from pa_predict_bo_v2 import PAPredictorBOv2

UHC = {"PAYOR": "UNITED HEALTHCARE", "PLAN": "UNITED HEALTHCARE COMMERCIAL 740800", "PRODUCT_NAME": "*Unspecified Plan",
       "PLACE_OF_SERVICE_CODE": "11", "Primary_DX": "Z13.6", "SPECIALTY": "Radiology", "QUANTITY": 1, "PAT_AGE": 62,
       "FINAL_MODIFIERS": "", "SERVICEPROVIDERNPI": ""}
EXPECT = {"76497": (0.929850876012407, "PA required", "RADIOLOGY_ADVANCED_IMAGING", True),
          "75571": (0.830825096940332, "PA required", "RADIOLOGY_ADVANCED_IMAGING", False)}
m = PAPredictorBOv2("model_bo", bo_code="bo_code", snapshot="2026-05-01")
ok = True
for cpt, (score, dec, fam, unk) in EXPECT.items():
    o = m.predict_one({**UHC, "FINAL_CPT": cpt})
    good = abs(o["score"] - score) < 1e-6 and o["decision"] == dec and o["cpt_family"] == fam and o["unknown_cpt"] == unk
    ok &= good
    print(f"{'OK  ' if good else 'DIFF'} {cpt}: score {o['score']:.6f} (expected {score:.6f}), {o['decision']}, "
          f"{o['cpt_family']}, unknown_cpt={o['unknown_cpt']}")
print("SMOKE TEST PASSED" if ok else "SMOKE TEST DIFFERS - check package versions against requirements_local.txt")
sys.exit(0 if ok else 1)
'''


def run_local(mode):
    app = ("streamlit run adaptive_app.py --server.port 8503" if mode == "full"
           else "(not in the lite zip: the app needs model_bo/lookups/history_all.parquet)")
    return f"""# Running pa_model_bo_v2 locally ({mode} zip)

Office laptop only. {'This zip holds claim-level history (CSN, dates, labels) and example inputs with diagnosis / NPI / age: no personal storage, email or GitHub.' if mode == 'full' else 'Scoring only: no claim-level history or example inputs.'}

1. Unzip, then open a terminal in the pa_model_bo_v2 folder.
2. Python 3.10 or later. Create an environment and install the same versions as SageMaker:

       python -m venv .venv
       .venv\\Scripts\\activate            (Windows)   or   source .venv/bin/activate   (Mac)
       pip install -r requirements_local.txt

3. Check the scores match SageMaker:

       python smoke_test.py               -> SMOKE TEST PASSED

4. App: {app}
5. Python: from pa_predict_bo_v2 import PAPredictorBOv2; m = PAPredictorBOv2("model_bo", bo_code="bo_code")

Do not load the v1 predictor in the same Python process. README.md has the model details and known limits.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="pa_model_bo_v2")
    ap.add_argument("--lite", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    mode = "lite" if a.lite else "full"
    src = os.path.abspath(a.src)
    rep = os.path.join(src, "BUILD_REPORT.json")
    if not os.path.isdir(src):
        raise SystemExit(f"not found: {src}")
    if not (os.path.exists(rep) and json.load(open(rep)).get("all_checks_passed")):
        raise SystemExit("BUILD_REPORT.json missing or checks not passed - not zipping")
    out = os.path.abspath(a.out or f"pa_model_bo_v2_{mode}_{time.strftime('%Y%m%d')}.zip")
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists - delete it or pass --out")
    skip = SKIP_ALWAYS + (SKIP_LITE if a.lite else [])

    reqs = []
    for p in PKGS:
        try:
            reqs.append(f"{p}=={metadata.version(p)}")
        except metadata.PackageNotFoundError:
            pass
    root = os.path.basename(src)
    n, size, left_out = 0, 0, []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d, _, files in os.walk(src):
            for f in sorted(files):
                p = os.path.join(d, f)
                rel = os.path.join(root, os.path.relpath(p, src))
                if any(fnmatch.fnmatch("/" + rel, s) for s in skip):
                    left_out.append(rel)
                    continue
                z.write(p, rel)
                n, size = n + 1, size + os.path.getsize(p)
        z.writestr(f"{root}/requirements_local.txt", "\n".join(reqs) + "\n")
        z.writestr(f"{root}/smoke_test.py", SMOKE)
        z.writestr(f"{root}/RUN_LOCAL.md", run_local(mode))
    print(f"{mode} zip: {n} files ({size / 1e6:.1f} MB before compression) -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
    print("versions pinned:", ", ".join(reqs))
    if left_out:
        print(f"left out ({len(left_out)}):", ", ".join(sorted(left_out)[:12]), "..." if len(left_out) > 12 else "")
    if mode == "full":
        print("NOTE: holds claim-level history and example inputs - office laptop only")


if __name__ == "__main__":
    main()
