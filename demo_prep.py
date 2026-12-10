"""demo_prep.py - one script to get the adaptive demo ready. Safe to re-run (every change is idempotent).

Run from ~/user-default-efs/ksidhar  (the folder that holds Global_prd_rules/ and pa_demo_share/):
    python -u demo_prep.py            # steps 1-5
    python -u demo_prep.py --zip      # + step 6: rebuild pa_demo_local.zip for the laptop / Raghu

  1. pick_showcase.py: "not required" examples scored 0.01-0.08 (not 0.000)
  2. adaptive_app.py : dropdown = showcase cases + top 3 what-if cases (not 40)
  3. both apps       : a score below 0.001 shows as "< 0.001"
  4. re-picks the showcase cases (writes showcase_cases.json in both folders)
  5. live-edit test  : the edits you may make on stage, with their scores (read-only)
  6. (--zip) pa_demo_local.zip
Prints aggregates and example inputs only (CPT, payer, scores) - no IDs.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--zip", action="store_true")
a = ap.parse_args()

ROOT = os.path.abspath(".")
GLOB, SHARE = os.path.join(ROOT, "Global_prd_rules"), os.path.join(ROOT, "pa_demo_share")
for d in (GLOB, SHARE):
    if not os.path.isdir(d):
        sys.exit(f"run from the folder that holds Global_prd_rules/ and pa_demo_share/ (missing {d})")


def patch(path, old, new, done_marker, label):
    s = open(path).read()
    if done_marker in s:
        print(f"  {label}: already done  ({os.path.relpath(path, ROOT)})")
        return
    if old not in s:
        print(f"  {label}: NOT FOUND - check {os.path.relpath(path, ROOT)}")
        return
    open(path, "w").write(s.replace(old, new))
    print(f"  {label}: patched  ({os.path.relpath(path, ROOT)})")


print("[1] showcase 'not required' scores 0.01-0.08")
for d in (GLOB, SHARE):
    p = os.path.join(d, "pa_demo_adaptive", "pick_showcase.py")
    if os.path.exists(p):
        s = open(p).read()
        n = s.count("(y == 0) & (p < 0.05)")
        if n:
            open(p, "w").write(s.replace("(y == 0) & (p < 0.05)", "(y == 0) & (p >= 0.01) & (p < 0.08)"))
        print(f"  {'patched' if n else 'already done'} ({os.path.relpath(p, ROOT)})")

print("[2] dropdown = showcase + 3 what-if cases")
OLD_CASES = ('raw_cases = (read("showcase_cases.json") + read("pa_required_cases.json") + read("whatif_cases.json")\n'
             '             + read("bo_demo_cases.json"))')
NEW_CASES = ('raw_cases = (read("showcase_cases.json") + read("whatif_cases.json")[:3] if read("showcase_cases.json")\n'
             '             else read("pa_required_cases.json") + read("whatif_cases.json") + read("bo_demo_cases.json"))')
for d in (GLOB, SHARE):
    patch(os.path.join(d, "pa_demo_adaptive", "adaptive_app.py"), OLD_CASES, NEW_CASES,
          'read("whatif_cases.json")[:3]', "dropdown")

print("[3] score below 0.001 shows '< 0.001'")
OLD_M = '''st.metric("Model score", f"{r['score']:.3f}")'''
NEW_M = '''st.metric("Model score", "< 0.001" if r['score'] < 0.001 else f"{r['score']:.3f}")'''
for d in (GLOB, SHARE):
    for f in ("pa_demo_adaptive/adaptive_app.py", "pa_demo/streamlit_app.py"):
        patch(os.path.join(d, f), OLD_M, NEW_M, '"< 0.001"', "score display")

print("[4] re-pick showcase cases")
rc = subprocess.call([sys.executable, "-u", "pa_demo_adaptive/pick_showcase.py"], cwd=GLOB)
if rc:
    sys.exit("pick_showcase.py failed - paste the error")
shutil.copy(os.path.join(GLOB, "pa_demo_adaptive", "pick_showcase.py"), os.path.join(SHARE, "pa_demo_adaptive"))

print("\n[5] live-edit test (share folder = what Raghu runs)")
os.chdir(SHARE)
sys.path[:0] = [os.path.join(SHARE, "pa_demo_adaptive"), os.path.join(SHARE, "pa_demo")]
from pa_predict_bo import PAPredictorBO  # noqa: E402

L = "pa_demo_adaptive/model_bo"
m = PAPredictorBO(L, "pa_demo_adaptive/bo_code", lookup_dir=L + "/lookups")
S = json.load(open(L + "/lookups/showcase_cases.json"))
W = json.load(open(L + "/lookups/whatif_cases.json"))[:3] if os.path.exists(L + "/lookups/whatif_cases.json") else []


def s(label, rec):
    r = m.predict_one(rec)
    print(f"  {label:<50} {r['score']:.3f}  {r['decision']}")


print("dropdown order:")
for i, x in enumerate(S):
    print(f"  {i + 1:>2}. {x['case']:<34} CPT {x['input']['cpt']}, {x['input']['payer']}  -> "
          f"{x['expected_score']:.3f} {x['expected_decision']} (true: {'PA' if x['true_label'] else 'no PA'})")
for j, x in enumerate(W):
    print(f"  {len(S) + j + 1:>2}. what-if                            CPT {x['input']['cpt']}, {x['input']['payer']}")

A = next(i for i, x in enumerate(S) if x["case"].startswith("A"))
a_ = S[A]["input"]
D = next((i for i, x in enumerate(S) if "flip pair - PA" in x["case"]), A)
d_ = S[D]["input"]
print(f"\nCPT change on #{D + 1} (CPT {d_['cpt']}, {d_['payer']}):")
s("as is", d_)
s("CPT -> 77063 (breast tomosynthesis)", dict(d_, cpt="77063"))
s("CPT -> 71046 (chest X-ray)", dict(d_, cpt="71046"))
print(f"\nPatient-level changes on #{A + 1} (CPT {a_['cpt']}, {a_['payer']}):")
s("as is", a_)
s("age -> 45", dict(a_, age=45))
s("age -> 80", dict(a_, age=80))
s("diagnosis -> R10.9", dict(a_, primary_dx="R10.9"))
s("product cleared", dict(a_, product=None))
s("product + place of service cleared", dict(a_, product=None, pos=None))
s("payer -> MEDICARE / MEDICARE PART A AND B", dict(a_, payer="MEDICARE", plan="MEDICARE PART A AND B",
                                                   product="MEDICARE PART A AND B"))
if W:
    print("\nwhat-if cases as is:")
    for j, x in enumerate(W):
        s(f"#{len(S) + j + 1} CPT {x['input']['cpt']}, {x['input']['payer']}", x["input"])

if a.zip:
    print("\n[6] rebuild pa_demo_local.zip")
    os.chdir(ROOT)
    for dp, dn, _ in os.walk("pa_demo_share"):
        for x in [x for x in dn if x == "__pycache__"]:
            shutil.rmtree(os.path.join(dp, x), ignore_errors=True)
    if os.path.exists("pa_demo_local.zip"):
        os.remove("pa_demo_local.zip")
    shutil.make_archive("pa_demo_local", "zip", "pa_demo_share")
    print(f"  pa_demo_local.zip  {os.path.getsize('pa_demo_local.zip') / 1e6:.1f} MB  -> download from the file browser")

print("\nDone. Restart the app (Ctrl+C, then: cd pa_demo_share && bash run_demo.sh adaptive) and paste this output.")
