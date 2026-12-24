"""train_bo_plus.py - retrain the back-off model EXACTLY like the demo run (exp_rad_v7_strict_api_bo2_s42), with one
change: CPT families = current_plus (rad_family.py). Writes to a NEW run folder; nothing existing is changed.

It reads the demo run's split_info.json, restores the same PA_* environment and the same command-line arguments,
replaces only --out, patches the family function in memory, then runs the SAME training script the demo run used
(its own copy in <run>/code/). Run from a work folder that holds copies of the training code (see the README steps):

  nohup python -u train_bo_plus.py --ref ../exp_rad_v7_strict_api_bo2_s42 --out ../exp_rad_v7_strict_api_bo2plus_s42 \
      > train_bo_plus.log 2>&1 &
  python -u train_bo_plus.py --ref ... --out ... --dry-run      # print what would run, train nothing
"""
import argparse
import json
import os
import runpy
import shlex
import shutil
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True, help="the demo back-off run folder (has split_info.json)")
ap.add_argument("--out", required=True, help="NEW run folder for the retrained model")
ap.add_argument("--family", default="rad_family", help="family module: rad_family (5 ranges), rad_family_v2 (modality rule) or none (existing families, i.e. the demo recipe)")
ap.add_argument("--seed", type=int, default=None, help="PA_SEED for this retrain (other validation split + tree sampling); default: the reference run's")
ap.add_argument("--patch", nargs="*", default=[], help="extra training patch modules applied before the run, e.g. product_fix (settings from their PA_* env)")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

ref, out = os.path.abspath(a.ref), os.path.abspath(a.out)
if os.path.exists(out):
    raise SystemExit(f"{out} already exists - pick a new --out (never overwrite a run)")
info = json.load(open(os.path.join(ref, "split_info.json")))
cmd = info["command"]
tokens = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
i = next((k for k, t in enumerate(tokens) if t.endswith(".py")), None)
if i is None:
    raise SystemExit(f"could not find the script in the saved command: {cmd}")
script, args = os.path.basename(tokens[i]), tokens[i + 1:]
if "--out" in args:
    args[args.index("--out") + 1] = out
else:
    args += ["--out", out]
env = {k: str(v) for k, v in info.get("env", {}).items()}
# any setting that points into the reference run (e.g. PA_VAL_OUT=<ref>/val_preds.parquet) is redirected to the
# NEW run folder - otherwise the retrain would write into, or fail on, the demo run's folder
ref_name, moved = os.path.basename(ref), {}
for k, v in list(env.items()):
    if ref_name in v:
        env[k] = os.path.join(out, v.split(ref_name, 1)[1].lstrip("/"))
        moved[k] = (v, env[k])

if a.seed is not None:
    env["PA_SEED"] = str(a.seed)
print("reference run :", ref)
print("script        :", script, "(copy in the work folder)")
print("arguments     :", " ".join(args))
print("environment   :", env)
for k, (old, new) in moved.items():
    print(f"redirected    : {k}: {old} -> {new}")
print(f"change        : CPT family = {a.family}" + ("" if a.family == "none" else ".py") +
      f", seed = {env.get('PA_SEED', '42 (default)')}")
for m in a.patch:
    print(f"patch         : {m}.py  " + " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith(("PA_PRODUCT", "PA_FIX"))))
if a.dry_run:
    raise SystemExit(0)
if not os.path.exists(script):
    raise SystemExit(f"{script} not found here - copy the reference run's code/ into this work folder first")
if env.get("PA_BO_FAMILIES", "his") != "his":
    raise SystemExit("reference run did not use PA_BO_FAMILIES=his; current_plus patches his families only")

leftover = [k for k, v in env.items() if ref_name in v]
if leftover:
    raise SystemExit(f"settings still point at the reference run: {leftover}")
os.environ.update(env)
sys.path.insert(0, os.getcwd())
import importlib  # noqa: E402
rad_family = None if a.family == "none" else importlib.import_module(a.family)
if rad_family:
    rad_family.patch(env.get("PA_BO_CODE"))
patches = [importlib.import_module(m) for m in a.patch]

sys.argv = [script] + args
try:
    runpy.run_path(script, run_name="__main__")
finally:
    if os.path.isdir(os.path.join(out, "code")):
        for f in ([a.family + ".py"] if rad_family else []) + [m + ".py" for m in a.patch] + ["train_bo_plus.py"]:
            shutil.copy(f, os.path.join(out, "code"))
        json.dump({"reference_run": ref, "change": f"cpt_family = {a.family}", "seed": env.get("PA_SEED", "42 (default)"),
                   "patches": {m.__name__: {**getattr(m, "SETTINGS", {}), "counts": getattr(m, "COUNTS", {})} for m in patches},
                   "rules": (getattr(rad_family, "EXTRA_ADVANCED", None) or getattr(rad_family, "MODALITY_RANGES", None)) if rad_family else None},
                  open(os.path.join(out, "bo_plus_change.json"), "w"), indent=1)
