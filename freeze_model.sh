#!/usr/bin/env bash
# freeze_model.sh - snapshot the current best model so later experiments can't overwrite it.
# Copies code, the trained run (model + predictions + split info), score files and logs into one folder on EFS,
# writes MANIFEST.md (what it is, exact command, headline numbers, checksums) and makes everything read-only.
#
#   bash freeze_model.sh                       # defaults below: API-field radiology model, seed 42
#   RUN=exp_rad_v6_pax_api_s42 TAG=poc_v1 bash freeze_model.sh
#   RUN=exp_rad_v7_strict_api_s42 TAG=poc_v1_v7strict HEADLINE="Highest line 85%: ... | Primary line 85%: ..." bash freeze_model.sh
#
# Restore / re-run later:  cd <frozen folder>/code && cat ../MANIFEST.md   (the exact command is in it)
set -eu
RUN=${RUN:-exp_rad_v6_pax_api_s42}
TAG=${TAG:-poc_v1}
OUT=${OUT:-final_${TAG}_$(date +%Y%m%d)}
CODE=${CODE:-"pa_experiments.py pa_base_adapter.py pa_exp_cat.py pa_exp_rad.py run_rad.sh rad_score.py fam_check.py build_pa_history.py rad_edges.py sec_check.py sec_profile.py rad_profile.py"}
SCORES=${SCORES:-"rad_scores_api.csv rad_scores_ablate.csv rad_scores_fo.csv rad_scores_api_y2025.csv"}
LOGS=${LOGS:-"logs_rad/${RUN}.log run_rad_api.log"}

[ -d "$RUN" ] || { echo "run folder $RUN not found"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT already exists - pick another TAG or OUT (never overwrite a frozen model)"; exit 1; }
mkdir -p "$OUT/code" "$OUT/results" "$OUT/logs"

for f in $CODE;   do if [ -f "$f" ]; then cp -p "$f" "$OUT/code/"; else echo "  (missing, skipped) $f"; fi; done
for f in $SCORES; do if [ -f "$f" ]; then cp -p "$f" "$OUT/results/"; else echo "  (missing, skipped) $f"; fi; done
for f in $LOGS;   do if [ -f "$f" ]; then cp -p "$f" "$OUT/logs/"; fi; done
cp -rp "$RUN" "$OUT/run"
for d in fam_api_prim fam_api_max edges_api; do [ -d "$d" ] && cp -rp "$d" "$OUT/results/"; done

python - "$OUT" "$RUN" <<'EOF'
import hashlib, json, os, sys
out, run = sys.argv[1], sys.argv[2]
info = json.load(open(f"{out}/run/split_info.json")) if os.path.exists(f"{out}/run/split_info.json") else {}
models = sorted(os.listdir(f"{out}/run/models")) if os.path.isdir(f"{out}/run/models") else []
lines = [f"# Frozen model: {run}", "",
         "## What it is",
         "- Radiology (CPT 70010-79999) PA model, LightGBM, trained on 2022 - Apr 2026, primary + secondary claims",
         f"- Label {info.get('label_col', '?')}; quality codes excluded ({info.get('quality_mode', '?')}); AMBIGUOUS lines dropped; seed {info.get('seed', '?')}",
         f"- Data: {info.get('base_path', '?')}",
         "- Features (API-requested fields): CPT, modifier, place of service, payer, payer + plan, primary diagnosis (+DX3),",
         "  specialty, provider NPI, product name, quantity, patient age (derived from BIRTH_DATE, 90+ grouped)",
         "- Test: May-Jul 2026, 142,716 radiology services, 10,784 PA (service = CSN + CPT)", "",
         "## Headline results (85% recall)",
         os.environ.get("HEADLINE", "(fill in from results/ - see the rad_score output for this run)"), "",
         "## Exact training command",
         "```", f"CORE_FEATS=\"Primary_DX SPECIALTY SERVICEPROVIDERNPI PRODUCT_NAME QUANTITY PAT_AGE\" RUN_TAG=api LABELS={info.get('label_col', '?')} bash run_rad.sh",
         "python -u " + info.get("command", "(see run/split_info.json)"), "```",
         f"Environment at training: {json.dumps(info.get('env', {}))}", "",
         "## Re-score", "```", f"python rad_score.py api=run --out check.csv   # run from this folder with code/ on PYTHONPATH", "```", "",
         "## Contents", f"- run/: trained model ({', '.join(models)}), test_preds.parquet, split_info.json, metrics",
         "- code/: every script used (training wrapper, pipeline, scoring, diagnostics)",
         "- results/: score tables and false-alarm breakdowns; logs/: training logs",
         "- test_preds.parquet and results/*sample* hold claim-level rows: keep on EFS only", "",
         "## Checksums (sha256, first 16)"]
for root, _, files in os.walk(out):
    for fn in sorted(files):
        p = os.path.join(root, fn)
        if fn == "MANIFEST.md":
            continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
        lines.append(f"- {os.path.relpath(p, out)}  {h}")
open(f"{out}/MANIFEST.md", "w").write("\n".join(lines) + "\n")
print(f"MANIFEST written: {out}/MANIFEST.md")
EOF
chmod -R a-w "$OUT"
echo "frozen -> $OUT  (read-only; to change anything, freeze a new TAG)"
du -sh "$OUT"
