#!/usr/bin/env bash
# make_bo_package.sh - build ONE self-contained folder with everything needed to run the back-off (adaptive) model.
# Copies only - pa_demo/, pa_demo_adaptive/ and the frozen run folder are never changed.
#
# Run from Global_prd_rules:
#   bash make_bo_package.sh                 # -> pa_model_bo_v1/
#   OUT=pa_model_bo_v2 bash make_bo_package.sh
#
# Result:
#   pa_model_bo_v1/
#     pa_predict.py  pa_predict_bo.py      the predictor (cleaning + back-off), importing ONLY from this folder
#     adaptive_app.py  whatif.py ...        the demo app and its helpers
#     model_bo/                             model, categories, cut-offs, back-off snapshots (lookups/)
#     bo_code/                              teammate's shared_code (back-off features)
#     tools/                                checks you run against the model (field_check, unseen_cpt_check, ...)
#     README.md                             how to run, what is inside
# Fill-in for blank product / place of service is OFF (no impute.json). To switch it on, copy impute.json into model_bo/.
set -eu
OUT=${OUT:-pa_model_bo_v1}
SRC_BO=${SRC_BO:-pa_demo_adaptive}
SRC_FROZEN=${SRC_FROZEN:-pa_demo}
[ -e "$OUT" ] && { echo "$OUT already exists - pick another OUT (never overwrite)"; exit 1; }
for d in "$SRC_BO/model_bo" "$SRC_BO/bo_code" "$SRC_FROZEN/pa_predict.py" "$SRC_BO/pa_predict_bo.py"; do
  [ -e "$d" ] || { echo "not found: $d"; exit 1; }
done
mkdir -p "$OUT/tools"

# 1 model + back-off code (whole folders)
cp -rp "$SRC_BO/model_bo" "$OUT/model_bo"
cp -rp "$SRC_BO/bo_code"  "$OUT/bo_code"
rm -f "$OUT/model_bo/impute.json" "$OUT/model_bo/impute.json.off"

# 2 predictor + app, all in one folder
cp -p "$SRC_FROZEN/pa_predict.py" "$OUT/"
for f in pa_predict_bo.py adaptive_app.py whatif.py rolling_refresh.py list_examples.py pick_showcase.py; do
  [ -f "$SRC_BO/$f" ] && cp -p "$SRC_BO/$f" "$OUT/" || echo "  (skipped, not found) $SRC_BO/$f"
done
for f in demo_cases.json showcase.json; do [ -f "$SRC_BO/$f" ] && cp -p "$SRC_BO/$f" "$OUT/"; done

# 3 make the copy import pa_predict from ITS OWN folder, not from ../pa_demo
python - "$OUT/pa_predict_bo.py" <<'EOF'
import re, sys
p = sys.argv[1]; s = open(p).read()
new = re.sub(r'sys\.path\.insert\(0, os\.environ\.get\("PA_DEMO_DIR".*\)\)\n',
             'sys.path.insert(0, HERE)                          # self-contained package: pa_predict.py sits next to this file\n', s)
if new == s:
    print("  WARNING: import line not found - check how pa_predict_bo.py imports pa_predict"); sys.exit(0)
open(p, "w").write(new); print("  pa_predict_bo.py now imports pa_predict from its own folder")
EOF

# 4 checks (optional, copied if present)
for f in "$SRC_FROZEN/check_parity.py" "$SRC_FROZEN/field_check.py" "$SRC_FROZEN/fairness_check.py" \
         "$SRC_FROZEN/build_impute.py" pa_demo_adaptive_test/unseen_cpt_check.py; do
  [ -f "$f" ] && cp -p "$f" "$OUT/tools/" || echo "  (skipped, not found) $f"
done

# 5 README
cat > "$OUT/README.md" <<EOF
# Radiology PA - back-off (adaptive) model, self-contained package

Built $(date +%Y-%m-%d) from $SRC_BO/ and $SRC_FROZEN/ by make_bo_package.sh (copies; originals unchanged).
Model: LightGBM, radiology CPT 70010-79999, label V7 strict, API fields + PA-history (back-off) features.
Cut-offs: PA required >= 0.7026, PA not required < 0.1606, review in between (set on May 2026).
Fill-in for blank product / place of service: OFF (no model_bo/impute.json).

## Run the app (from this folder)
    streamlit run adaptive_app.py

## Score in Python (from this folder)
    from pa_predict_bo import PAPredictorBO
    m = PAPredictorBO("model_bo", bo_code="bo_code")
    m.predict_one({"cpt": "70553", "payer": "...", "plan": "...", "age": 54})

## Checks (from this folder)
    python -u tools/<script>.py --model-dir model_bo ...

Data and score files with CSNs stay on EFS / shared S3; nothing with patient IDs is in this folder.
EOF

# 6 smoke test: the package imports its own code and loads the model
( cd "$OUT" && python - <<'EOF'
import os, sys
sys.path.insert(0, os.getcwd())
import pa_predict, pa_predict_bo
from pa_predict_bo import PAPredictorBO
assert os.path.dirname(os.path.abspath(pa_predict.__file__)) == os.getcwd(), f"pa_predict loaded from {pa_predict.__file__}"
m = PAPredictorBO("model_bo", bo_code="bo_code")
print("  smoke test OK: model loaded, pa_predict from", os.path.abspath(pa_predict.__file__))
EOF
) || echo "  smoke test FAILED - send the error above"

echo; echo "written: $OUT"; find "$OUT" -maxdepth 1 | sort
du -sh "$OUT"
