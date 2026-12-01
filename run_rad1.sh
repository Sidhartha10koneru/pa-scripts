#!/usr/bin/env bash
# run_rad.sh - radiology-only models (CPT 70010-79999), core feature set, one run per label.
# Same command as the core run (copied from REF_RUN's split_info.json: years, split, sample), same features
# (core = 5 base + Primary_DX SPECIALTY DEPARTMENT_ID VISITTYPE SERVICEPROVIDERNPI), quality codes excluded.
# Only two things change: lines outside radiology are dropped after loading (pa_exp_rad.py), and the label.
#
#   nohup bash run_rad.sh > run_rad.log 2>&1 &                      # both labels, seed 42
#   LABELS="LABEL_V7_STRICT" nohup bash run_rad.sh > run_rad.log 2>&1 &
#   TRAIN_YEARS="2025 2026" nohup bash run_rad.sh > run_rad_y2025.log 2>&1 &   # -> exp_rad_<label>_y2025_s42
#   EXTRA_FEATS="FILING_ORDER_C" PA_FORCE_CAT="SERVICEPROVIDERNPI DEPARTMENT_ID PRODUCT_ID PCPNPI REGION FILING_ORDER_C" \
#     LABELS=LABEL_V6_PAX RUN_TAG=fo nohup bash run_rad.sh > run_rad_fo.log 2>&1 &   # filing order as a feature (test of the theory)
#   CORE_FEATS="Primary_DX SPECIALTY SERVICEPROVIDERNPI PRODUCT_NAME QUANTITY" RUN_TAG=api LABELS=LABEL_V6_PAX \
#     nohup bash run_rad.sh > run_rad_api.log 2>&1 &      # only the fields requested from the API team (5 base + these)
#   PRIMARY_ONLY=1 RUN_TAG=api_prim CORE_FEATS="..." bash run_rad.sh       # primary-claim lines only (train + test)
#   EXTRA_ARGS="--es-metric average_precision --val-start 2026-01-01 --refit-full" RUN_TAG=esap \
#     nohup bash run_rad.sh > run_rad_esap.log 2>&1 &                        # early stopping on AUC-PR, time-based validation
#   RAD_SCRIPT=pa_exp_rad_val.py EXTRA_ARGS="--val-start 2026-02-01" RUN_TAG=api_tval CORE_FEATS="..." LABELS=LABEL_V7_STRICT \
#     nohup bash run_rad.sh > run_rad_tval.log 2>&1 &   # time-based validation (Feb-Apr 2026), saves val_preds.parquet
#   python rad_score.py ...                                         # scoring, see rad_score.py
set -u
V8D=${BASE_PATH:-"s3://cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{year}_std.parquet"}
REF_RUN=${REF_RUN:-exp_feat_core_s42}
SEED=${SEED:-42}
LABELS=${LABELS:-"LABEL_V6_PAX LABEL_V7_STRICT"}
RANGE=${PA_CPT_RANGE:-"70010 79999"}
CORE="${CORE_FEATS:-Primary_DX SPECIALTY DEPARTMENT_ID VISITTYPE SERVICEPROVIDERNPI} ${EXTRA_FEATS:-}"   # EXTRA_FEATS="FILING_ORDER_C" adds columns

CMD=$(python - "$REF_RUN" <<'EOF'
import json, os, re, sys
c = json.load(open(f"{sys.argv[1]}/split_info.json"))["command"]
c = re.sub(r"\S*pa_exp(eriments|_cat)\.py", os.environ.get("RAD_SCRIPT", "pa_exp_rad.py"), c)
c = re.sub(r"\s--out\s+\S+", "", c)
c = re.sub(r"\s--models(\s+[^-\s]\S*)*", "", c)
c = re.sub(r"\s--extra-feats(\s+[^-\s]\S*)*", "", c)
if os.environ.get("PRIMARY_ONLY"):                         # train AND test on primary-claim lines only
    c = re.sub(r"\s--include-secondary\b", "", c)
    c = re.sub(r"\s--secondary-in-test\b", "", c)
if os.environ.get("TRAIN_YEARS"):                          # e.g. TRAIN_YEARS="2025 2026": recent years only
    c = re.sub(r"--train-years(\s+\d{4})+", "--train-years " + os.environ["TRAIN_YEARS"], c)
print(c)
EOF
) || { echo "cannot read $REF_RUN/split_info.json"; exit 1; }
echo "reference command: python -u $CMD"
echo "features: 5 base + $CORE | forced categorical: ${PA_FORCE_CAT:-default}"
mkdir -p logs_rad
for L in $LABELS; do
  SHORT=$(echo "$L" | sed 's/^LABEL_//' | tr 'A-Z' 'a-z')
  TAG=""; [ -n "${TRAIN_YEARS:-}" ] && TAG="_y$(echo $TRAIN_YEARS | awk '{print $1}')"
  [ -n "${RUN_TAG:-}" ] && TAG="${TAG}_${RUN_TAG}"          # e.g. RUN_TAG=esap -> exp_rad_v6_pax_esap_s42
  OUT="exp_rad_${SHORT}${TAG}_s${SEED}"
  echo "=== $OUT  label $L  cpt $RANGE  $(date '+%F %T')"
  PA_VAL_OUT="$OUT/val_preds.parquet" PA_BASE_PATH="$V8D" PA_LABEL_COL="$L" PA_QUALITY_MODE=exclude PA_SEED="$SEED" PA_CPT_RANGE="$RANGE" \
    python -u $CMD --extra-feats $CORE --models lgb_ctx_full ${EXTRA_ARGS:-} --out "$OUT" > "logs_rad/$OUT.log" 2>&1 \
    || { echo "    FAILED - see logs_rad/$OUT.log"; tail -5 "logs_rad/$OUT.log"; continue; }
  grep -E "CPT range|TRAIN |UPDATE |TEST |trees|AP_svc" "logs_rad/$OUT.log" | tail -8
  # record every setting that lives outside split_info.json (env vars), so the run can be reproduced
  RUN_ENV_OUT="$OUT/run_env.json" SEED="$SEED" L="$L" RANGE="$RANGE" CORE="$CORE" python - <<'PYEOF'
import json, os, datetime
e = os.environ
force = e.get("PA_FORCE_CAT") or "SERVICEPROVIDERNPI DEPARTMENT_ID PRODUCT_ID PCPNPI REGION"
rec = {"written": datetime.datetime.now().isoformat(timespec="seconds"),
       "script": e.get("RAD_SCRIPT", "pa_exp_rad.py"), "label": e["L"], "cpt_range": e["RANGE"],
       "extra_feats": e["CORE"].split(), "PA_FORCE_CAT": force.split(),
       "PA_FORCE_CAT_source": "env" if e.get("PA_FORCE_CAT") else "default in pa_exp_cat.py",
       "EXTRA_ARGS": e.get("EXTRA_ARGS", ""), "TRAIN_YEARS": e.get("TRAIN_YEARS", ""),
       "PRIMARY_ONLY": e.get("PRIMARY_ONLY", ""), "REF_RUN": e.get("REF_RUN", "exp_feat_core_s42"),
       "PA_QUALITY_MODE": "exclude", "seed": e.get("SEED", "42")}
json.dump(rec, open(e["RUN_ENV_OUT"], "w"), indent=1)
print("    settings ->", e["RUN_ENV_OUT"])
PYEOF
done
echo "done $(date '+%F %T')"
