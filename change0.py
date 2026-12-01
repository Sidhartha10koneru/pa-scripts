PA_FORCE_CAT="SERVICEPROVIDERNPI QUANTITY" RAD_SCRIPT=pa_exp_rad_val.py EXTRA_ARGS="--val-start 2026-02-01" RUN_TAG=api_tval \
CORE_FEATS="Primary_DX SPECIALTY SERVICEPROVIDERNPI PRODUCT_NAME QUANTITY PAT_AGE" LABELS=LABEL_V7_STRICT \
nohup bash run_rad.sh > run_rad_tval.log 2>&1 &


python -c "import json;a=sorted(json.load(open('exp_rad_v7_strict_api_s42/models/lgb_ctx_full_categories.json')));b=sorted(json.load(open('exp_rad_v7_strict_api_tval_s42/models/lgb_ctx_full_categories.json')));print('same' if a==b else (a,b))"



grep -c RUN_ENV_OUT run_rad.sh; grep -c tune_file rad_holdout.py; ls pa_exp_rad_val.py

grep -E "validation|forced categorical|: categorical" logs_rad/exp_rad_v7_strict_api_tval_s42.log run_rad_tval.log
