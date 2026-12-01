python -c "import json;print(json.load(open('exp_rad_v7_strict_api_s42/split_info.json'))['command'])"

RAD_SCRIPT=pa_exp_rad_val.py EXTRA_ARGS="--val-start 2026-02-01" RUN_TAG=api_tval \
CORE_FEATS="<feats>" LABELS=LABEL_V7_STRICT nohup bash run_rad.sh > run_rad_tval.log 2>&1 &

python rad_holdout.py exp_rad_v7_strict_api_tval_s42 --label LABEL_V7_STRICT \
    --tune-file exp_rad_v7_strict_api_tval_s42/val_preds.parquet --out holdout_tval.csv

