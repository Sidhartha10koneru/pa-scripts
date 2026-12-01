python rad_holdout.py exp_rad_v7_strict_api_tval_s42 --label LABEL_V7_STRICT \
    --tune-file exp_rad_v7_strict_api_tval_s42/val_preds.parquet --out holdout_tval.csv

python -c "import json;a=sorted(json.load(open('exp_rad_v7_strict_api_s42/models/lgb_ctx_full_categories.json')));b=sorted(json.load(open('exp_rad_v7_strict_api_tval_s42/models/lgb_ctx_full_categories.json')));print('same' if a==b else (a,b))"
