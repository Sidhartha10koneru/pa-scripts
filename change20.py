python rad_holdout.py exp_rad_v7_strict_api_s42 --label LABEL_V7_STRICT --low-recall 0.97 --out holdout_3way_frozen.csv


python rad_holdout.py exp_rad_v7_strict_api_tval_s42 --label LABEL_V7_STRICT --low-recall 0.97 \
    --tune-file exp_rad_v7_strict_api_tval_s42/val_preds.parquet --out holdout_3way_tval.csv
