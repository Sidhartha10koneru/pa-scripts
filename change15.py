# 1. export our service-level scores (May / Jun–Jul for the frozen model; Feb–Apr / May–Jul for time-validation)
python export_service_scores.py exp_rad_v7_strict_api_s42 --out share/frozen_v7_api_service_scores.parquet
python export_service_scores.py exp_rad_v7_strict_api_tval_s42 --tune-file exp_rad_v7_strict_api_tval_s42/val_preds.parquet \
    --out share/tval_v7_api_service_scores.parquet

# 2. his functions on our scores
python teammate_check.py share/frozen_v7_api_service_scores.parquet share/tval_v7_api_service_scores.parquet --low 97
