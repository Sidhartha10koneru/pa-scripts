TRAIN_YEARS="2025 2026" CORE_FEATS="Primary_DX SPECIALTY SERVICEPROVIDERNPI PRODUCT_NAME QUANTITY PAT_AGE" \
  RUN_TAG=api LABELS=LABEL_V6_PAX nohup bash run_rad.sh > run_rad_api_y2025.log 2>&1 &

  python rad_score.py rad_api=exp_rad_v6_pax_api_s42 rad_api_y2025=exp_rad_v6_pax_y2025_api_s42 --out rad_scores_api_y2025.csv
