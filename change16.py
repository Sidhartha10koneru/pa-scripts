CORE_FEATS="Primary_DX SPECIALTY SERVICEPROVIDERNPI PRODUCT_NAME QUANTITY PAT_AGE" RUN_TAG=api LABELS=LABEL_V7_STRICT \
  nohup bash run_rad.sh > run_rad_api_v7.log 2>&1 &


  python rad_score.py api_v6pax=exp_rad_v6_pax_api_s42 api_v7strict=exp_rad_v7_strict_api_s42 --out rad_scores_api_labels.csv

  RUN=exp_rad_v6_pax_api_s42 TAG=poc_v1_v6pax \
  HEADLINE="85% recall: highest line 75.6% (FP 2,956) | primary line 79.7% (FP 2,336)" bash freeze_model.sh
RUN=exp_rad_v7_strict_api_s42 TAG=poc_v1_v7strict \
  HEADLINE="<numbers from step 2>" LOGS="logs_rad/exp_rad_v7_strict_api_s42.log run_rad_api_v7.log" bash freeze_model.sh

  
