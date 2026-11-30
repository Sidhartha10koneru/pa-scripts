RUN=exp_rad_v6_pax_api_s42 TAG=poc_v1_v6pax \
  HEADLINE="Label LABEL_V6_PAX, 142,716 services, 10,784 PA. 85% recall: highest line TP 9,166 FP 2,956 = 75.6%; primary line FP 2,336 = 79.7%. 89.5% recall: highest 73.5%, primary 78.3%" \
  SCORES="rad_scores_api.csv rad_scores_ablate.csv rad_scores_api_labels.csv" bash freeze_model.sh

RUN=exp_rad_v7_strict_api_s42 TAG=poc_v1_v7strict \
  HEADLINE="Label LABEL_V7_STRICT, 142,716 services, 10,826 PA. 85% recall: highest line TP 9,202 FP 3,044 = 75.1%; primary line FP 2,406 = 79.3%. 89.5% recall: highest 72.9%, primary 77.7%" \
  SCORES="rad_scores_api_labels.csv" LOGS="logs_rad/exp_rad_v7_strict_api_s42.log run_rad_api_v7.log" bash freeze_model.sh
