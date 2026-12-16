cd ~/user-default-efs/ksidhar/Global_prd_rules/bo_plus_work
python -u family_rule_check.py \
  --bo-code /home/sagemaker-user/user-default-efs/smukesh/repos/PriorAuth_AI/roughwork/smukesh/final \
  --history ../exp_rad_v7_strict_api_bo2_s42/backoff/training_history.parquet \
  --uhc ../pa_model_bo_v1/uhc_unknown_cpt_scores.csv
