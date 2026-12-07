
cd ~/user-default-efs/ksidhar/Global_prd_rules
BO=~/user-default-efs/smukesh/repos/PriorAuth_AI/roughwork/smukesh/final
ls $BO/shared_code/add_features.py $BO/shared_code/backoff_features.py $BO/shared_code/backoff_lookup.py
API="Primary_DX SPECIALTY SERVICEPROVIDERNPI PRODUCT_NAME QUANTITY PAT_AGE"
RAD_SCRIPT=pa_exp_rad_bo.py PA_BO_CODE=$BO RUN_TAG=api_bo CORE_FEATS="$API" LABELS=LABEL_V7_STRICT \
  nohup bash run_rad.sh > run_bo.log 2>&1 &
