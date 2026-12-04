cd ~/user-default-efs/ksidhar/Global_prd_rules
API="Primary_DX SPECIALTY SERVICEPROVIDERNPI PRODUCT_NAME QUANTITY PAT_AGE"
for cfg in "mc5:PA_MIN_COUNT=5" "te:PA_TE=all" "te_mc5:PA_TE=all PA_MIN_COUNT=5"; do
  tag=${cfg%%:*}; envs=${cfg#*:}
  env $envs RAD_SCRIPT=pa_exp_rad_te.py RUN_TAG=api_$tag CORE_FEATS="$API" LABELS=LABEL_V7_STRICT bash run_rad.sh
done > run_te.log 2>&1 &

python payer_drift.py --payer "MVP"
