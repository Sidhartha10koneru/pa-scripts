cd ~/user-default-efs/ksidhar/Global_prd_rules
unzip -o pa_demo_adaptive_bundle.zip
BO=~/user-default-efs/smukesh/repos/PriorAuth_AI/roughwork/smukesh/final
API="Primary_DX SPECIALTY SERVICEPROVIDERNPI PRODUCT_NAME QUANTITY PAT_AGE"

# 1. retrain as api_bo2 (saves training history); needs the updated pa_exp_rad_bo.py
RAD_SCRIPT=pa_exp_rad_bo.py PA_BO_CODE=$BO RUN_TAG=api_bo2 CORE_FEATS="$API" LABELS=LABEL_V7_STRICT bash run_rad.sh > run_bo2.log 2>&1
# 2. same predictions as api_bo?
python -c "import pandas as pd; a=pd.read_parquet('exp_rad_v7_strict_api_bo_s42/test_preds.parquet'); b=pd.read_parquet('exp_rad_v7_strict_api_bo2_s42/test_preds.parquet'); c=[x for x in a.columns if x.startswith('p_')][0]; print('max diff', (a[c]-b[c]).abs().max())"
# 3. copy of his code
mkdir -p pa_demo_adaptive/bo_code && cp -r $BO/shared_code pa_demo_adaptive/bo_code/
# 4. evidence
python -u pa_demo_adaptive/rolling_refresh.py --run exp_rad_v7_strict_api_bo2_s42 --bo-code pa_demo_adaptive/bo_code


mkdir -p pa_demo_adaptive/model_bo
cp exp_rad_v7_strict_api_bo2_s42/models/lgb_ctx_full.txt exp_rad_v7_strict_api_bo2_s42/models/lgb_ctx_full_categories.json pa_demo_adaptive/model_bo/
cp -r exp_rad_v7_strict_api_bo2_s42/backoff_rolling pa_demo_adaptive/model_bo/lookups
streamlit run pa_demo_adaptive/adaptive_app.py --server.port 8502 --server.headless true \
  --server.enableCORS false --server.enableXsrfProtection false
