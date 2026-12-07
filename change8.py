cd ~/user-default-efs/ksidhar/Global_prd_rules
unzip -o pa_demo_adaptive_bundle.zip

# 1. re-run the evidence once more: it now also saves history_all.parquet (a few minutes)
python -u pa_demo_adaptive/rolling_refresh.py --run exp_rad_v7_strict_api_bo2_s42 --bo-code pa_demo_adaptive/bo_code

# 2. set up the model folder for the app
mkdir -p pa_demo_adaptive/model_bo
cp exp_rad_v7_strict_api_bo2_s42/models/lgb_ctx_full.txt exp_rad_v7_strict_api_bo2_s42/models/lgb_ctx_full_categories.json pa_demo_adaptive/model_bo/
rm -rf pa_demo_adaptive/model_bo/lookups && cp -r exp_rad_v7_strict_api_bo2_s42/backoff_rolling pa_demo_adaptive/model_bo/lookups

# 3. find cases where adding PA claims flips the decision
python -u pa_demo_adaptive/whatif.py --cases demo_cases.json pa_demo_adaptive/model_bo/lookups/bo_demo_cases.json --n 20
