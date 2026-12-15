cd ~/user-default-efs/ksidhar/Global_prd_rules

# 1. clone the adaptive demo folder, remove the fill-in from the clone only
cp -rp pa_demo_adaptive pa_demo_adaptive_test
rm -f pa_demo_adaptive_test/model_bo/impute.json
ls pa_demo_adaptive_test/model_bo | grep impute      # should print nothing


# 3. run from inside the test copy
cd pa_demo_adaptive_test
python -u unseen_cpt_check.py --model-dir model_bo --limit 20000

cp ../pa_demo/check_parity.py .
