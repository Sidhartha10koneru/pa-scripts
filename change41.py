nohup sh -c 'PA_PRODUCT_MODE=keep python -u train_bo_plus.py --ref ../exp_rad_v7_strict_api_bo2_s42 --out ../exp_rad_v7_strict_api_bo2prodA2_s42 --family rad_family_v2 --patch product_fix > train_prodA2.log 2>&1' > /dev/null 2>&1 &

cd ..
nohup sh -c 'for R in exp_rad_v7_strict_api_bo2prodA1_s42 exp_rad_v7_strict_api_bo2prodB_s42; do
  for B in product pos both; do python -u bo_plus_work/product_missing_check.py --model-run $R --blank $B > check_${R}_${B}.log 2>&1; done
  python -u compare_runs.py --old exp_rad_v7_strict_api_bo2rule_s42 --new $R > compare_${R}.log 2>&1; cp compare_runs.csv compare_runs_${R}.csv
done' > /dev/null 2>&1 &


for f in check_*prodA1*_*.log check_*prodB*_*.log; do echo "== $f"; grep -A3 "scoring  *AUC_PR" $f; grep "decision changed" $f; done

