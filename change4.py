PA_PRODUCT_MODE=learn python -u train_bo_plus.py --ref ../exp_rad_v7_strict_api_bo2_s42 --out ../exp_rad_v7_strict_api_bo2prodA1_s42 --family rad_family_v2 --patch product_fix --dry-run

nohup sh -c 'PA_PRODUCT_MODE=learn python -u train_bo_plus.py --ref ../exp_rad_v7_strict_api_bo2_s42 --out ../exp_rad_v7_strict_api_bo2prodA1_s42 --family rad_family_v2 --patch product_fix > train_prodA1.log 2>&1 && PA_PRODUCT_MODE=none python -u train_bo_plus.py --ref ../exp_rad_v7_strict_api_bo2_s42 --out ../exp_rad_v7_strict_api_bo2prodB_s42 --family rad_family_v2 --patch product_fix > train_prodB.log 2>&1' > /dev/null 2>&1 &

for R in exp_rad_v7_strict_api_bo2prodA1_s42 exp_rad_v7_strict_api_bo2prodB_s42; do
  for B in product pos both; do python -u bo_plus_work/product_missing_check.py --model-run $R --blank $B > check_${R}_${B}.log 2>&1; done
  python -u compare_runs.py --old exp_rad_v7_strict_api_bo2rule_s42 --new $R > compare_${R}.log 2>&1
done

