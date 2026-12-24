grep -E "^(OK|FAIL)|ALL CHECKS|SOME CHECKS" build_bo_v3.log

nohup sh -c 'R=exp_rad_v7_strict_api_bo2prodA1v_s42; for B in product both; do python -u bo_plus_work/product_missing_check.py --model-run $R --blank $B > check_${R}_${B}.log 2>&1; done; python -u compare_runs.py --old exp_rad_v7_strict_api_bo2rule_s42 --new $R > compare_${R}.log 2>&1' > /dev/null 2>&1 &
