for R in prodA1 prodB; do for B in product pos both; do
  f=check_exp_rad_v7_strict_api_bo2${R}_s42_${B}.log
  if [ ! -e $f ]; then echo "not started  $R $B"
  elif grep -q "^written" $f; then echo "done         $R $B"
  else echo "running/cut  $R $B  -> $(tail -1 $f | cut -c1-80)"; fi
done; done
ls -la compare_runs_exp_rad_v7_strict_api_bo2prod*_s42.csv 2>/dev/null

tail -3 bo_plus_work/train_prodA2.log 2>/dev/null || echo "A2 not started yet"
ls ../Global_prd_rules/exp_rad_v7_strict_api_bo2prodA2_s42_primary_test/metrics.csv 2>/dev/null && echo "A2 done"
