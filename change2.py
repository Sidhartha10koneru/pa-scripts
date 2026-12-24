echo "== running"; ps aux | grep -v grep | grep -oE "product_missing_check.py[^>]*|compare_runs.py[^>]*" || echo "   nothing running"
echo "== A2 checks"
for B in product pos both; do f=check_exp_rad_v7_strict_api_bo2prodA2_s42_${B}.log
  if [ ! -e $f ]; then s="not started"; elif grep -q "^written" $f; then s="done"; elif grep -qi "error\|traceback\|can't open" $f; then s="FAILED"; else s="running"; fi
  printf "   %-12s %s\n" "$s" "$B"; done
[ -e compare_runs_exp_rad_v7_strict_api_bo2prodA2_s42.csv ] && echo "   done         compare" || echo "   pending      compare"
