echo "== running now"; ps aux | grep -v grep | grep -oE "product_missing_check.py[^>]*|train_bo_plus.py.*--out [^ ]*" || echo "   nothing running"
echo "== checks"
for f in check_v2_{product,pos,both}.log check_exp_rad_v7_strict_api_bo2prod{A1,B}_s42_{product,pos,both}.log; do
  if [ ! -e $f ]; then s="not started"; elif grep -q "^written" $f; then s="done"; elif grep -qi "error\|traceback\|can't open" $f; then s="FAILED"; else s="running"; fi
  printf "   %-12s %s\n" "$s" "$f"
done
echo "== A2 training"
if [ -e exp_rad_v7_strict_api_bo2prodA2_s42_primary_test/metrics.csv ]; then echo "   done"
else echo "   not finished -> $(tail -1 bo_plus_work/train_prodA2.log 2>/dev/null | cut -c1-100)"; fi

for f in check_v2_*.log check_*prodA1*_*.log check_*prodB*_*.log; do echo "== $f"; grep -A3 "scoring  *AUC_PR" $f; grep "decision changed" $f; done
