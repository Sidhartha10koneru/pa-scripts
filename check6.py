R=exp_rad_v7_strict_api_bo2prodA1v_s42
for B in product both; do echo "== $B"; tail -1 check_${R}_${B}.log | cut -c1-40; grep -A3 "scoring  *AUC_PR" check_${R}_${B}.log; grep "decision changed" check_${R}_${B}.log; done
echo "== compare vs v2"; sed -n '1,14p' compare_${R}.log | cut -c1-230
