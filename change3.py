R=exp_rad_v7_strict_api_bo2prodA2_s42
for B in product pos both; do echo "== $B"; grep -A3 "scoring  *AUC_PR" check_${R}_${B}.log; grep "decision changed" check_${R}_${B}.log; done
sed -n '1,14p' compare_${R}.log | cut -c1-230
