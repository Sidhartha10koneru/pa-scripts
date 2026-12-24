R=exp_rad_v7_strict_api_bo2prodA1v_s42
for B in product both; do echo "== $B"; tail -3 check_${R}_${B}.log; done
tail -3 compare_${R}.log
