rm -rf ../exp_rad_v7_strict_api_bo2prodA1v_s42 ../exp_rad_v7_strict_api_bo2prodA1v_s42_primary_test

grep -c "in-range lines only" product_fix.py

nohup sh -c 'PA_PRODUCT_MODE=learn python -u train_bo_plus.py --ref ../exp_rad_v7_strict_api_bo2_s42 --out ../exp_rad_v7_strict_api_bo2prodA1v_s42 --family rad_family_v2 --patch product_fix > train_prodA1v.log 2>&1' > /dev/null 2>&1 &

grep -n "TEST" train_prodA1v.log | tail -1

