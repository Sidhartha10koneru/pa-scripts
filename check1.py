nohup sh -c 'PA_PRODUCT_MODE=learn python -u train_bo_plus.py --ref ../exp_rad_v7_strict_api_bo2_s42 --out ../exp_rad_v7_strict_api_bo2prodA1v_s42 --family rad_family_v2 --patch product_fix > train_prodA1v.log 2>&1' > /dev/null 2>&1 &

grep -n "product_fix" train_prodA1v.log


nohup python -u bo_plus_work/build_bo_v3.py > build_bo_v3.log 2>&1 &
tail -30 build_bo_v3.log

python -u bo_plus_work/product_missing_check.py --model-run exp_rad_v7_strict_api_bo2prodA1v_s42 --blank both > check_A1v_both.log 2>&1; grep -A3 "scoring  *AUC_PR" check_A1v_both.log; grep "decision changed" check_A1v_both.log
