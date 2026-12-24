cd bo_plus_work && nohup sh -c 'PA_PRODUCT_MODE=keep python -u train_bo_plus.py --ref ../exp_rad_v7_strict_api_bo2_s42 --out ../exp_rad_v7_strict_api_bo2prodA2_s42 --family rad_family_v2 --patch product_fix > train_prodA2.log 2>&1' > /dev/null 2>&1 & cd ..

grep -n "product_fix" bo_plus_work/train_prodA2.log
