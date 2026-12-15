# 1. work folder = copy of the exact training code the demo run used (+ its two imports)
mkdir bo_plus_work
cp exp_rad_v7_strict_api_bo2_s42/code/*.py bo_plus_work/
cp pa_exp_rad.py pa_exp_cat.py bo_plus_work/


# 3. dry run: shows the command it will use, trains nothing
cd bo_plus_work
python -u train_bo_plus.py --ref ../exp_rad_v7_strict_api_bo2_s42 --out ../exp_rad_v7_strict_api_bo2plus_s42 --dry-run

# 4. train in the background (same duration as the original back-off run)
nohup python -u train_bo_plus.py --ref ../exp_rad_v7_strict_api_bo2_s42 --out ../exp_rad_v7_strict_api_bo2plus_s42 > train_bo_plus.log 2>&1 &
tail -f train_bo_plus.log        # Ctrl+C stops watching, not the training
