# 1. the exact script the bo2 run used (each run saves a copy in code/)
ls exp_rad_v7_strict_api_bo2_s42/code/
grep -n "CPT_FAMILY\|load_cpt\|load_payor" exp_rad_v7_strict_api_bo2_s42/code/pa_exp_rad_bo.py | head

# 2. the family setting saved with the model / snapshots
grep -rho '"cpt_family": *"[^"]*"' exp_rad_v7_strict_api_bo2_s42/*.json pa_model_bo_v1/model_bo/ 2>/dev/null | sort -u
grep -rho '"payor_mode": *"[^"]*"' exp_rad_v7_strict_api_bo2_s42/*.json pa_model_bo_v1/model_bo/ 2>/dev/null | sort -u
