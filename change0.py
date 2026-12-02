cd final_poc_v1_v7strict_20261130/code && python ../../check_against_efs.py; cd ../..

mkdir -p poc_v1_eval && cp rad_holdout.py rad_mix_trend.py pa_exp_rad_val.py run_rad.sh label_eda.py poc_v1_eval/ && sha256sum poc_v1_eval/* > poc_v1_eval/SHA256SUMS.txt && chmod -R a-w poc_v1_eval
