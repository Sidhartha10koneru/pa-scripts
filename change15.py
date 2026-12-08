cd ~/user-default-efs/ksidhar/pa_demo_share
ls pa_demo_adaptive/model_bo pa_demo_adaptive/model_bo/lookups pa_demo_adaptive/bo_code/shared_code | head -30   # model, lookups (incl. history_all.parquet), teammate's code
bash run_demo.sh adaptive          # should start on 8502; open the proxy URL, Predict once, then Ctrl+C
