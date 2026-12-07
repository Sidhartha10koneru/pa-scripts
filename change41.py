cd ~/user-default-efs/ksidhar/Global_prd_rules
unzip -o pa_demo_adaptive_bundle.zip
python -u pa_demo_adaptive/whatif.py --cases demo_cases.json pa_demo_adaptive/model_bo/lookups/bo_demo_cases.json --n 20 --max 2
streamlit run pa_demo_adaptive/adaptive_app.py --server.port 8502 --server.headless true \
  --server.enableCORS false --server.enableXsrfProtection false
