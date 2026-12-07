cd ~/user-default-efs/ksidhar/Global_prd_rules

# 1. the model files Raghu needs, copied (frozen folder untouched)
mkdir -p pa_demo/model
cp final_poc_v1_v7strict_20261130/run/models/lgb_ctx_full.txt \
   final_poc_v1_v7strict_20261130/run/models/lgb_ctx_full_categories.json pa_demo/model/
sha256sum pa_demo/model/* > pa_demo/model/SHA256SUMS

# 2. drop-down values for his app
python pa_demo/pa_predict.py --model-dir pa_demo/model --export-vocab pa_demo/vocab.json

# 3. spot check: scores must equal expected_score in demo_cases.json
python pa_demo/pa_predict.py --model-dir pa_demo/model --json demo_cases.json | grep -E '"score"|"decision"' | head -8
grep -E '"expected_score"|"expected_decision"' demo_cases.json | head -8

# 4. optional: try the reference app (pip install streamlit if needed)
streamlit run pa_demo/streamlit_app.py --server.port 8501 -- --model-dir pa_demo/model --cases demo_cases.json
