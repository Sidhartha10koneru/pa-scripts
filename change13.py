python check_parity.py --run final_poc_v1_v7strict_20261130/run --cases 3
python pa_predict.py --model-dir final_poc_v1_v7strict_20261130/run/models --export-vocab vocab.json
streamlit run streamlit_app.py --server.port 8501 -- --model-dir final_poc_v1_v7strict_20261130/run/models
