ls final_poc_v1_v7strict_20261130/run/
python -c "import pandas as pd;t=pd.read_parquet('final_poc_v1_v7strict_20261130/run/test_preds.parquet');print(len(t));print(list(t.columns))"
