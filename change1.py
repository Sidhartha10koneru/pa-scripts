PYTHONPATH=. python -u tools/unseen_cpt_check.py \
  --run ../final_poc_v1_v7strict_20261130/run \
  --model-dir model_bo \
  --limit 20000

sed -i 's/PAPredictorBO(a.model_dir)/PAPredictorBO(a.model_dir, bo_code="bo_code")/' tools/unseen_cpt_check.py
