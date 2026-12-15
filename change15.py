# check the bo_code folder came along with the copy
ls bo_code

# point the script at it
sed -i 's/PAPredictorBO(a.model_dir)/PAPredictorBO(a.model_dir, bo_code="bo_code")/' unseen_cpt_check.py
grep -n "PAPredictorBO(" unseen_cpt_check.py      # should now show bo_code="bo_code"

# rerun (keep --run, it fixed the earlier file-not-found error)
python -u unseen_cpt_check.py \
  --run ../final_poc_v1_v7strict_20261130/run \
  --model-dir model_bo \
  --limit 20000


pa_model_bo_v1/
  pa_predict.py, pa_predict_bo.py   ← predictor; imports only from this folder
  adaptive_app.py, whatif.py, …     ← demo app
  model_bo/                         ← model, categories, cut-offs, history snapshots
  bo_code/                          ← teammate's back-off code
  tools/                            ← checks (field_check, unseen_cpt_check, …)
  README.md                         ← how to run, what's inside

bash make_bo_package.s

cd pa_model_bo_v1
python -u tools/unseen_cpt_check.py --run ../final_poc_v1_v7strict_20261130/run --model-dir model_bo --limit 20000
