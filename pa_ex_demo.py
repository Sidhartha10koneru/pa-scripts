cd ~/user-default-efs/ksidhar/Global_prd_rules
python - <<'EOF'
import sys, pandas as pd, pyarrow.fs as pafs
sys.path.insert(0, "pa_demo"); sys.path.insert(0, "pa_demo_adaptive")
from pa_predict_bo import PAPredictorBO
t = pd.read_parquet("final_poc_v1_v7strict_20261130/run/test_preds.parquet")
t = t.loc[:, ~t.columns.duplicated()]
pc = [c for c in t.columns if c.startswith("p_")][0]
pick = t[(t.y == 1) & (t[pc] >= 0.9085)].sample(8, random_state=7)          # true PA, flagged by frozen
cols = ["FINAL_CPT","FINAL_MODIFIERS","PLACE_OF_SERVICE_CODE","PAYOR","PLAN","Primary_DX","SPECIALTY",
        "SERVICEPROVIDERNPI","PRODUCT_NAME","QUANTITY"]
raw = pd.read_parquet("cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_2026_std.parquet",
                      columns=cols, filesystem=pafs.S3FileSystem())
r = raw.iloc[pick.SRC_ROW.astype(int).values].reset_index(drop=True)
m = PAPredictorBO("pa_demo_adaptive/model_bo", "pa_demo_adaptive/bo_code")
for i, x in r.iterrows():
    rec = x.to_dict(); a = m.predict_one(rec)
    print(f"CPT {x.FINAL_CPT:6} | {str(x.PAYOR)[:32]:32} | {str(x.PLAN)[:32]:32} | true PA | frozen {pick[pc].iloc[i]:.3f} | adaptive {a['score']:.3f} {a['decision']}")
EOF
