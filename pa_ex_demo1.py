python - <<'EOF'
import sys, json, re, pandas as pd, pyarrow.fs as pafs
sys.path.insert(0, "pa_demo"); sys.path.insert(0, "pa_demo_adaptive")
from pa_predict_bo import PAPredictorBO
t = pd.read_parquet("final_poc_v1_v7strict_20261130/run/test_preds.parquet"); t = t.loc[:, ~t.columns.duplicated()]
pc = [c for c in t.columns if c.startswith("p_")][0]
pick = t[(t.y == 1) & (t[pc] >= 0.9085)].sample(8, random_state=7)
cols = ["FINAL_CPT","FINAL_MODIFIERS","PLACE_OF_SERVICE_CODE","PAYOR","PLAN","Primary_DX","SPECIALTY",
        "SERVICEPROVIDERNPI","PRODUCT_NAME","QUANTITY","BIRTH_DATE","SERVICEDATE"]
raw = pd.read_parquet("cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_2026_std.parquet",
                      columns=cols, filesystem=pafs.S3FileSystem())
r = raw.iloc[pick.SRC_ROW.astype(int).values].reset_index(drop=True)
m = PAPredictorBO("pa_demo_adaptive/model_bo", "pa_demo_adaptive/bo_code")
txt = lambda v: None if pd.isna(v) else re.sub(r"^(\d+)\.0+$", r"\1", str(v))
out = []
for i, x in r.iterrows():
    dob, dos = pd.to_datetime(x.BIRTH_DATE), pd.to_datetime(x.SERVICEDATE)
    age = int(min(90, dos.year - dob.year - ((dos.month, dos.day) < (dob.month, dob.day))))
    inp = {"cpt": txt(x.FINAL_CPT), "modifier": txt(x.FINAL_MODIFIERS), "pos": txt(x.PLACE_OF_SERVICE_CODE),
           "payer": txt(x.PAYOR), "plan": txt(x.PLAN), "primary_dx": txt(x.Primary_DX), "specialty": txt(x.SPECIALTY),
           "provider_npi": txt(x.SERVICEPROVIDERNPI), "product": txt(x.PRODUCT_NAME), "quantity": txt(x.QUANTITY), "age": age}
    a = m.predict_one(inp)
    print(f"CPT {inp['cpt']:6} | {str(inp['payer'])[:30]:30} | {str(inp['plan'])[:30]:30} | adaptive {a['score']:.3f} {a['decision']}")
    if a["decision"] == "PA required":
        out.append({"case": "PA required", "input": inp, "true_label": 1})
json.dump(out, open("pa_demo_adaptive/model_bo/lookups/pa_required_cases.json", "w"), indent=1)
print(len(out), "saved -> pa_demo_adaptive/model_bo/lookups/pa_required_cases.json")
EOF
