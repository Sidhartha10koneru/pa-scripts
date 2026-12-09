python -u - <<'EOF'
import pandas as pd, pyarrow.fs as pafs
P="cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_2025_std.parquet"
d=pd.read_parquet(P,columns=["FINAL_CPT","LABEL_V7_STRICT"],filesystem=pafs.S3FileSystem())
cpt=pd.to_numeric(d.FINAL_CPT.astype(str).str.replace(r"\.0$","",regex=True),errors="coerce")
print(d.loc[cpt.between(70010,79999),"LABEL_V7_STRICT"].value_counts(dropna=False).head(10))
EOF

grep -rn "LABEL_V7_STRICT" --include=*.py . | grep -v "^./pa_demo" | head
