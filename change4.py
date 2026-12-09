cd ~/user-default-efs/ksidhar/Global_prd_rules
python -u - <<'EOF'
import pandas as pd, pyarrow.fs as pafs, pyarrow.parquet as pq
P="cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{y}_std.parquet"
fs=pafs.S3FileSystem(); LAB="LABEL_V7_STRICT"
print("label-like columns:", [c for c in pq.read_schema(P.format(y=2026),filesystem=fs).names if "LABEL" in c.upper()])
out=[]
for y in range(2022,2027):
    d=pd.read_parquet(P.format(y=y),columns=["FINAL_CPT","PRODUCT_NAME","PLACE_OF_SERVICE_CODE","SERVICEDATE",LAB],filesystem=fs)
    cpt=pd.to_numeric(d.FINAL_CPT.astype(str).str.replace(r"\.0$","",regex=True),errors="coerce")
    d=d[cpt.between(70010,79999)&(pd.to_datetime(d.SERVICEDATE,errors="coerce")<="2026-04-30")]
    d["y"]=pd.to_numeric(d[LAB],errors="coerce"); d=d[d.y.isin([0,1])]      # labelled lines only (ambiguous dropped)
    bl=lambda s: s.isna()|s.astype(str).str.strip().isin(["","nan","None","<NA>"])
    d["grp"]=(bl(d.PRODUCT_NAME).map({True:"product blank",False:"product present"})+" / "+
              bl(d.PLACE_OF_SERVICE_CODE).map({True:"POS blank",False:"POS present"}))
    out.append(d[["grp","y"]]); print(y, f"{len(d):,} labelled radiology lines", flush=True)
t=pd.concat(out)
s=t.groupby("grp").y.agg(lines="size",PA="sum",PA_rate="mean")
s["share"]=s.lines/s.lines.sum()
print(s.assign(PA_rate=s.PA_rate.map("{:.2%}".format),share=s.share.map("{:.1%}".format)).to_string())
EOF
