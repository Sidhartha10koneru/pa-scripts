cd ~/user-default-efs/ksidhar/Global_prd_rules
python -u - <<'EOF'
import pandas as pd, pyarrow.fs as pafs
P="cli-ml-data-prod/datalake/ai-prior-auth/09282026/std_data_v8_draft/ai_prior_auth_09282026_v3_{y}_std.parquet"
fs=pafs.S3FileSystem(); LAB="LABEL_V7_STRICT"
bl=lambda s: s.isna()|s.astype(str).str.strip().isin(["","nan","None","<NA>"])
out=[]
for y in range(2022,2027):
    d=pd.read_parquet(P.format(y=y),columns=["FINAL_CPT","PRODUCT_NAME","PLACE_OF_SERVICE_CODE","SERVICEDATE",LAB],filesystem=fs)
    cpt=pd.to_numeric(d.FINAL_CPT.astype(str).str.replace(r"\.0$","",regex=True),errors="coerce")
    d=d[cpt.between(70010,79999)&(pd.to_datetime(d.SERVICEDATE,errors="coerce")<="2026-04-30")]
    d["y"]=d[LAB].astype(str).str.strip().str.upper().map({"TRUE":1,"FALSE":0})   # AMBIGUOUS -> dropped
    d=d.dropna(subset=["y"])
    d["grp"]=(bl(d.PRODUCT_NAME).map({True:"product blank",False:"product present"})+" / "+
              bl(d.PLACE_OF_SERVICE_CODE).map({True:"POS blank",False:"POS present"}))
    out.append(d[["grp","y"]]); print(y, f"{len(d):,} labelled radiology lines", flush=True)
t=pd.concat(out)
s=t.groupby("grp").y.agg(lines="size",PA="sum",PA_rate="mean")
s["share"]=s.lines/s.lines.sum()
s["PA"]=s.PA.astype(int)
print(s.assign(PA_rate=s.PA_rate.map("{:.2%}".format),share=s.share.map("{:.1%}".format)).to_string())
EOF
