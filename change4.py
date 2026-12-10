cd ~/user-default-efs/ksidhar/Global_prd_rules
python - <<'EOF'
import pandas as pd
d=pd.read_csv("pa_rate_by_value.csv")
bins=[-0.01,1,5,15,30,60,100.01]; lab=["<1%","1-5%","5-15%","15-30%","30-60%","60%+"]
d["band"]=pd.cut(d["PA_rate_%"],bins,labels=lab)
t=d.pivot_table(index="field",columns="band",values="lines",aggfunc="sum",fill_value=0,observed=False)
t=(100*t.div(t.sum(1),axis=0)).round(1)
t["values"]=d.groupby("field").size()
order=["CPT","diagnosis (full code)","diagnosis group (3 char)","provider NPI","payer + plan","payer","product","modifier","specialty","age band","place of service","quantity"]
print(t.reindex([o for o in order if o in t.index]).to_string())
EOF
