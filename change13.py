cd ~/user-default-efs/ksidhar/pa_demo_share
python - <<'EOF'
import sys; sys.path[:0]=['pa_demo_adaptive','pa_demo']
from pa_predict_bo import PAPredictorBO
L='pa_demo_adaptive/model_bo'; m=PAPredictorBO(L,'pa_demo_adaptive/bo_code',lookup_dir=L+'/lookups')
rec={'cpt':'72197','payer':'OXFORD HEALTH PLANS','plan':'OXFORD FREEDOM','product':'OXFORD FREEDOM','pos':'11',
     'specialty':'Radiology','primary_dx':'N40.0','quantity':1,'age':65,'modifier':''}
prods=[None,'OXFORD FREEDOM']+[p for p in m.vocab().get('product',[]) if p!='OXFORD FREEDOM'][:12]
for p in prods:
    r=m.predict_one(dict(rec,product=p)); print(f"{str(p)[:35]:<35} {r['score']:.3f}  {r['decision']}")
EOF
