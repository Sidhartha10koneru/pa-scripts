cd ~/user-default-efs/ksidhar/pa_demo_share
python - <<'EOF'
import sys; sys.path[:0]=['pa_demo_adaptive','pa_demo']
from pa_predict_bo import PAPredictorBO
L='pa_demo_adaptive/model_bo'; m=PAPredictorBO(L,'pa_demo_adaptive/bo_code',lookup_dir=L+'/lookups')
rec={'cpt':'72197','payer':'OXFORD HEALTH PLANS','plan':'OXFORD FREEDOM','product':'OXFORD FREEDOM','pos':'11',
     'specialty':'Radiology','primary_dx':'N40.0','quantity':1,'age':65,'modifier':''}
allp=m.vocab()['PRODUCT_NAME']; print(len(allp),'products in vocab')
prods=[None]+[p for p in allp if 'OXFORD' in str(p).upper()]+[p for p in allp if 'OXFORD' not in str(p).upper()][:15]
for p in prods:
    r=m.predict_one(dict(rec,product=p)); print(f"{str(p)[:40]:<40} {r['score']:.3f}  {r['decision']}")
EOF
