cd ~/user-default-efs/ksidhar/Global_prd_rules
python -c "import zipfile; zipfile.ZipFile('demo_update_1209.zip').extractall('.')"
cp pa_demo/{pa_predict.py,streamlit_app.py} ../pa_demo_share/pa_demo/
cp pa_demo_adaptive/{pa_predict_bo.py,adaptive_app.py,list_examples.py} ../pa_demo_share/pa_demo_adaptive/
ls ../pa_demo_share/pa_demo/model/impute.json ../pa_demo_share/pa_demo_adaptive/model_bo/impute.json


cd ../pa_demo_share
python - <<'EOF'
import sys; sys.path[:0]=['pa_demo_adaptive','pa_demo']
from pa_predict import PAPredictor
from pa_predict_bo import PAPredictorBO
L='pa_demo_adaptive/model_bo'; bo=PAPredictorBO(L,'pa_demo_adaptive/bo_code',lookup_dir=L+'/lookups')
fz=PAPredictor('pa_demo/model')
rec={'cpt':'72197','payer':'OXFORD HEALTH PLANS','plan':'OXFORD FREEDOM','product':'OXFORD FREEDOM','pos':'11',
     'specialty':'Radiology','primary_dx':'N40.0','quantity':1,'age':65}
for name,m in [('adaptive',bo),('frozen',fz)]:
    for p in ['OXFORD FREEDOM',None]:
        r=m.predict_one(dict(rec,product=p)); print(f"{name:<9} product={str(p):<15} {r['score']:.3f} {r['decision']}")
EOF


cd ~/user-default-efs/ksidhar
find pa_demo_share -name __pycache__ -prune -exec rm -rf {} +
rm -f pa_demo_local.zip
python -c "import shutil; shutil.make_archive('pa_demo_local','zip','pa_demo_share')" && ls -lh pa_demo_local.zip

cd ~/Downloads
unzip -o pa_demo_local.zip -d pa_demo_local
cd pa_demo_local && source .venv/bin/activate
bash run_local.sh adaptive
