cd ~/user-default-efs/ksidhar/Global_prd_rules
mkdir -p scores
for t in mc5 te te_mc5; do
  python export_service_scores.py exp_rad_v7_strict_api_${t}_s42 --out scores/v7_api_${t}_service_scores.parquet
done
python teammate_check.py share/frozen_v7_api_service_scores.parquet scores/v7_api_{mc5,te,te_mc5}_service_scores.parquet \
  --low 97 --eval tune,test --out teammate_check_te.json
python teammate_check.py share/frozen_v7_api_service_scores.parquet scores/v7_api_{mc5,te,te_mc5}_service_scores.parquet \
  --low 97 --eval test --out teammate_check_te_junjul.json
python -c "
import pandas as pd; from sklearn.metrics import average_precision_score as ap
for f in ['share/frozen_v7_api','scores/v7_api_mc5','scores/v7_api_te','scores/v7_api_te_mc5']:
    s=pd.read_parquet(f+'_service_scores.parquet')
    print(f.split('/')[-1].ljust(16), *[f'{w}: AP {ap(x.y,x.score_primary):.4f}' for w,x in [('May-Jul',s),('Jun-Jul',s[s.set=='test'])]])
"
