cd ~/user-default-efs/ksidhar/Global_prd_rules

# 1. did his back-off run as intended?
grep -E "PA_BO|families|backoff features|history|lookup" logs_rad/exp_rad_v7_strict_api_bo_s42.log | head
python -c "import lightgbm as lgb; m=lgb.Booster(model_file='exp_rad_v7_strict_api_bo_s42/models/lgb_ctx_full.txt'); \
print([n for n in m.feature_name() if n.startswith('bo_')]); \
print(sorted(zip(m.feature_importance('gain').round(), m.feature_name()), reverse=True)[:12])"

# 2. score it exactly like the deck
python export_service_scores.py exp_rad_v7_strict_api_bo_s42 --out scores/v7_api_bo_service_scores.parquet
python teammate_check.py share/frozen_v7_api_service_scores.parquet scores/v7_api_bo_service_scores.parquet \
  --low 97 --eval tune,test --out teammate_check_bo.json
python -c "
import pandas as pd; from sklearn.metrics import average_precision_score as ap
for f in ['share/frozen_v7_api','scores/v7_api_te','scores/v7_api_bo']:
    s=pd.read_parquet(f+'_service_scores.parquet')
    print(f.split('/')[-1].ljust(16), *[f'{w}: AP {ap(x.y,x.score_primary):.4f}' for w,x in [('May-Jul',s),('Jun-Jul',s[s.set=='test'])]])
"
