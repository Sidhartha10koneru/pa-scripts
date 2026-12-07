cd ~/user-default-efs/ksidhar/Global_prd_rules
python -c "
import pandas as pd
t=pd.read_parquet('pa_demo_adaptive/model_bo/lookups/backoff_lookup_2026-08-01.parquet')
print('rows', len(t), '| cpts', t.cpt.nunique(), '| payors', t.payor.nunique(), '| payor families', t.payor_family.nunique())
print(t[['payor','payor_family']].drop_duplicates().sample(15, random_state=1).to_string(index=False))
"
