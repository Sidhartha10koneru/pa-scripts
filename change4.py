cd ~/user-default-efs/ksidhar/Global_prd_rules
python -c "
import pandas as pd, numpy as np
for name,f in [('API fields V7 strict','share/frozen_v7_api'),('API V7 strict + back-off','scores/v7_api_bo')]:
    s=pd.read_parquet(f+'_service_scores.parquet')
    for sc,lab in [('score_max','Highest line'),('score_primary','Primary line')]:
        y=s.y.values.astype(bool); p=s[sc].values
        t=np.sort(p[y])[::-1][int(np.ceil(0.85*y.sum()))-1]
        f_=p>=t; tp=(f_&y).sum(); fp=(f_&~y).sum(); fn=(~f_&y).sum(); tn=(~f_&~y).sum()
        print(f'{name:26s} {lab:13s} {t:.4f} {tp:6,} {fp:6,} {fn:6,} {tn:8,} {tp/(tp+fp):6.1%} {tp/y.sum():6.1%}')
"
