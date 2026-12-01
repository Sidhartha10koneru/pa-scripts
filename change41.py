python -c "
import pandas as pd
for l in ['cpt','payer','plan']:
    t=pd.read_csv(f'rad_mix_trend/{l}_top.csv',index_col=0).sort_values('PA',ascending=False).head(10)
    t['share_of_PA']=(t.PA/123327).round(3); t.index=[str(i)[:45] for i in t.index]
    print('==',l); print(t[['services','PA','PA_rate','share_of_PA']].to_string())"
