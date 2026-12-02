python -c "
import json,pandas as pd
d=json.load(open('teammate_check.json'))
rows={k.split('/')[-1].replace('_service_scores.parquet','').replace('::score_',' | '):{'t_flag':v['t_flag'],'t_low':v['t_low'],**v['decisions'],**{'do_'+a:b for a,b in v['decided_only'].items() if a!='confusion_matrix'},**{'do_'+a:b for a,b in v['decided_only']['confusion_matrix'].items()}} for k,v in d.items()}
pd.set_option('display.width',250);print(pd.DataFrame(rows).round(4).to_string())"
