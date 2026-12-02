ls -d exp_timeval*
for d in exp_timeval*/; do echo "== $d"; python -c "import json;c=json.load(open('${d}split_info.json'));print({k:c.get(k) for k in ['val_start','es_metric','refit_full','train_years','label_col','models']})"; cat ${d}metrics.csv; done
