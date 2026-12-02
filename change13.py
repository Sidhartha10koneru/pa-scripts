python -c "import json;c=json.load(open('final_poc_v1_v7strict_20261130/run/split_info.json'));print({k:c.get(k) for k in ['val_start','es_metric','refit_full','validation','update_start','test_start','test_end']})"
grep -i -E "refit|fit .* lines|validation" final_poc_v1_v7strict_20261130/logs/*.log | head
