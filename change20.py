mkdir -p share
cp final_poc_v1_v7strict_20261130/run/test_preds.parquet share/frozen_v7_api_test_preds.parquet
ls -la share/


~/user-default-efs/ksidhar/Global_prd_rules/share/frozen_v7_api_test_preds.parquet


The file: share/frozen_v7_api_test_preds.parquet, 161,607 claim lines, May–Jul 2026. This is the frozen PoC model, trained up to April 2026.
Key columns:
p_lgb_ctx_full = model score
y = V7 strict line label (1 = PA)
FILING_ORDER_C / IS_PRIMARY = primary or secondary claim
SRC_ROW + SRC_YEAR = row in the 2026 source parquet
Building services: group by CSN + FINAL_CPT. The service label is 1 if any line is 1. The score is the max over lines (max score line), or the max over primary lines with fallback to the overall max (primary line).
To match our numbers: choose the cut-offs on May services and report on Jun–Jul. Or use share/frozen_v7_api_service_scores.parquet, which already has the services built and the set column.
