python teammate_check.py share/frozen_v7_api_service_scores.parquet scores/v7_api_bo_service_scores.parquet \
  --low 97.5 --eval tune,test --out teammate_check_bo_975.json
python teammate_check.py share/frozen_v7_api_service_scores.parquet scores/v7_api_bo_service_scores.parquet \
  --low 98 --eval tune,test --out teammate_check_bo_98.json
