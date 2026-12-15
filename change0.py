python - <<'EOF'
import pandas as pd
d = pd.read_csv("family_cpt_detail.csv", dtype={"cpt": str})
cols = ["cpt", "n", "rate", "mod_region", "loo_current", "loo_mod_region"]
miss = d[(d.current == "RADIOLOGY_OTHER") & (d.rate >= 0.2)].sort_values("n", ascending=False)
print("PA-heavy codes in RADIOLOGY_OTHER (hidden by the fallback):"); print(miss[cols].round(3).to_string(index=False))
over = d[(d.current == "RADIOLOGY_ADVANCED_IMAGING") & (d.rate < 0.05)].sort_values("n", ascending=False)
print("\nLow-PA codes in ADVANCED_IMAGING (over-flagged by the fallback):"); print(over[cols].round(3).to_string(index=False))
EOF
