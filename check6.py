cd pa_model_bo_v1
head -3 cpt_inventory.csv | cut -c1-200
head -5 real_cpt_check.csv | cut -c1-200
grep -n -i "url\|http\|read_csv\|\.csv\|\.txt\|\.xlsx" tools/real_cpt_check.py tools/cpt_inventory.py | head -15
cd ..
