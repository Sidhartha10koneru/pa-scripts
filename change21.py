cd ~/user-default-efs/ksidhar/Global_prd_rules
sed -i 's/(y == 0) \& (p < 0.05)/(y == 0) \& (p >= 0.01) \& (p < 0.08)/g' pa_demo_adaptive/pick_showcase.py
grep -n "p >= 0.01" pa_demo_adaptive/pick_showcase.py        # should show 2 lines (B slot + flip pair)
python -u pa_demo_adaptive/pick_showcase.py
cp pa_demo_adaptive/pick_showcase.py ../pa_demo_share/pa_demo_adaptive/
