# primary-line scoring (default)
nohup python -u fam_check.py --run exp_rad_v6_pax_api_s42 --out fam_api_prim --family IMAG --recall-within > run_fam_api_prim.log 2>&1 &

# highest-line scoring (today's)
nohup python -u fam_check.py --run exp_rad_v6_pax_api_s42 --out fam_api_max --family IMAG --recall-within --scoring max > run_fam_api_max.log 2>&1 &
