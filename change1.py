for R in prodA1 prodB; do echo "########## $R"; sed -n '1,22p' compare_exp_rad_v7_strict_api_bo2${R}_s42.log | cut -c1-230; done
