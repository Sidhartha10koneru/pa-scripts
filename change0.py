head -12 label_eda/E3_top_payers.csv
python -c "import pandas as pd,glob,re;d=pd.concat(pd.read_parquet(f,columns=['PAYOR']) for f in glob.glob('<data path>/*_std.parquet'));p=d.PAYOR.astype(str);print(p[p.str.upper().str.contains('MEDICARE')].value_counts().head(20))"
