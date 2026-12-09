python -c "import zipfile; zipfile.ZipFile('missing_field_fix.zip').extractall('.')"

python -u pa_demo/build_impute.py

python -u pa_demo/field_check.py --impute pa_demo/model/impute.json
