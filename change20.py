python -c "import zipfile; zipfile.ZipFile('showcase_update.zip').extractall('.')"
python -u pa_demo_adaptive/pick_showcase.py
cp pa_demo_adaptive/{adaptive_app.py,list_examples.py,pick_showcase.py} ../pa_demo_share/pa_demo_adaptive/
