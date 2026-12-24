cd ~/Downloads/pa_demo_local-2
ls -a                                   # look for a .streamlit folder
cat run_local.sh                        # colours may be passed here as --theme... flags
grep -rn -i "wordmark\|logo\|st.image\|<style\|unsafe_allow_html\|theme" --include=*.py --include=*.sh --include=*.toml .
