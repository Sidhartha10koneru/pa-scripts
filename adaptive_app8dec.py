"""
adaptive_app.py - separate Streamlit app (not part of the frozen demo): the back-off model adapting to new
labelled claims WITHOUT retraining.

Layout: the service form at the top (load an example), then two tabs:
  Prediction    Predict the service; a banner shows when the table has been updated in this session.
  Lookup table  The history table the model reads (one row per CPT x payer), filtered to the service's CPT.
                Add new labelled claims to the service's row: the row is recomputed from all claims with the
                teammate's own back-off code (before / after shown). Then go back to Prediction and Predict again.
The model file and cut-offs never change. New claims are simulated and held in this browser session only;
Reset (or a page refresh) restores the original table. Nothing is written to disk.

  streamlit run pa_demo_adaptive/adaptive_app.py --server.port 8502 --server.headless true \
      --server.enableCORS false --server.enableXsrfProtection false

Settings (environment variables, defaults in brackets):
  PA_BO_MODEL_DIR  [pa_demo_adaptive/model_bo]          lgb_ctx_full.txt + lgb_ctx_full_categories.json
  PA_BO_LOOKUPS    [pa_demo_adaptive/model_bo/lookups]  snapshots, history_all.parquet, *_cases.json
  PA_BO_CODE       [pa_demo_adaptive/bo_code]           folder containing the teammate's shared_code/
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pa_predict_bo import PAPredictorBO  # noqa: E402  (also puts pa_demo/ on the path)
from pa_predict import clean_name  # noqa: E402

MODEL = os.environ.get("PA_BO_MODEL_DIR", "pa_demo_adaptive/model_bo")
LOOKUPS = os.environ.get("PA_BO_LOOKUPS", os.path.join(MODEL, "lookups"))
CODE = os.environ.get("PA_BO_CODE", "pa_demo_adaptive/bo_code")
HISTORY = os.path.join(LOOKUPS, "history_all.parquet")
COLOUR = {"PA required": "red", "Review": "orange", "PA not required": "green"}

st.set_page_config(page_title="Adapting without retraining", layout="wide")


@st.cache_resource
def load():
    m = PAPredictorBO(MODEL, CODE, lookup_dir=LOOKUPS)
    m.load_history(HISTORY)
    return m, m.vocab()


m, V = load()
st.session_state.setdefault("added", [])      # [{"label", "key": (cpt, payor), "rows": new history rows}]
st.session_state.setdefault("updated", {})    # (cpt, payor) -> recomputed table values after the additions
added, updated = st.session_state["added"], st.session_state["updated"]


def as_text(v):
    return "" if v is None else str(v)


def read(name):
    p = os.path.join(LOOKUPS, name)
    return json.load(open(p)) if os.path.exists(p) else []


def neutral(c):
    """example label from the inputs only (no true label or model result shown)"""
    x = c["input"]
    return f"CPT {x.get('cpt')}, {as_text(x.get('payer')).title()[:40]}"


# order: real services the model flags (pa_required_cases.json), adaptive what-if cases, other examples
raw_cases = read("pa_required_cases.json") + read("whatif_cases.json") + read("bo_demo_cases.json")
cases = [dict(c, case=neutral(c)) for c in raw_cases[:30]]


def load_case():
    sel = st.session_state["bo_case"]
    if sel.startswith("("):
        return
    c = cases[int(sel.split(".")[0]) - 1]["input"]
    st.session_state.update({
        "bo_cpt": as_text(c.get("cpt")), "bo_mod": as_text(c.get("modifier")), "bo_pos": as_text(c.get("pos")),
        "bo_payer": clean_name(as_text(c.get("payer"))), "bo_plan": clean_name(as_text(c.get("plan"))),
        "bo_product": as_text(c.get("product")), "bo_spec": as_text(c.get("specialty")),
        "bo_dx": as_text(c.get("primary_dx")), "bo_npi": as_text(c.get("provider_npi")),
        "bo_qty": int(float(c.get("quantity") or 1)), "bo_age": int(c.get("age") or 50)})


def choose(label, options, key):
    options = [""] + list(options)
    if st.session_state.get(key) not in options:
        options.append(st.session_state.get(key) or "")
    return st.selectbox(label, list(dict.fromkeys(options)), key=key)


def plain(r):
    """table values in plain units (from bo_* features)"""
    return {"CPT × payer PA rate, 3 m": round(r["bo_joint_rate_3m"], 3),
            "CPT × payer PA rate, 12 m": round(r["bo_joint_rate_12m"], 3),
            "CPT × payer claims, 3 m": int(round(np.expm1(r.get("bo_joint_n_3m", 0)))),
            "CPT × payer claims, 12 m": int(round(np.expm1(r.get("bo_joint_n_12m", 0)))),
            "trend (3 m − 12 m)": round(r.get("bo_joint_trend", np.nan), 3),
            "CPT PA rate (all payers), 3 m": round(r["bo_cpt_rate_3m"], 3)}


# ---------------------------------------------------------------- header + service form
st.title("Adapting to new claims without retraining")
st.caption("The model reads the service (CPT, payer, plan, place of service, diagnosis, age …) and a history table "
           "of recent PA rates per CPT × payer (claims at least 30 days old, built with the teammate's back-off code). "
           "When new labelled claims arrive only the table is updated; the model file and cut-offs never change. "
           f"PA required if score ≥ {m.t_flag}; not required if < {m.t_low}; otherwise review. "
           f"Table as of {m.as_of()}.")
if cases:
    st.selectbox("Load an example case", ["(enter manually)"] + [f"{i + 1}. {c['case']}" for i, c in enumerate(cases)],
                 key="bo_case", on_change=load_case)
c1, c2, c3 = st.columns(3)
with c1:
    cpt = choose("CPT", V.get("FINAL_CPT", []), "bo_cpt")
    mod = choose("Modifier (blank if none)", V.get("FINAL_MODIFIERS", []), "bo_mod")
    pos = choose("Place of service", V.get("PLACE_OF_SERVICE_CODE", []), "bo_pos")
    qty = st.number_input("Quantity", min_value=1, max_value=99, value=1, key="bo_qty")
with c2:
    payer = choose("Payer", sorted(V["plans_by_payer"]), "bo_payer")
    plan = choose("Plan", V["plans_by_payer"].get(payer, []), "bo_plan")
    product = choose("Product", V.get("PRODUCT_NAME", []), "bo_product")
with c3:
    spec = choose("Specialty", V.get("SPECIALTY", []), "bo_spec")
    dx = st.text_input("Primary diagnosis (ICD-10)", key="bo_dx")
    npi = st.text_input("Service provider NPI", key="bo_npi")
    age = st.number_input("Patient age", min_value=0, max_value=90, value=50, key="bo_age")
rec = {"cpt": cpt, "modifier": mod, "pos": pos, "payer": payer, "plan": plan, "product": product,
       "specialty": spec, "primary_dx": dx, "provider_npi": npi, "quantity": qty, "age": age}
key = m.mapped([rec]).iloc[0]
row_key = (str(key.cpt), str(key.payor))

tab_pred, tab_table = st.tabs(["Prediction", "Lookup table and new claims"])

# ---------------------------------------------------------------- tab 2 first (so tab 1 sees an update at once)
with tab_table:
    st.caption(f"Selected service's row: CPT {key.cpt} × payer {key.payor}. One row per CPT × payer: an update "
               "applies to every plan under this payer; the model still sees the plan itself separately.")
    table_box = st.container()         # filled after the buttons below, so it shows this run's update
    st.markdown(f"**Add new labelled claims to the selected row (CPT {key.cpt} × {key.payor})**")
    a, b = st.columns(2)
    n_new = a.number_input("New labelled claims", min_value=1, max_value=500, value=20, step=5)
    n_pa = b.number_input("of which needed PA", min_value=0, max_value=int(n_new), value=min(int(n_new), 10), step=1)
    st.caption("Simulated claims, dated in the 60 days before the newest usable date (labels need 30 days), so they "
               "count in the 3- and 12-month windows. The row is recomputed from all claims (real history + these) "
               "with the teammate's add_backoff_features: same windows, delay and smoothing as training.")
    u1, u2 = st.columns(2)
    if u1.button("Update the table with these claims", type="primary"):
        with st.spinner("Recomputing the row…"):
            before = m.score_updated(rec, [x["rows"] for x in added])
            added.append({"label": f"+{n_new} claims for CPT {key.cpt} × {key.payor} ({n_pa} needed PA)",
                          "key": row_key, "rows": m.new_claims(rec, n_new, n_pa)})
            after = m.score_updated(rec, [x["rows"] for x in added])
        updated[row_key] = after
        st.session_state["last_update"] = (before, after)
    if u2.button("Reset the table"):
        added.clear()
        updated.clear()
        st.session_state.pop("last_update", None)
    if "last_update" in st.session_state:
        before, after = st.session_state["last_update"]
        st.dataframe(pd.DataFrame([{"": "Before", **plain(before)}, {"": "After", **plain(after)}]),
                     hide_index=True, width="stretch")
        st.caption("Now open the Prediction tab and press Predict again: same model, updated table.")
    with table_box:
        snap = m.snap_df
        cpts = sorted(snap["cpt"].astype(str).unique())
        f1, f2 = st.columns([1, 2])
        show_cpt = f1.selectbox("Show rows for CPT", cpts, index=cpts.index(str(key.cpt)) if str(key.cpt) in cpts else 0,
                                key=f"tbl_cpt_{key.cpt}")
        find = f2.text_input("Filter payer (contains)", key="tbl_payer")
        t = snap[snap["cpt"].astype(str) == show_cpt].copy()
        if find:
            t = t[t["payor"].astype(str).str.contains(find.upper(), regex=False)]
        view = pd.DataFrame({"payer": t["payor"].astype(str).values,
                             "claims, 12 m": t["n_claims_12m"].values if "n_claims_12m" in t else np.nan,
                             **{k: v for k, v in pd.DataFrame([plain(r) for _, r in t.iterrows()]).items()}} if len(t) else {})
        if len(view):
            view["updated in this session"] = [(show_cpt, p) in updated for p in view["payer"]]
            for i, p in enumerate(view["payer"]):
                if (show_cpt, p) in updated:
                    for k, v in plain(updated[(show_cpt, p)]).items():
                        view.loc[view.index[i], k] = v
            view["selected service"] = view["payer"] == str(key.payor)
            view = view.sort_values(["selected service", "claims, 12 m"], ascending=[False, False])
            st.dataframe(view, hide_index=True, width="stretch", height=280)
            st.caption(f"{len(view)} payers have CPT {show_cpt} claims in the last 12 months. Aggregates only.")
        else:
            st.caption(f"No rows for CPT {show_cpt}" + (f" and payer containing '{find}'." if find else "."))


# ---------------------------------------------------------------- tab 1
with tab_pred:
    if added:
        st.info("Table updated with new claims: " + "; ".join(x["label"] for x in added) +
                ". Predictions use the updated table.")
    if st.button("Predict", type="primary"):
        with st.spinner("Scoring…"):
            if added:
                r = m.score_updated(rec, [x["rows"] for x in added])
            else:                                   # stored table: identical to recomputing (checked), instant
                r = {**m.predict_one(rec), "cpt": key.cpt, "payor": key.payor}
        st.markdown(f"## :{COLOUR[r['decision']]}[{r['decision']}]")
        st.metric("Model score", f"{r['score']:.3f}")
        st.caption(f"History row used: CPT {r['cpt']} × payer {r['payor']} "
                   f"({'updated in this session' if added else 'table as of ' + m.as_of()}).")
        flags = m.predict_one(rec)                  # in-scope and unknown-value flags (same as the frozen app)
        if not flags["in_scope"]:
            st.warning("CPT is outside radiology (70010–79999): the model was not trained for it.")
        if flags["unknown_fields"]:
            st.info("Not seen in training (treated as unknown, as in training): " + ", ".join(flags["unknown_fields"]))
