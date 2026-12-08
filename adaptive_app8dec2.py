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
STYLE_DIR = os.environ.get("PA_STATS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pa_stats"))
sys.path.insert(0, STYLE_DIR)
try:
    from optum_style import apply as _apply_style, header as _header, decision_badge as _badge
except ImportError:                                  # style file missing: plain Streamlit look
    _apply_style = lambda: None  # noqa: E731
    _header = lambda t, s="": st.title(t)  # noqa: E731
    _badge = None
_apply_style()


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
_header("Prior Authorization Insights", "Radiology · adapting to new claims without retraining")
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

tab_pred, tab_table, tab_stats = st.tabs(["Prediction", "Lookup table and new claims", "Data and model results"])
STATS = os.environ.get("PA_STATS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pa_stats"))
with tab_stats:
    if os.path.exists(os.path.join(STATS, "stats_page.py")):
        sys.path.insert(0, STATS)
        from stats_page import render
        render()
    else:
        st.caption(f"Stats page not found at {STATS}.")

# ---------------------------------------------------------------- tab 2 first (so tab 1 sees an update at once)
NEW = "(type a new one…)"
st.session_state.setdefault("last_added_cpt", None)


def copy_service():
    """prefill the entry form from the service at the top"""
    st.session_state.update({"add_cpt": str(cpt) if cpt else st.session_state.get("add_cpt"),
                             "add_payer": payer or st.session_state.get("add_payer"),
                             "add_plan": plan or st.session_state.get("add_plan")})


with tab_table:
    table_box = st.container()         # the table view, filled after the entry form so it shows this run's update

    st.markdown("**Add new labelled claims to the table**")
    st.caption("Enter a CPT, payer and plan and the new claims. If the CPT × payer is already in the table its row is "
               "recomputed; if not, a new row is added. Claims are simulated, dated in the 60 days before the newest "
               "usable date (labels need 30 days), and the row is recomputed from all claims with the teammate's "
               "add_backoff_features (same windows, delay and smoothing as training).")
    st.button("Copy CPT, payer and plan from the service above", on_click=copy_service)
    cpt_list = [c for c in V.get("FINAL_CPT", []) if c.isdigit() and 70010 <= int(c) <= 79999]
    for k_, opts, val in (("add_cpt", cpt_list, str(cpt)), ("add_payer", sorted(V["plans_by_payer"]), payer)):
        if st.session_state.get(k_) is None and val in opts:
            st.session_state[k_] = val                                  # first view: start from the service
    e1, e2, e3 = st.columns(3)
    a_cpt = e1.selectbox("CPT", cpt_list + [NEW], key="add_cpt")
    if a_cpt == NEW:
        a_cpt = e1.text_input("New CPT (5 digits)", key="add_cpt_new").strip()
    a_payer = e2.selectbox("Payer", sorted(V["plans_by_payer"]) + [NEW], key="add_payer")
    if a_payer == NEW:
        a_payer = e2.text_input("New payer name", key="add_payer_new").strip()
    plan_opts = V["plans_by_payer"].get(a_payer, [])
    if st.session_state.get("add_plan") not in plan_opts + [NEW]:
        st.session_state["add_plan"] = plan if plan in plan_opts else (plan_opts[0] if plan_opts else NEW)
    a_plan = e3.selectbox("Plan", plan_opts + [NEW], key="add_plan")
    if a_plan == NEW:
        a_plan = e3.text_input("New plan name", key="add_plan_new").strip()
    e4, e5 = st.columns(2)
    n_new = e4.number_input("New labelled claims", min_value=1, max_value=500, value=20, step=5, key="add_n")
    n_pa = e5.number_input("of which needed PA", min_value=0, max_value=int(n_new), value=min(int(n_new), 10), step=1,
                           key="add_pa")
    u1, u2 = st.columns(2)
    if u1.button("Add to the table", type="primary"):
        if not (a_cpt and a_payer):
            st.error("Enter a CPT and a payer.")
        elif not (a_cpt.isdigit() and len(a_cpt) == 5):
            st.error(f"'{a_cpt}' is not a 5-digit CPT code.")
        elif not 70010 <= int(a_cpt) <= 79999:
            st.error(f"CPT {a_cpt} is outside radiology (70010–79999). The model and the history table cover "
                     "radiology only, so claims for this code are not added.")
        else:
            arec = {"cpt": a_cpt, "payer": a_payer, "plan": a_plan or ""}
            k = m.mapped([arec]).iloc[0]
            rk = (str(k.cpt), str(k.payor))
            snap = m.snap_df
            in_table = bool(((snap["cpt"].astype(str) == rk[0]) & (snap["payor"].astype(str) == rk[1])).any())
            status = "existing" if in_table else ("added earlier" if rk in updated else "new")
            with st.spinner("Recomputing the row…"):
                before = m.score_updated(arec, [x["rows"] for x in added])
                added.append({"label": f"+{n_new} claims for CPT {k.cpt} × {k.payor} ({n_pa} needed PA)",
                              "key": rk, "rows": m.new_claims(arec, n_new, n_pa), "new": status == "new"})
                after = m.score_updated(arec, [x["rows"] for x in added])
            updated[rk] = after
            st.session_state["last_added_cpt"] = rk[0]
            st.session_state["last_update"] = (before, after, rk, status, int(n_new), int(n_pa))
    if u2.button("Reset the table"):
        added.clear()
        updated.clear()
        st.session_state.pop("last_update", None)
        st.session_state["last_added_cpt"] = None

    if "last_update" in st.session_state:
        before, after, rk, status, n_, pa_ = st.session_state["last_update"]
        if status == "existing":
            n12 = int(round(np.expm1(before.get("bo_joint_n_12m", 0))))
            st.success(f"CPT {rk[0]} × {rk[1]} is in the table ({n12} claims in the last 12 months). "
                       f"Its row was recomputed with {n_} new claims ({pa_} needed PA).")
        elif status == "added earlier":
            st.success(f"CPT {rk[0]} × {rk[1]} was added earlier in this session. Its row was recomputed with "
                       f"{n_} more claims ({pa_} needed PA).")
        else:
            st.info(f"CPT {rk[0]} × {rk[1]} was not in the table, so it has been added as a new row with {n_} claims "
                    f"({pa_} needed PA). Before: the model had no history for this pair and used the CPT's and the "
                    "payer family's rates instead (back-off).")
        st.dataframe(pd.DataFrame([{"": "Before", **plain(before)}, {"": "After", **plain(after)}]),
                     hide_index=True, width="stretch")
        st.caption("To see the effect on a prediction, set the service above to this CPT, payer and plan and press "
                   "Predict in the Prediction tab: same model, updated table.")

    with table_box:
        snap = m.snap_df
        cpts = sorted(set(snap["cpt"].astype(str)) | {k_[0] for k_ in updated})
        default = st.session_state.get("last_added_cpt") or str(key.cpt)
        f1, f2 = st.columns([1, 2])
        show_cpt = f1.selectbox("Show rows for CPT", cpts, index=cpts.index(default) if default in cpts else 0,
                                key=f"tbl_cpt_{default}")
        find = f2.text_input("Filter payer (contains)", key="tbl_payer")
        t = snap[snap["cpt"].astype(str) == show_cpt].copy()
        view = pd.DataFrame({"payer": t["payor"].astype(str).values,
                             "claims, 12 m": t["n_claims_12m"].values if "n_claims_12m" in t else np.nan,
                             **{k_: v for k_, v in pd.DataFrame([plain(r) for _, r in t.iterrows()]).items()}} if len(t) else
                            {"payer": [], "claims, 12 m": []})
        view["updated in this session"] = False
        for (c_, p_), vals in updated.items():                 # session updates: replace or append the row
            if c_ != show_cpt:
                continue
            row = {"payer": p_, **plain(vals), "updated in this session": True}
            row["claims, 12 m"] = row["CPT × payer claims, 12 m"]
            hit = view.index[view["payer"] == p_]
            if len(hit):
                for k_, v in row.items():
                    view.loc[hit[0], k_] = v
            else:
                row["payer"] = f"{p_} (new row)"
                view = pd.concat([view, pd.DataFrame([row])], ignore_index=True)
        if find:
            view = view[view["payer"].str.contains(find.upper(), regex=False)]
        if len(view):
            view["selected service"] = view["payer"] == str(key.payor)
            view = view.sort_values(["updated in this session", "selected service", "claims, 12 m"],
                                    ascending=[False, False, False])
            st.dataframe(view, hide_index=True, width="stretch", height=280)
            st.caption(f"{len(view)} payers with CPT {show_cpt}" + (f" matching '{find}'" if find else "") +
                       f" in the table as of {m.as_of()} (plus rows changed in this session). Aggregates only.")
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
        if _badge:
            st.markdown(_badge(r["decision"]), unsafe_allow_html=True)
        else:
            st.markdown(f"## :{COLOUR[r['decision']]}[{r['decision']}]")
        st.metric("Model score", f"{r['score']:.3f}")
        st.caption(f"History row used: CPT {r['cpt']} × payer {r['payor']} "
                   f"({'updated in this session' if added else 'table as of ' + m.as_of()}).")
        flags = m.predict_one(rec)                  # in-scope and unknown-value flags (same as the frozen app)
        if not flags["in_scope"]:
            st.warning("CPT is outside radiology (70010–79999): the model was not trained for it.")
        if flags["unknown_fields"]:
            st.info("Not seen in training (treated as unknown, as in training): " + ", ".join(flags["unknown_fields"]))
