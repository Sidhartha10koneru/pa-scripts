# Adaptive learning demo (back-off model): how it works

Guide for developers and coding assistants working on `pa_demo_adaptive/`. It explains what the demo shows, what is
included and what is not, how a prediction and a table update are computed, how to run it, the evidence behind
it, and the rules any change must respect.

> **One-line summary.** The back-off model reads the service plus a history (lookup) table of recent PA rates per
> CPT x payer. When new labelled claims arrive, only that table is recomputed; the model file and cut-offs never
> change. The demo adds simulated claims to one table row and shows the same service's prediction change,
> without retraining.

> **Wording.** Say "adapts to new claims without retraining". Do **not** say "the model learns": its weights do
> not change, only its history input does. Say the claims in the demo are **simulated**.

---

## 1. Relationship to the other demo

| | Frozen demo | Adaptive demo (this) |
|---|---|---|
| Folder | `pa_demo/` | `pa_demo_adaptive/` |
| Model | frozen PoC model (`final_poc_v1_v7strict_20261130`) | frozen recipe **+ teammate's back-off features** (run `exp_rad_v7_strict_api_bo2_s42`) |
| App | `pa_demo/streamlit_app.py`, port 8501 | `pa_demo_adaptive/adaptive_app.py`, port 8502 |
| Cut-offs | PA required >= 0.9085, not required < 0.2812 | PA required >= 0.7026, not required < 0.1606 |

The two are kept apart on purpose. `pa_demo_adaptive/pa_predict_bo.py` **imports** `pa_demo/pa_predict.py` (the
frozen package's input cleaning, which passed parity on all 161,607 test lines) and never changes it. Both folders
must sit side by side in `Global_prd_rules/` (or set `PA_DEMO_DIR` to the `pa_demo` folder).

---

## 2. Folder layout

```
Global_prd_rules/
  pa_demo/                         frozen demo (unchanged; pa_predict.py is imported from here)
  pa_demo_adaptive/
    pa_predict_bo.py               PAPredictorBO: frozen cleaning + teammate's loaders + back-off table; table updates
    adaptive_app.py                Streamlit app: service form, tabs "Prediction" and "Lookup table and new claims"
    rolling_refresh.py             evidence: parity checks, snapshots as of 1 May/Jun/Jul/Aug, real-month refresh test
    whatif.py                      finds demo cases: "PA not required" services re-scored after adding claims
    README_ADAPTIVE.md             short summary
    ADAPTIVE_DEMO_GUIDE.md         this guide
    SHA256SUMS
    bo_code/shared_code/           (created on EFS) copy of the teammate's code, unchanged
    model_bo/                      (created on EFS)
      lgb_ctx_full.txt             back-off model (copy from exp_rad_v7_strict_api_bo2_s42/models/)
      lgb_ctx_full_categories.json
      lookups/                     (copy of exp_rad_v7_strict_api_bo2_s42/backoff_rolling/)
        backoff_lookup_2026-05-01.parquet ... backoff_lookup_2026-08-01.parquet   the tables (snapshots)
        backoff_lookup_meta.json   settings + unseen defaults per snapshot (teammate's format)
        history_all.parquet        labelled claim history used to recompute rows (claim-level, EFS only)
        whatif_cases.json          example cases whose decision changes (from whatif.py)
        bo_demo_cases.json         more example cases (from rolling_refresh.py)
        rolling_refresh.csv, rolling_decision_changes.csv   real-month results (internal, not shown in the app)
exp_rad_v7_strict_api_bo2_s42/     the back-off training run (models/, backoff/, backoff_rolling/, test_preds ...)
pa_exp_rad_bo.py                   training script for the back-off run (lives next to run_rad.sh)
```

---

## 3. The model

- **Recipe:** identical to the frozen PoC model (radiology CPT 70010-79999, label V7 strict, API fields, same data,
  same split, random 10% validation, seed 42, LightGBM `lgb_ctx_full`, trained on Jan 2022 - Apr 2026).
- **Added:** 12 back-off columns computed by the **teammate's own code** (`shared_code/backoff_features.py`,
  `backoff_lookup.py`, `add_features.py`), imported unchanged by `pa_exp_rad_bo.py`.
- **Teammate's settings** (from his experiment `rad_single_lookup_mod_npi_cal_abstain_r97_primary_only.json`):
  chains `cpt` and `joint`; feature windows 3 m and 12 m; label delay 30 days; smoothing 20; `min_n_depth` 20; trend on.
- **Families:** `cpt_family`, `payor`, `payor_family` come from his loaders `load_cpt` and `load_payor_plan_lob`
  applied to our raw CPT / PAYOR / PLAN. His `payor` is the **payer name** (sometimes with a line of business,
  e.g. "... MEDICAID REP", "... MEDICARE REPLACEMENT"), **not the plan**. On our data: 337 payors, 18 payor families
  (most "OTHER"); his loaders produced only 2 CPT families for radiology.
- **The 12 columns:**

| Column | Meaning |
|---|---|
| `bo_cpt_rate_3m`, `bo_cpt_rate_12m` | smoothed PA rate of the CPT (all payers), last 3 / 12 months |
| `bo_cpt_n_3m`, `bo_cpt_n_12m` | log(1 + claims) for the CPT |
| `bo_cpt_trend` | 3-month minus 12-month rate |
| `bo_joint_rate_3m`, `bo_joint_rate_12m` | smoothed PA rate of the CPT x payor (backs off through families when rare) |
| `bo_joint_n_3m`, `bo_joint_n_12m` | log(1 + claims) for the CPT x payor |
| `bo_joint_depth_3m`, `bo_joint_depth_12m` | most specific level with at least 20 claims |
| `bo_joint_trend` | 3-month minus 12-month rate |

- **No leakage:** a training row only sees labels from claims at least 30 days older than itself, never its own
  visit; test rows (May-Jul 2026) use a table frozen at 1 May built from history up to 1 April.
- **Cut-offs** (set on May 2026 services, primary-line scoring, like the frozen ones): PA required >= **0.7026**
  (85% of May PA flagged), not required < **0.1606** (97% of May PA above it). They differ from the frozen model's
  because the score scales differ; neither score is a calibrated probability.

---

## 4. The lookup table

- One row per **CPT x payor** seen in the 12 months before the table date (`as_of_date`).
- Columns: `as_of_date`, `cpt`, `cpt_family`, `payor`, `payor_family`, `n_claims_12m`, `last_dos`, the `bo_*` values
  (plus parent-level columns the teammate's code uses for back-off). Aggregates only; no claim or patient fields.
- Built with `backoff_lookup.build_and_save_lookups` (teammate's code). Snapshots as of 2026-05-01, 06-01, 07-01,
  08-01. The app uses the latest, **2026-08-01**: 9,790 rows (311 CPTs x 337 payors) from 493,777 claims; history
  477,121 labelled claims.
- At scoring, a service is matched on CPT and payor; a combination not in the table backs off to its families,
  then to unseen defaults (teammate's `BackoffLookup`).
- One row covers **all plans** under that payer name. The model still receives the plan as its own input.

To look at it in a notebook (from `Global_prd_rules`):
```python
import pandas as pd
t = pd.read_parquet("pa_demo_adaptive/model_bo/lookups/backoff_lookup_2026-08-01.parquet")
t[["cpt", "payor", "n_claims_12m", "bo_joint_rate_3m", "bo_joint_rate_12m", "bo_joint_trend"]].head(20)
```

---

## 5. How a prediction is made (`PAPredictorBO`)

1. **Base features:** exactly the frozen package's cleaning (`pa_demo/pa_predict.py`): payer / plan names cleaned,
   diagnosis + DX3, categories matched to the model vocabulary, blanks as in training, age clipped.
2. **Teammate's keys:** raw CPT, payer, plan go through his `load_cpt` and `load_payor_plan_lob` ->
   `cpt`, `cpt_family`, `payor`, `payor_family`. **Needs the raw payer and plan names**, not cleaned keys.
3. **Back-off features:**
   - no table update in the session: read from the stored snapshot (`BackoffLookup.features`), instant;
   - after an update: recomputed with his `add_backoff_features` for this one CPT x payor (section 6).
4. **Score** with the model, then the decision from the cut-offs.

Main methods:

| Method | Does |
|---|---|
| `PAPredictorBO(model_dir, bo_code, lookup_dir)` | loads model, categories, teammate's code, snapshots (latest by default) |
| `set_snapshot(date)` / `snapshots` | choose the table date |
| `predict_one(record)` | score from the stored table |
| `load_history(path)` | loads `history_all.parquet` (needed for updates) |
| `new_claims(record, n_new, n_pa)` | simulated labelled history rows for the record's CPT x payor |
| `score_updated(record, added)` | recompute the record's row from history + added rows, then score |
| `whatif(record, n_new, n_pa)` | `new_claims` + `score_updated` in one call |
| `check_whatif(record)` | with no new claims, recomputed values vs stored table: must be ~0 |
| `table_rows(record)` | stored table rows for the record's CPT, its payor first |

Attribute note: the frozen class keeps its category dictionary in `self.lookup`; the back-off table is
`self.bo_lookup` (an earlier name clash broke scoring; do not reuse `self.lookup`).

---

## 6. How "new claims" update the table

- **Simulated, not real.** `new_claims` creates `n_new` labelled claims for the service's CPT x payor, `n_pa` of
  them labelled PA, with unique ids (`NEW_<cpt>_<payor>_<i>`).
- **Dates:** spread evenly over the 60 days ending at the newest usable date (`as_of - 30 days`), i.e. 3 June -
  2 July 2026 for the 1 August table, so they count in both the 3- and 12-month windows.
- **Recompute:** history (only the last 13 months, which is all the windows can see: identical result, faster) +
  the new rows -> his `add_backoff_features` for a query at the table date -> new `bo_*` values for that row.
  Same windows, delay, smoothing and depth rule as training.
- **Scope:** only the selected CPT x payor row is recomputed (the CPT-level rate moves slightly too, as the CPT
  gets more claims). Other rows are not recomputed.
- **Session only:** added rows live in the Streamlit session. Reset, a page refresh or an app restart restores the
  original table. Nothing is written to disk; `whatif.py` also writes nothing except `whatif_cases.json`.
- **Check:** with zero new claims the recomputed values equal the stored table (`check_whatif`, max |diff| 0).

**In production (planned, not built):** new claims arrive through the 837/835 feeds; once remittance settles
(the 30-day rule) each gets its label the same way as training (V7 strict); the table is rebuilt on a schedule with
the same code (his `prod_lookup`); the model is retrained only periodically.

---

## 7. The app (`adaptive_app.py`)

- **Top (always visible):** "Load an example case" (neutral names: "CPT ..., <payer>"; they show no true
  label or model result) and the service fields. This is the selected service for both tabs.
- **Tab "Prediction":** Predict -> decision, score, which table row was used. A banner shows when the table has
  been updated in this session.
- **Tab "Lookup table and new claims":**
  - the table (unchanged view): rows for a CPT (dropdown, defaults to the last CPT changed, else the service's CPT),
    payer filter, the service's payer marked "selected service", rows changed in the session marked "updated in this
    session"; combinations added in the session appear as "<payer> (new row)";
  - **entry form**: CPT, payer, plan (each payer / plan list has "(type a new one…)" for names not in the model's
    vocabulary), number of new claims, how many needed PA; "Copy CPT, payer and plan from the service above";
    **Add to the table** / **Reset the table**;
  - after Add: a message says whether the CPT x payor **was in the table** (row recomputed, with its 12-month claim
    count), **was added earlier in the session**, or **was not in the table and has been added as a new row** (before
    = back-off values from the CPT and payer family); then the before / after values of the row.
- **Tab "Data and model results":** the shared stats page (frozen model, matching the deck).
- The key is CPT x payor as produced by the teammate's loaders from CPT, payer and plan (his payor is the payer name,
  sometimes with a line of business). Predictions for any service whose CPT x payor was changed use the updated rows.

Example cases come from `pa_required_cases.json` (real services the model flags), then `whatif_cases.json`, then `bo_demo_cases.json`.

---

## 8. Evidence (all on EFS, 7 Dec 2026)

**Back-off vs frozen**, May-Jul 2026, primary-line scoring, cut-off at exactly 85% recall:

| Model | Cut-off | TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|---|---|
| Frozen, primary line | 0.9085 | 9,205 | 2,409 | 1,624 | 129,481 | 79.3% | 85.0% |
| + back-off, primary line | 0.7148 | 9,205 | 2,180 | 1,624 | 129,710 | 80.9% | 85.0% |
| Frozen, highest line | 0.9103 | 9,205 | 3,051 | 1,624 | 128,839 | 75.1% | 85.0% |
| + back-off, highest line | 0.7224 | 9,205 | 2,679 | 1,624 | 129,211 | 77.5% | 85.0% |

AUC-PR: frozen 0.873 (May-Jul) / 0.875 (Jun-Jul); back-off 0.887 / 0.891. Single seed.

**Checks:** package parity (app path vs trained model, 161,607 test lines): max |diff| 0. Rebuilt 1 May table vs
saved: 0. Recomputed row with no new claims vs stored table: 0. Retrain `api_bo2` vs `api_bo`: identical.

**Refreshing with real months** (June, July; 1 May table vs refreshed at month start): ranking about the same
(AUC-PR June 0.8953 -> 0.8954, July 0.8859 -> 0.8898); scores mostly shift down (PA rates were falling): fewer false
alarms, slightly more missed PA. Not an accuracy gain over two months; **not shown in the app**. The back-off model
beat the frozen model in every month.

**What-if** (`whatif.py`, 20 new claims for the CPT x payor, K needed PA; 14 example services scored "PA not
required", 12 swept, 4 change decision):

| CPT x payor | Now | K = 10 | K = 20 |
|---|---|---|---|
| 76536 x US Family Health Plan | 0.065 not required | **0.724 PA required** | 0.898 PA required |
| 73080 x MVP Health Care | 0.051 not required | 0.443 Review | 0.604 Review |
| 73110 x MVP Health Care | 0.032 not required | 0.168 Review | 0.468 Review |
| 73564 x MVP Health Care | 0.001 not required | 0.116 not required | 0.180 Review |

Large payer x CPT rows with long history (e.g. UnitedHealthcare, Cigna) barely move with 20 claims: by design they
need more evidence.

---

## 9. Demo script

1. Load the example **CPT 76536, US Family Health Plan** (check its letter on screen).
2. Prediction tab -> Predict: **PA not required** (0.065).
3. Lookup table tab: the 76536 rows; US Family Health Plan has **4 claims** in 12 months, PA rate 0.089. This is why
   the model said "not required": too little history.
4. In the entry form (Copy from the service above), 20 claims, 10 needed PA -> Add to the table: "in the table
   (4 claims in the last 12 months)", row becomes 24 claims, rate about 0.28.
   For a new pair, pick a payer that has no row for this CPT (or type a new one): the message says it was added.
5. Prediction tab -> Predict: **PA required** (about 0.72). "Same model, no retraining."
6. Reset before the next run.

Likely questions:
- *How are the claims added?* "Simulated here: 20 claims for this procedure and payer. In production they come from
  the claims feed once payment is settled, and the table refreshes on a schedule."
- *Why did the model miss it?* "Only 4 claims for this procedure at this payer in the last year, so the history
  pointed to 'not required'. With recent claims showing PA, it flags it." (This case's true label is PA; the real
  June refresh also caught it.)
- *Why doesn't a big payer flip?* "Hundreds of past claims; 20 new ones are not enough evidence."

---

## 10. Run it (from `~/user-default-efs/ksidhar/Global_prd_rules`)

Already done once (only repeat if the run or tables change):
```bash
BO=~/user-default-efs/smukesh/repos/PriorAuth_AI/roughwork/smukesh/final
API="Primary_DX SPECIALTY SERVICEPROVIDERNPI PRODUCT_NAME QUANTITY PAT_AGE"
RAD_SCRIPT=pa_exp_rad_bo.py PA_BO_CODE=$BO RUN_TAG=api_bo2 CORE_FEATS="$API" LABELS=LABEL_V7_STRICT bash run_rad.sh > run_bo2.log 2>&1
mkdir -p pa_demo_adaptive/bo_code && cp -r $BO/shared_code pa_demo_adaptive/bo_code/
python -u pa_demo_adaptive/rolling_refresh.py --run exp_rad_v7_strict_api_bo2_s42 --bo-code pa_demo_adaptive/bo_code
mkdir -p pa_demo_adaptive/model_bo
cp exp_rad_v7_strict_api_bo2_s42/models/lgb_ctx_full.txt exp_rad_v7_strict_api_bo2_s42/models/lgb_ctx_full_categories.json pa_demo_adaptive/model_bo/
rm -rf pa_demo_adaptive/model_bo/lookups && cp -r exp_rad_v7_strict_api_bo2_s42/backoff_rolling pa_demo_adaptive/model_bo/lookups
python -u pa_demo_adaptive/whatif.py --cases demo_cases.json pa_demo_adaptive/model_bo/lookups/bo_demo_cases.json --n 20
```

Start the app (keep the terminal open; Ctrl+C stops it):
```bash
streamlit run pa_demo_adaptive/adaptive_app.py --server.port 8502 --server.headless true \
  --server.enableCORS false --server.enableXsrfProtection false
```
Open `https://<studio-id>.studio.us-east-1.sagemaker.aws/jupyterlab/default/proxy/8502/`.
Environment overrides: `PA_BO_MODEL_DIR`, `PA_BO_LOOKUPS`, `PA_BO_CODE`, `PA_DEMO_DIR`.

Speed: the first Predict is instant (stored table). Update and Predict after an update each recompute one row
(a few seconds). `whatif.py` over 12 cases takes several minutes.

---

## 11. Included and not included

**Included:** radiology services one at a time; the back-off model with the teammate's features and settings;
table viewing; adding simulated claims to one CPT x payor row and re-scoring; reset.

**Not included / not done:**
- real incoming claims or a scheduled refresh (production design only, section 6);
- editing table values by hand (removed on purpose: updates only come from claims);
- recomputing every table row after an update (only the selected row);
- re-tuning cut-offs after updates;
- a second seed for the back-off gain; calibration;
- the `jointspec` chain (not supported by the teammate's lookup);
- visit-level logic, secondary-insurer logic, other procedure families;
- any change to the frozen demo.

---

## 12. Rules for changing anything

1. Never change `pa_demo/` or the frozen folder; import `pa_demo/pa_predict.py`, do not copy or edit it.
2. Never edit the teammate's code in `bo_code/`; refresh it only by copying his `shared_code/` again (and then
   re-run `rolling_refresh.py` to confirm parity).
3. Keep model logic in `pa_predict_bo.py`; the app only collects fields and displays results.
4. After any change to cleaning, keys or table handling, re-run `rolling_refresh.py` (checks [1] and [2] must print
   OK) and `whatif.py` (its `check` line must be ~0).
5. Do not change `T_FLAG_BO` / `T_LOW_BO` without re-deriving them on May 2026 and agreeing with the team.
6. Do not add payer / plan mappings "from understanding"; families come only from the teammate's loaders.
7. Do not add protected attributes (ethnicity, race, sex) as inputs.
8. Do not present the demo claims as real, or say "the model learns".
9. `whatif.py --max N` overwrites `whatif_cases.json` with only the first N candidates; run it without `--max`
   before a demo.

---

## 13. Data handling

- Shareable inside the team (aggregates, no claim or patient fields): the lookup tables, `backoff_lookup_meta.json`,
  `rolling_refresh.csv`, `rolling_decision_changes.csv`.
- **EFS only, claims-data access only:** `history_all.parquet` and the run's `training_history.parquet`
  (claim-level: claim id, service date, label), `whatif_cases.json` and `bo_demo_cases.json` (diagnosis, NPI, age).
- The tables hold real payer-level PA rates: check with Raghu before showing them to an audience outside Optum.
- Not on GitHub, email or personal storage; GitHub gets code and docs only.

---

## 14. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `TypeError: 'BackoffLookup' object is not subscriptable` | old `pa_predict_bo.py` (name clash) | use the version with `self.bo_lookup` |
| `FileNotFoundError ... training_history.parquet` | run trained with an old `pa_exp_rad_bo.py` | upload the new one (`grep -n training_history` shows line 123), retrain `api_bo2` |
| No `history_all.parquet` | old `rolling_refresh.py` | re-run the new one |
| App shows sliders / "Score before and after" | old `adaptive_app.py` | unzip the latest bundle, restart Streamlit, refresh the tab |
| No "What-if" examples / fewer examples | `whatif.py` run with `--max` | re-run `whatif.py` without `--max` |
| Page jumps to the Prediction tab after Update | Streamlit tab state | switch the tabs to a radio selector with a session key |
| No output when piped to `tail` | output buffering | use `python -u` |
| Plan list empty | no payer chosen | choose the payer first |
| Page does not open | wrong URL or app stopped | `.../jupyterlab/default/proxy/8502/` with the trailing slash; app terminal must be running |
