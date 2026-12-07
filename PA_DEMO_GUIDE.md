# Radiology PA demo: how it works (guide for developers and coding assistants)

This folder lets a person type the details of ONE radiology service into a form and get the frozen PoC model's
answer: **PA required**, **Review**, or **PA not required**. This guide explains what is included, what is not,
how a prediction is made, how to run it, and the rules any change must respect.

> Rule zero: `pa_predict.py` must keep giving exactly the same score as the frozen model's own test predictions.
> This was proven with `check_parity.py` (all 161,607 test lines, max difference 0). Any change to cleaning or
> encoding must be re-checked with `check_parity.py` and must still print `PARITY OK`.

---

## 1. What is in the folder

```
pa_demo/
  pa_predict.py        scoring code: PAPredictor class + command line (the only place with model logic)
  streamlit_app.py     reference web front end (form -> PAPredictor -> decision)
  check_parity.py      proves pa_predict == frozen model on all test lines; writes demo_cases.json
  debug_parity.py      if parity fails: shows which field is encoded differently from training
  README_DEMO.md       short summary
  PA_DEMO_GUIDE.md     this guide
  SHA256SUMS           checksums of the code files
  model/
    lgb_ctx_full.txt                 the trained LightGBM model (copy of the frozen file)
    lgb_ctx_full_categories.json     the model's vocabulary: allowed values per categorical field
    SHA256SUMS
  vocab.json           (generated) drop-down values, incl. plans grouped by payer
../demo_cases.json     (generated) 18 real example services with expected score, decision and true label
```

The original frozen model lives in `final_poc_v1_v7strict_20261130/` (read-only). `model/` is a copy of two files
from `final_poc_v1_v7strict_20261130/run/models/`. Nothing in this folder writes to the frozen folder.

---

## 2. The model in one paragraph

LightGBM binary classifier (`lgb_ctx_full`), radiology only (CPT 70010-79999), label **V7 strict** (a service is
"PA" when an authorization number or a PA-related denial code is present; ambiguous lines and quality codes were
dropped), trained once on claims from **Jan 2022 to Apr 2026** (primary and secondary claims), random 10% of visits
used for early stopping, no refit. Tested on May-Jul 2026. Inputs are only the fields the API team will provide.

---

## 3. Inputs (the contract)

Pass a Python dict to `PAPredictor.predict_one(...)`. Key names are case-insensitive. Any field may be left out;
missing fields are treated as unknown, as in training.

| Key | Training column | Type | Example | Notes |
|---|---|---|---|---|
| `cpt` | FINAL_CPT | text | `"70553"` | 5 digits; outside 70010-79999 is out of scope |
| `modifier` | FINAL_MODIFIERS | text | `"26"`, `"RT"`, `""` | blank if none; combined values such as `"26,50"` exist as-is |
| `pos` | PLACE_OF_SERVICE_CODE | text | `"11"` | |
| `payer` | PAYOR -> PAYOR_CLEAN | text | `"Anthem BCBS"` | payer NAME as on the claim; cleaned (section 5) |
| `plan` | PLAN -> PAYOR_PLAN_CLEAN | text | `"Anthem BCBS Blue Access"` | plan NAME as on the claim; key = `"<PAYER> \| <PLAN>"` |
| `primary_dx` | Primary_DX (+ DX3) | text | `"M54.50"` | ICD-10, dots optional; first 3 characters become DX3 |
| `specialty` | SPECIALTY | text | `"Radiology"` | |
| `provider_npi` | SERVICEPROVIDERNPI | text | `"1234567890"` | treated as a category, not a number |
| `product` | PRODUCT_NAME | text | `"*Unspecified Plan"` | |
| `quantity` | QUANTITY | number/text | `1` | treated as a category |
| `age` | PAT_AGE | number | `54` | whole years; 90 and over -> 90; outside 0-120 -> missing |

Accepted aliases: `final_cpt`, `modifiers`, `place_of_service(_code)`, `payor`, `dx`, `diagnosis`, `npi`,
`serviceprovidernpi`, `product_name`, `units`, `pat_age`, and the training column names themselves
(e.g. `PAYOR_CLEAN` / `PAYOR_PLAN_CLEAN` if already cleaned).

A record containing none of these fields raises `ValueError` (protects against passing the wrong structure).

---

## 4. Output

```python
{
  "score": 0.9591,            # model score, 0..1 (not a calibrated probability, see section 9)
  "decision": "PA required",  # "PA required" | "Review" | "PA not required"
  "in_scope": True,           # False if CPT is not a 5-digit code in 70010-79999
  "unknown_fields": [],       # inputs the model never saw (or saw on < 20 training lines): treated as unknown
  "t_flag": 0.9085, "t_low": 0.2812
}
```

### Decision rule (fixed, do not change without the team)

| Score | Decision |
|---|---|
| >= 0.9085 (`t_flag`) | PA required |
| 0.2812 to < 0.9085 | Review |
| < 0.2812 (`t_low`) | PA not required |

Where the cut-offs come from: chosen on May 2026 services (primary-line scoring). `t_flag` = highest score that still
flags 85% of May's PA services; `t_low` = score above which 97% of May's PA services fall.

Results with these cut-offs, May-Jul 2026 (142,719 services, 10,829 PA; May is the month the cut-offs were set on):

| | Value |
|---|---|
| "PA required" correct (precision) | 79.3% |
| PA caught automatically | 85.0% |
| Sent to review | 2.9% of services (12.3% of PA, 2.2% of non-PA) |
| PA wrongly cleared | 292 (2.7% of PA; 0.23% of "not required" answers) |
| "Not required" correct | 99.8% |
| Confusion matrix | TP 9,204, FP 2,409, FN 292, TN 126,627, review 4,187 |

June-July only (clean holdout): precision 79.2%, review 3.0%, 187 PA wrongly cleared.

---

## 5. How a prediction is made (step by step)

1. **Map keys** to training column names (aliases above).
2. **Clean payer and plan** exactly as training did (`pa_base_adapter.clean_names`):
   upper-case, squeeze repeated spaces, strip, remove a trailing `AS OF <anything>` suffix.
   `PAYOR_CLEAN = clean(payer)`; `PAYOR_PLAN_CLEAN = PAYOR_CLEAN + " | " + clean(plan)`.
3. **Clean diagnosis**: upper-case, remove dots, strip; `DX3` = first 3 characters.
4. **Match every categorical value to the model's vocabulary** (`lgb_ctx_full_categories.json`), in this order:
   - exact text match (the text training saw, e.g. `"11.0"`, `"<NA>"`);
   - otherwise a normalised match (upper-case, trimmed, trailing `.0` removed: `11` matches `11.0`);
   - blank input (`None`, `""`, `NaN`, `pd.NA`, `"NULL"`...) -> the text training used for blanks in that field:
     `"<NA>"` first (pandas "string" columns: place of service, product name), then `"nan"`, then `"None"`;
     if the field had no blank value in training -> missing;
   - no match -> missing, and the field name is added to `unknown_fields`.
5. **Numbers**: `PAT_AGE` numeric, clipped to 90, outside 0-120 -> missing.
6. **Build the model frame** with the categories in the exact training order and call `booster.predict`.
7. **Apply the cut-offs** -> decision.

Why such care: in training a blank place of service was stored as the text `"<NA>"`, and the model learned it as a
value of its own. An earlier version mapped blanks to "missing" instead; 6,601 test lines then scored differently
(up to 0.995). Fixed and proven with `check_parity.py`.

---

## 6. What the drop-downs contain (nothing hand-made)

`vocab.json` and the Streamlit drop-downs come **only** from the model's vocabulary:

- every value seen on **at least 20 training lines** (radiology, Jan 2022-Apr 2026, V7 strict, ambiguous dropped);
  rarer values were "unknown" in training, so they are not offered;
- CPT, modifier, place of service, specialty, product: **raw values as in the data**, no grouping or renaming
  (hence values like modifier `26,50` or specialty `Allergy`);
- payer / plan: only the training cleaning (section 5); plans are grouped by payer by splitting the
  `"PAYER | PLAN"` key; **no payer or plan mapping/crosswalk of ours** is applied;
- diagnosis and NPI are free text (too many values) and are matched the same way;
- lists are alphabetical (the vocabulary has no counts).

Consequence: the form allows any combination the model can score, including unrealistic ones
(e.g. CPT 70150 X-ray + specialty Allergy + no place of service). Use the example cases to demonstrate.

`vocab.json` structure:
```json
{
  "FINAL_CPT": ["70010", "..."],
  "FINAL_MODIFIERS": ["26", "26,50", "..."],
  "PLACE_OF_SERVICE_CODE": ["..."],
  "PAYOR_CLEAN": ["..."], "PAYOR_PLAN_CLEAN": ["... | ..."],
  "SPECIALTY": ["..."], "PRODUCT_NAME": ["..."], "QUANTITY": ["..."],
  "Primary_DX": ["..."], "DX3": ["..."], "SERVICEPROVIDERNPI": ["..."],
  "plans_by_payer": {"<PAYER>": ["<PLAN>", "..."]},
  "numeric": ["PAT_AGE"],
  "thresholds": {"t_flag": 0.9085, "t_low": 0.2812}
}
```

---

## 7. Examples

Illustrative inputs (values made up to show the mechanics; scores are not shown because they depend on the model):

```python
from pa_predict import PAPredictor
m = PAPredictor("pa_demo/model")

# typical call
m.predict_one({"cpt": "70553", "payer": "Aetna", "plan": "Aetna Commercial", "pos": "11", "age": 54})

# same service, names typed differently: identical result (cleaning)
m.predict_one({"cpt": "70553", "payer": "  aetna ", "plan": "AETNA   COMMERCIAL as of 01/01/2026", "pos": "11.0", "age": 54})

# diagnosis with or without dot: identical result
m.predict_one({"cpt": "72148", "primary_dx": "M54.50"})  ==  m.predict_one({"cpt": "72148", "primary_dx": "M5450"})

# unseen plan: still scored, plan reported as unknown
r = m.predict_one({"cpt": "70553", "payer": "Aetna", "plan": "Some New Plan 2027"})
r["unknown_fields"]   # -> ["PAYOR_PLAN_CLEAN"]

# outside radiology: scored but flagged
m.predict_one({"cpt": "99213"})["in_scope"]   # -> False

# wrong structure: error, not a silent score
m.predict_one({"case": "x", "input": {...}})   # -> ValueError: no recognised input field
```

How the cleaning transforms inputs:

| You type | Model sees |
|---|---|
| payer `anthem bcbs`, plan `Anthem BCBS Blue Access` | `ANTHEM BCBS`, `ANTHEM BCBS \| ANTHEM BCBS BLUE ACCESS` |
| plan `... as of 01/01/2026` | suffix removed |
| diagnosis `M54.50` | `M5450`, DX3 `M54` |
| place of service `11` | `11` or `11.0`, whichever training stored |
| modifier blank | the training text for blank in that field |
| age `95` | `90` |

Real examples: `demo_cases.json` (made by `check_parity.py`) holds 18 real test services: 3 each of correct
"PA required", correct "PA not required", review (true PA), review (not PA), false alarm, missed PA, each with
`expected_score`, `expected_decision`, `true_label`. First four expected scores on EFS: 0.9591, 0.9982, 0.9781
(PA required) and 0.0231 (PA not required); `pa_predict.py --json demo_cases.json` reproduces them.

---

## 8. How to run (from `~/user-default-efs/ksidhar/Global_prd_rules`)

```bash
# one prediction in the terminal
python pa_demo/pa_predict.py --model-dir pa_demo/model --cpt 70553 --payer "Aetna" --plan "Aetna Commercial" --pos 11 --age 54

# score the example cases
python pa_demo/pa_predict.py --model-dir pa_demo/model --json demo_cases.json

# drop-down values
python pa_demo/pa_predict.py --model-dir pa_demo/model --export-vocab pa_demo/vocab.json

# parity proof (reads raw 2026 data from S3; a few minutes)
python -u pa_demo/check_parity.py --run final_poc_v1_v7strict_20261130/run --cases 3

# web app (keep the terminal open; Ctrl+C stops it)
pip install streamlit        # once
streamlit run pa_demo/streamlit_app.py --server.port 8501 --server.headless true \
  --server.enableCORS false --server.enableXsrfProtection false \
  -- --model-dir pa_demo/model --cases demo_cases.json
```

Open the app at `https://<studio-id>.studio.us-east-1.sagemaker.aws/jupyterlab/default/proxy/8501/`
(the JupyterLab address with the end replaced by `proxy/8501/`). Do not use the "Network" / "External" URLs
Streamlit prints. Settings via environment instead of arguments: `PA_MODEL_DIR`, `PA_DEMO_CASES`.

Requirements: Python with lightgbm, pandas, numpy (pyarrow for the parity check), streamlit for the app. Use the
same environment as training (SageMaker image on EFS).

---

## 9. What is included and what is not

**Included**
- Radiology services, CPT 70010-79999, one service (one claim line) at a time.
- The 11 API fields above; unknown or missing values handled exactly as in training.
- The three-outcome decision with the team's cut-offs.
- Proof of equivalence with the frozen model (parity on all 161,607 test lines).

**Not included / not done**
- Other procedure families (E/M, labs, surgery): CPT outside the range is flagged `in_scope: false`, the score is meaningless.
- Visit-level logic: no combining several lines of a visit, no secondary-insurer logic, no filing order.
- Calibrated probabilities: the score is a ranking score; the model learned on years with ~12% PA, 2026 runs ~7.6%,
  so raw scores are high; decisions use the cut-offs, which handle this.
- Payer / plan mapping or crosswalk: names are only cleaned; a renamed plan is "unknown" until retrained.
- Explanations per prediction (feature contributions) are not shown.
- No retraining, monitoring, logging or API service: this is a demo of the frozen PoC model.
- Label caveat: V7 strict is derived from claims; some "false alarms" may be authorizations missing from the claim (unverified).

---

## 10. Rules for changing anything

1. Never edit files in `final_poc_v1_v7strict_20261130/`.
2. Model logic stays in `pa_predict.py`; front ends only collect fields and display the result.
3. Do not change `T_FLAG` / `T_LOW`, the cleaning, or the vocabulary matching without re-running
   `check_parity.py` (must print `PARITY OK`) and agreeing with the team.
4. Do not add mappings of payer/plan names "from understanding"; that needs a governed crosswalk.
5. Do not add protected attributes (ethnicity, race, sex) as inputs.
6. A new model = new `model/` files + new cut-offs from its own tuning month + a new parity check.

---

## 11. Data handling

- `model/lgb_ctx_full_categories.json`, `vocab.json` and `demo_cases.json` contain claims-derived values
  (payer/plan names, provider NPIs, diagnosis codes; demo cases also age). No CSN, patient ID, dates or birth dates.
- Keep them on EFS or shared S3, for people with claims-data access only. Not on GitHub, email or personal storage.
- GitHub: code and docs only.
- On screen: never show patient identifiers; CSN only if needed.

---

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Could not open pa_demo/model/lgb_ctx_full.txt` | model files not copied | copy the two files from `final_poc_.../run/models/` into `pa_demo/model/` |
| every score identical (~0.00006) | inputs not read (wrong structure) | pass the fields themselves; `--json` unwraps `demo_cases.json` automatically |
| `PARITY FAILED` | a field encoded differently from training | run `debug_parity.py`, read section [3] |
| no output when piped to `tail` | output buffering | use `python -u` |
| Plan list empty | no payer selected | choose payer first |
| page does not open | wrong URL | use `.../jupyterlab/default/proxy/8501/` with trailing slash; app terminal must be running |
| field in `unknown_fields` | value not in vocabulary (rare or new) | expected; the model scores from the other fields |
