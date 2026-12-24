"""product_fix.py - teach the model what "product / place of service not given" means, instead of patching it at
scoring time (the scoring-time fill-in was rejected as a workaround that leaves the model biased).

Why: in our history a blank PRODUCT_NAME comes with a blank PLACE_OF_SERVICE_CODE on the same lines - a record type
(~60k training lines, 0.1% PA). Training stored those blanks as the category '<NA>', so the model learned "blank =>
no PA". A live request that simply did not send the field is scored as that record type (field_check.csv, frozen
model: blanking product leaves 105 of ~11,400 PA flagged, blanking place of service 245). Only how these two fields
are learned changes; everything else is the v2 recipe.

Modes (env PA_PRODUCT_MODE), applied to the fields in PA_FIX_COLS (default: PRODUCT_NAME PLACE_OF_SERVICE_CODE):
  learn  (A1) training-period VISITS with a blank-product line are dropped whole (that record type is not what a request
              without product looks like); '<NA>' is removed from each field's values, so a blank is MISSING, not a
              category; and each field is blanked independently on a random PA_PRODUCT_DROPOUT share (default 0.2)
              of the remaining training-period lines, so the model learns from real data what to predict when the
              field is unknown, from the other fields of the request.
  keep   (A2) as learn, but the blank record-type lines are kept (they pull "missing" towards low PA).
  none   (B)  product removed as a signal (blank on every line, no values); place of service as in learn.
Test-period visits (first date on/after PA_PRODUCT_TEST_START, default 2026-05-01) are never dropped or blanked: the test set
stays identical, and its real blanks are scored as missing, as a request without the field would be.

Used through train_bo_plus.py:  PA_PRODUCT_MODE=learn python -u train_bo_plus.py ... --patch product_fix
Steps are logged in removal_funnel.csv; settings are saved in the run's bo_plus_change.json (SETTINGS).
"""
import os

import numpy as np
import pandas as pd

import pa_base_adapter as pb
import pa_experiments as pe

PRODUCT = "PRODUCT_NAME"
COLS = os.environ.get("PA_FIX_COLS", "PRODUCT_NAME PLACE_OF_SERVICE_CODE").split()
MODE = os.environ.get("PA_PRODUCT_MODE", "learn")
DROPOUT = float(os.environ.get("PA_PRODUCT_DROPOUT", "0.2"))
TEST_START = pd.Timestamp(os.environ.get("PA_PRODUCT_TEST_START", "2026-05-01"))
SEED = int(os.environ.get("PA_SEED", "42")) + 1009
RANGE = os.environ.get("PA_CPT_RANGE", "70010 79999")          # same filter pa_exp_rad.py applies after loading
LO, HI = (int(v) for v in RANGE.split()) if RANGE else (0, 0)
BLANK = {"", "NAN", "NONE", "NULL", "<NA>", "NAT"}
if MODE not in ("learn", "keep", "none"):
    raise SystemExit(f"PA_PRODUCT_MODE must be learn, keep or none (got {MODE})")
SETTINGS = {"mode": MODE, "fields": COLS, "dropout": DROPOUT, "test_start": str(TEST_START.date()), "seed": SEED}
COUNTS = {}


def _blank(s):
    return s.isna() | s.astype(str).str.strip().str.upper().isin(BLANK)


def _log(step, d):
    if hasattr(pb, "log_step"):
        pb.log_step("all", step, d)


_load = pb.load


def load(*args, **kwargs):
    d = _load(*args, **kwargs)
    missing = [c for c in COLS if c not in d]
    if missing:
        raise SystemExit(f"{missing} not in the loaded data - product_fix has nothing to change")
    dates = pd.to_datetime(d[pb.DATE], errors="coerce")
    visit = d[pb.CSN].astype(str)
    # the CPT-range filter runs AFTER this patch; a visit's window is decided on the lines that survive it, so the
    # first date and the blank check use in-range lines only (otherwise a non-radiology April line can pull a May
    # radiology visit into "training" and the test set changes)
    c = d[pb.CPT].astype(str).str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
    n = pd.to_numeric(c.where(c.str.fullmatch(r"\d{5}")), errors="coerce")
    inr = n.between(LO, HI).values if RANGE else np.ones(len(d), bool)
    first = dates.where(inr).groupby(visit).transform("min")   # a visit belongs to the window of its first date
    tp = ((first < TEST_START).fillna(False) & inr).values     # in-range lines of training-period visits only
    pblank = _blank(d[PRODUCT]).values & inr
    both = pblank & _blank(d["PLACE_OF_SERVICE_CODE"]).values if "PLACE_OF_SERVICE_CODE" in d else pblank
    COUNTS.update(train_lines=int(tp.sum()), train_product_blank=int((tp & pblank).sum()),
                  train_product_and_pos_blank=int((tp & both).sum()), test_product_blank=int((~tp & pblank).sum()))
    print(f"  product_fix [{MODE}]: in-range training-period lines {tp.sum():,}; product blank {(tp & pblank).sum():,} "
          f"(of which place of service also blank {(tp & both).sum():,}); test-period product blank {(~tp & pblank).sum():,}")
    if MODE == "learn":
        # whole visits: a training-period visit with any blank-product line is dropped entirely, so no visit gets a
        # new first date and moves into the test window (dropping single lines moved 15 services into test)
        bad = pd.Series(tp & pblank).groupby(visit.values).transform("any").values
        COUNTS["train_visits_dropped"] = int(visit[bad].nunique())
        COUNTS["train_lines_dropped"] = int(bad.sum())
        d, tp = d[~bad].reset_index(drop=True), tp[~bad]
        print(f"  product_fix [learn]: dropped {COUNTS['train_visits_dropped']:,} training-period visits "
              f"({COUNTS['train_lines_dropped']:,} lines) that had a blank product")
        _log("4c. training-period visits with a blank product dropped (product_fix learn)", d)
    if MODE == "none":
        d[PRODUCT] = pd.NA
        _log("4c. product removed as a signal (product_fix none)", d)
    rng = np.random.default_rng(SEED)
    for c in COLS:
        if MODE == "none" and c == PRODUCT:
            continue
        drop = tp & (rng.random(len(d)) < DROPOUT)
        d[c] = d[c].astype("object")
        d.loc[drop, c] = pd.NA
        COUNTS[f"dropout_{c}"] = int(drop.sum())
        print(f"  product_fix [{MODE}]: {c} blanked on {drop.sum():,} training-period lines ({DROPOUT:.0%})")
    return d


_fit = pb.fit_categories


def fit_categories(train, cols, min_count=20):
    cats = _fit(train, cols, min_count)
    for c in COLS:
        if c in cats:
            before = len(cats[c])
            cats[c] = [] if (MODE == "none" and c == PRODUCT) else \
                [v for v in cats[c] if str(v).strip().upper() not in BLANK]
            print(f"  product_fix: {c} values {before} -> {len(cats[c])} (blank is missing, not a category)")
        else:
            print(f"  product_fix: NOTE {c} is not a categorical feature of this model - nothing to clean")
    return cats


pb.load = load
pb.fit_categories = fit_categories
pe.fit_categories = fit_categories
