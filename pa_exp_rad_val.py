"""
pa_exp_rad_val.py - pa_exp_rad.py (radiology filter, PAT_AGE, categorical patch) + saves the validation predictions.

Use with --val-start for a time-based validation window and WITHOUT --refit-full, so the saved model never
trained on the validation months. The validation set is then a true hold-out: early stopping and the cut-off
are both chosen on it, and the test months are only scored.

  PA_VAL_OUT=<run>/val_preds.parquet python pa_exp_rad_val.py baselines ... --val-start 2026-02-01
  (run_rad.sh sets PA_VAL_OUT and the script name: RAD_SCRIPT=pa_exp_rad_val.py)

val_preds.parquet holds, per validation line: CSN, FINAL_CPT, FILING_ORDER_C, SVC_DATE, y, p. Keep it on EFS.
"""
import os

import pa_exp_rad  # noqa: F401  (radiology filter, PAT_AGE, categorical patch)
import pa_base_adapter as pb
import pa_experiments as pe

_train = pe.train_lgb


def train_lgb(df, feats, rounds=2000):
    m, cats = _train(df, feats, rounds)
    out = os.environ.get("PA_VAL_OUT")
    if out:
        if pe.REFIT_FULL:
            print("   WARNING: --refit-full is on, so the model has seen the validation lines; val_preds not saved")
            return m, cats
        _, va_i = pe.val_split(df)
        va = df.iloc[va_i]
        p = m.predict(pe.apply_categories(va, cats, feats))         # early-stopped model (best iteration)
        keep = [c for c in [pb.CSN, pb.CPT, pb.FILING, "SVC_DATE", "y"] if c in va.columns]
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        va[keep].assign(p=p).to_parquet(out, index=False)
        print(f"   validation predictions: {len(va):,} lines ({va.SVC_DATE.min():%Y-%m-%d}..{va.SVC_DATE.max():%Y-%m-%d}) -> {out}")
    return m, cats


pe.train_lgb = train_lgb

if __name__ == "__main__":
    pe.main()
