"""
payer_drift.py - why does the model miss PA at one payer (e.g. MVP)? Compares the payer's radiology PA history in
training with the test months: did its PA rate rise, did PA move to new CPTs or plans, or is it a few odd lines?

Loads the radiology lines (same loader, label and cleaning as the training run) for all years and prints, for every
payer whose cleaned name contains --payer:
  1. lines / visits / PA rate per year (and per month in the last year)
  2. the same per plan
  3. CPTs carrying the PA lines: training years vs the test window, with each CPT's PA rate in both
Aggregates only (no CSN, patient or diagnosis). Writes payer_drift_<name>.txt.

  PA_LABEL_COL=LABEL_V7_STRICT PA_QUALITY_MODE=exclude python payer_drift.py --payer "MVP" --test-start 2026-05-01 --test-end 2026-07-31
"""
import argparse
import os

import pandas as pd

os.environ.setdefault("PA_LABEL_COL", "LABEL_V7_STRICT")
os.environ.setdefault("PA_QUALITY_MODE", "exclude")
import pa_exp_rad  # noqa: F401,E402  (radiology filter on load)
import pa_base_adapter as pb  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--payer", required=True, help="text contained in the cleaned payer name, e.g. MVP")
ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025, 2026])
ap.add_argument("--test-start", default="2026-05-01")
ap.add_argument("--test-end", default="2026-07-31")
ap.add_argument("--top", type=int, default=15)
a = ap.parse_args()

import pyarrow.fs as pafs  # noqa: E402
raw = [c for c in pb.BASE_FEATS if c not in (pb.PAYOR_F, pb.PLAN_F)] + [pb.PAYOR_NAME, pb.PLAN_NAME]
cols = list(dict.fromkeys([pb.CSN, pb.LABEL, pb.DATE, pb.FILING] + raw))
d = pb.load(a.years, cols, 1.0, pafs.S3FileSystem())
dt = pd.to_datetime(d[pb.DATE], errors="coerce")
d["period"] = "train"
d.loc[dt >= pd.Timestamp(a.test_start), "period"] = "test"
d.loc[dt > pd.Timestamp(a.test_end) + pd.Timedelta(days=1), "period"] = "after"     # months after the test window
d["year"], d["month"] = dt.dt.year, dt.dt.to_period("M").astype(str)
m = d[d[pb.PAYOR_F].astype(str).str.upper().str.contains(a.payer.upper(), regex=False)]
lines = []


def show(title, t):
    s = f"\n== {title}\n{t.to_string()}"
    print(s)
    lines.append(s)


def agg(g):
    return g.agg(lines=("y", "size"), visits=(pb.CSN, "nunique"), PA_lines=("y", "sum"), PA_rate=("y", "mean")).round(4)


show(f"payers matching '{a.payer}'", m[pb.PAYOR_F].value_counts())
show("per year", agg(m.groupby([pb.PAYOR_F, "year"])))
show(f"per month, {max(a.years)}", agg(m[m.year == max(a.years)].groupby("month")))
show("per plan and period", agg(m.groupby([pb.PLAN_F, "period"])).unstack("period"))
for per in ("train", "test"):
    x = m[m.period == per]
    t = agg(x.groupby(pb.CPT)).sort_values("PA_lines", ascending=False).head(a.top)
    show(f"CPTs with most PA lines, {per}", t)
# CPTs that carry PA in test: their PA rate at this payer in training
tc = agg(m[m.period == "test"].groupby(pb.CPT)).query("PA_lines > 0")
tr = agg(m[m.period == "train"].groupby(pb.CPT))
show("test PA CPTs vs the same CPT in training (this payer)",
     tc[["lines", "PA_lines", "PA_rate"]].join(tr[["lines", "PA_rate"]], rsuffix="_train").sort_values("PA_lines", ascending=False).head(a.top))
oth = agg(d[d.period == "train"].groupby(pb.CPT))[["PA_rate"]].rename(columns={"PA_rate": "PA_rate_all_payers_train"})
show("same CPTs, all payers in training", tc[["PA_lines"]].join(oth).sort_values("PA_lines", ascending=False).head(a.top))
out = f"payer_drift_{a.payer.replace(' ', '_').lower()}.txt"
open(out, "w").write("\n".join(lines))
print(f"\n-> {out}  (aggregates only)")
os._exit(0)
