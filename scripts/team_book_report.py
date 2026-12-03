"""Analytics for the committed strategy set (TeamBook), as CSV tables. The notebook notebooks/team_book.ipynb shows
the same analysis with charts; both use src/research/team_book_analytics.py.

    python scripts/team_book_report.py [--out results/team_book] [--rerun]
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import warnings

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from src.data_loader import DataLoader  # noqa: E402
from src.research.team_book_analytics import analyze, robustness, run_books, run_one  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "results" / "team_book"))
ap.add_argument("--rerun", action="store_true")
ap.add_argument("--only", default=None, help="run just this one book (for running variants in parallel)")
args = ap.parse_args()
OUT = pathlib.Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
md = DataLoader(ROOT / "data").load()
if args.only:
    run_one(md, args.only, OUT, args.rerun)
    sys.exit(0)
runs = run_books(md, cache_dir=OUT, rerun=args.rerun, variants=True)
A = analyze(md, runs)
robustness(md, runs).to_csv(OUT / "robustness.csv")
print(robustness(md, runs).round(2).to_string())

for name in ["perf", "execution", "betas", "sleeves", "regimes", "episodes", "annual", "monthly", "rolling_corr",
             "sleeve_pnl"]:
    A[name].to_csv(OUT / f"{name}.csv")
for k, c in A["corr"].items():
    c.to_csv(OUT / f"corr_{k.split()[0].lower()}.csv")

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
for name in ["perf", "execution", "betas", "sleeves", "episodes", "annual"]:
    print(f"\n==== {name}")
    print(A[name].round(2).to_string())
print("\n==== regimes")
print(A["regimes"].iloc[:, :9].round(2).to_string())
