"""Full backtest (scaffold engine) of a curve-gap book built from saved edges, or the deck's spread fit.

Book construction is the deck's (scripts/session_2026-11-30/engine_ig_edges.py): edges lagged one day, zero-sum
rank weights with the corrected carry-forward, h-day hold = mean of the last h days' weights, duration-matched
Treasury hedge, largest target gross = 0.95 of the engine's gross target.

Usage: python hazard_curve_backtest.py <repo root> <IG|HY> <label> <edges csv | "spread"> <holds e.g. 1,5,20,60> <output csv>
Appends one row per hold to the output csv and the daily PnL to <output>_pnl_<label>_<hold>d.csv.
"""
import math
import pathlib
import sys

REPO, BUCKET, LABEL, SRC = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], sys.argv[4]
HOLDS = [int(x) for x in sys.argv[5].split(",")]
sys.path.insert(0, str(REPO / "scripts" / "audit"))
from common import *  # noqa: E402,F401,F403

OUTCSV = pathlib.Path(sys.argv[6])  # after the import: common defines its own OUT

cols = ig if BUCKET == "IG" else hy
if SRC == "spread":
    lam, n = (3.0, 3) if BUCKET == "IG" else (1.0, 2)
    edges = signals.hazard_edge_fit(p, cols, lam, n).edges
else:
    edges = pd.read_csv(SRC, index_col=0, parse_dates=True).reindex(index=p.dates, columns=cols)

w0, first = carried_weights(edges.shift(1), cols)
rows = []
for h in HOLDS:
    w = held(w0, h)
    w.loc[w.index < first] = 0.0
    full = with_hedge(w, H)
    m, by_year, res = run_engine(f"{LABEL} {h}d", full, 0.95 / full.abs().sum(axis=1).max())
    d = res.daily
    r = d["pnl"] / 1e7
    paper = (w.shift(1) * xr[cols]).sum(axis=1).loc[first:]
    rows.append({"bucket": BUCKET, "label": LABEL, "hold_d": h, "sharpe": m["sharpe_project"], "net_fin": m["sharpe_net_fin"],
                 "t": m["sharpe_project"] * math.sqrt(len(d) / 252), "ex2020": stats.sharpe(r[d.index.year > 2020]),
                 "paper_no_costs": stats.sharpe(paper), "pnl_k": m["ann_pnl_k"], "costs_k": m["ann_costs_k"], "vol_pct": m["ann_vol_pct"],
                 "avg_gmv_mm": m["avg_gmv_mm"], "maxdd_pct": m["maxdd_pct"], "worst_day_k": m["worst_day_k"],
                 "p90_unfilled": m["p90_unfilled"], "breach_days": m["breach_days"], "first": str(pd.Timestamp(first).date()),
                 **{f"sh_{k}": v for k, v in by_year.items()}})
    d[["pnl"]].to_csv(OUTCSV.with_name(f"{OUTCSV.stem}_pnl_{LABEL}_{h}d.csv"))
    print("done:", LABEL, h, "sharpe %.2f" % m["sharpe_project"], flush=True)
out = pd.DataFrame(rows)
out.to_csv(OUTCSV, mode="a", header=not OUTCSV.exists(), index=False)
