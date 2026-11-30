"""Full backtest (scaffold engine) of the two IG curve-gap books that so far had only the simplified calculation.

Strategy 2: hazard raw edge, IG        signal = fit_ig.edges.shift(1)
Strategy 4: hazard edge deviation z, IG signal = edge_deviation_z(fit_ig.edges)   (lagged one day inside)

Same construction as scripts/audit/paper_books.py (rank weights, corrected carry-forward, h-day hold = mean of
the last h days' weights, duration-matched Treasury hedge) and the same engine call as scripts/audit/engine_runs.py.
Scale: largest target gross = 0.95 of the engine's gross target (the convention of the IG carry + roll-down runs).

Usage: python engine_ig_edges.py <repo root> <output csv>
"""
import math
import pathlib
import sys

REPO = pathlib.Path(sys.argv[1]).resolve()
OUTCSV = pathlib.Path(sys.argv[2])
sys.path.insert(0, str(REPO / "scripts" / "audit"))
from common import *  # noqa: E402,F401,F403

fit_ig = signals.hazard_edge_fit(p, ig, 3.0, 3)
SIGS = {
    "2 IG hazard raw edge": fit_ig.edges.shift(1),
    "4 IG hazard edge deviation z": signals.edge_deviation_z(fit_ig.edges),
}
HOLDS = (1, 5, 20, 60)
rows, yrs, pnl_year, held_pos = {}, {}, {}, {}
inv = {v: k for k, v in sym.items()}

for label, sig in SIGS.items():
    w0, first = carried_weights(sig, ig)
    for h in HOLDS:
        w = held(w0, h)
        w.loc[w.index < first] = 0.0
        full = with_hedge(w, H)
        scale = 0.95 / full.abs().sum(axis=1).max()
        m, by_year_net, res = run_engine(f"{label}, {h}d", full, scale)
        d = res.daily
        r = d["pnl"] / 1e7
        m["sharpe_by_hand_all_days"] = math.sqrt(252) * r.mean() / r.std(ddof=1)
        m["n_days"] = len(d)
        m["first_book"] = str(first.date())
        m["inactive_days"] = int((d["gmv"] == 0).sum())
        m["t_project"] = m["sharpe_project"] * math.sqrt(len(d) / 252)
        m["project_ex2020"] = stats.sharpe(r[d.index.year > 2020])
        rows[(label, h)] = m
        yrs[(label, h)] = by_year_net
        pnl_year[(label, h)] = (d["pnl"].groupby(d.index.year).sum() / 1e3).round(0).to_dict()
        if h == 20:
            pos_mm = res.positions.rename(columns=inv)[ig + anch] * p.close[ig + anch] / 1e6
            held_pos[label] = pos_mm.loc[first:].mean().round(2)
            long_share = (w.loc[first:] > 0).mean().round(3)
            held_pos[label + " | share of days long"] = long_share
        print("done:", label, h, flush=True)

out = pd.DataFrame(rows).T
out.index.names = ["strategy", "hold_d"]
out.to_csv(OUTCSV)
SHOW = ["avg_gmv_mm", "max_gmv_mm", "ann_pnl_k", "ann_costs_k", "ann_vol_pct", "sharpe_project", "sharpe_by_hand_all_days",
        "t_project", "project_ex2020", "sharpe_net_fin", "t_net_fin", "net_fin_ex2020", "net_fin_ex_MarApr20"]
SHOW2 = ["maxdd_pct", "maxdd_usd_k", "worst_day_k", "avg_net_expo_mm", "avg_dv01", "max_abs_dv01", "breach_days",
         "median_unfilled", "p90_unfilled", "n_days", "inactive_days", "first_book"]
print("\nEngine runs ($10MM capital, 3% cap, fills at the close, $0.0035 a share on every leg)")
print(out[SHOW].astype(float).round(2).to_string())
print()
print(out[SHOW2].to_string(float_format=lambda v: f"{v:.2f}"))
print("\nSharpe by year, net of financing")
print(pd.DataFrame(yrs).T.to_string())
print("\nPnL by year, $k")
print(pd.DataFrame(pnl_year).T.to_string())
print("\n20-day hold: average position $MM (funds then hedge legs), and share of days the target weight is long")
print(pd.DataFrame(held_pos).to_string())
