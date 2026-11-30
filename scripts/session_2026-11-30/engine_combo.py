"""One full backtest of a combined book: loans vs HYG + IG hazard raw edge + IG carry + roll-down + HY hazard raw edge.

Each book is built as in scripts/audit (rank or pair weights, h-day hold = mean of the last h days' weights,
duration-matched Treasury hedge). The four weight frames are added with fixed multipliers and the sum is scaled so
its largest target gross is 0.95 of the engine's gross target.

Multipliers:
  equal_vol   : each book gets the same full-sample PnL volatility (taken from the separate runs in sweep_*_pnl.csv)
  equal_gross : each book gets the same average target gross

Usage: python engine_combo.py <repo root> <scratch dir>
"""
import math
import pathlib
import sys

REPO, S = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2])
sys.path.insert(0, str(REPO / "scripts" / "audit"))
from common import *  # noqa: E402,F401,F403

P = pd.concat([pd.read_csv(S / "sweep_xs_pnl.csv", index_col=0, parse_dates=True),
               pd.read_csv(S / "sweep_pairs_pnl.csv", index_col=0, parse_dates=True)], axis=1)
NAMES = {"Loans": "BKLN+SRLN vs HYG, data duration", "IGgap": "Hazard raw edge, IG",
         "IGcarry": "IG spread carry + roll-down", "HYgap": "Hazard raw edge, HY"}
sh = lambda x: math.sqrt(252) * x.mean() / x.std(ddof=1)  # noqa: E731

fit_ig, fit_hy = signals.hazard_edge_fit(p, ig, 3.0, 3), signals.hazard_edge_fit(p, hy, 1.0, 2)
roll_ig = signals.rolldown_pct(fit_ig, ttm[ig], dur[ig], per_bp=True)
w_iggap, f_iggap = carried_weights(fit_ig.edges.shift(1), ig)
w_hygap, f_hygap = carried_weights(fit_hy.edges.shift(1), hy)
w_carry, f_carry = carried_weights(((gs[ig] / 100 + roll_ig) / dur[ig]).shift(1), ig)
pos0 = {leg: pair_position(leg).fillna(0.0) for leg in ("BKLN", "SRLN")}


def books(h):
    """Ticker-labelled weights incl. hedge legs for each book, and the scale each used in its separate run."""
    out = {}
    w = pd.DataFrame({leg: (pos0[leg].rolling(h, min_periods=1).mean() if h > 1 else pos0[leg]) for leg in pos0})
    w["HYG"] = -w.sum(axis=1)
    out["Loans"] = (with_hedge(w, H), 0.9 / (2.1 * 2 + 0.2))
    for key, w0, first, per_dur in (("IGgap", w_iggap, f_iggap, False), ("IGcarry", w_carry, f_carry, True), ("HYgap", w_hygap, f_hygap, False)):
        w = w0.rolling(h, min_periods=1).mean() if h > 1 else w0
        if per_dur:
            w = (w / dlag[list(w.columns)]).fillna(0.0)
        w = per_gross(w)
        w.loc[w.index < first] = 0.0
        full = with_hedge(w, H)
        out[key] = (full, 0.95 / full.abs().sum(axis=1).max())
    return out


rows, yearly, pnl_year, shares = {}, {}, {}, {}
for h in (1, 5, 20, 60):
    b = books(h)
    cols = sorted(set().union(*[set(f.columns) for f, _ in b.values()]))
    mult = {
        "equal_vol": {k: s / P[f"{NAMES[k]} | {h}d"].std(ddof=1) for k, (f, s) in b.items()},
        "equal_gross": {k: 1.0 / f.abs().sum(axis=1).loc["2020-03-03":].mean() for k, (f, s) in b.items()},
    }
    for scheme, a in mult.items():
        parts = {k: (f * a[k]).reindex(columns=cols).fillna(0.0) for k, (f, s) in b.items()}
        comb = sum(parts.values())
        scale = 0.95 / comb.abs().sum(axis=1).max()
        m, by_net, res = run_engine(f"combo {scheme} {h}d", comb, scale)
        d = res.daily
        r = d["pnl"] / 1e7
        g = {k: v.abs().sum(axis=1).mean() for k, v in parts.items()}
        shares[(scheme, h)] = {k: round(v / sum(g.values()), 2) for k, v in g.items()}
        sum_sep = sum(P[f"{NAMES[k]} | {h}d"] * (a[k] / s) for k, (f, s) in b.items())  # same multipliers on the separate runs
        rows[(scheme, h)] = {
            "statement": m["sharpe_project"], "sum_of_separate_runs": sh(sum_sep), "net_fin": m["sharpe_net_fin"],
            "t_statement": m["sharpe_project"] * math.sqrt(len(d) / 252), "statement_ex2020": sh(r[d.index.year > 2020]),
            "statement_ex_MarApr20": sh(r[~((d.index.year == 2020) & d.index.month.isin([3, 4]))]),
            "pnl_k": m["ann_pnl_k"], "costs_k": m["ann_costs_k"], "vol_pct": m["ann_vol_pct"], "avg_gmv_mm": m["avg_gmv_mm"],
            "max_gmv_mm": m["max_gmv_mm"], "maxdd_pct": m["maxdd_pct"], "maxdd_usd_k": m["maxdd_usd_k"], "worst_day_k": m["worst_day_k"],
            "net_expo_mm": m["avg_net_expo_mm"], "avg_dv01": m["avg_dv01"], "max_abs_dv01": m["max_abs_dv01"],
            "breach_days": m["breach_days"], "median_unfilled": m["median_unfilled"], "p90_unfilled": m["p90_unfilled"], "n_days": len(d),
        }
        yearly[(scheme, h)] = r.groupby(d.index.year).apply(sh).round(2).to_dict()
        pnl_year[(scheme, h)] = (d["pnl"].groupby(d.index.year).sum() / 1e3).round(0).to_dict()
        d[["pnl", "gmv", "long_mv", "short_mv", "costs"]].to_csv(S / f"combo_{scheme}_{h}d_daily.csv")
        print("done:", scheme, h, flush=True)

out = pd.DataFrame(rows).T.sort_index()
out.index.names = ["weights", "hold_d"]
out.to_csv(S / "engine_combo.csv")
A = ["statement", "sum_of_separate_runs", "net_fin", "t_statement", "statement_ex2020", "statement_ex_MarApr20", "pnl_k", "costs_k", "vol_pct"]
B = ["avg_gmv_mm", "max_gmv_mm", "maxdd_pct", "maxdd_usd_k", "worst_day_k", "net_expo_mm", "avg_dv01", "max_abs_dv01", "breach_days", "median_unfilled", "p90_unfilled", "n_days"]
print("\nCombined book, one full backtest per row")
print(out[A].round(2).to_string())
print()
print(out[B].round(2).to_string())
print("\nStatement's Sharpe by year")
print(pd.DataFrame(yearly).T.sort_index().to_string())
print("\nPnL by year, $k")
print(pd.DataFrame(pnl_year).T.sort_index().to_string())
print("\nShare of average target gross by book")
print(pd.DataFrame(shares).T.sort_index().to_string())
