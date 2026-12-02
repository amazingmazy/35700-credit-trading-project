"""Does adding the NAV discount book change the combined book? Four strategies against five, one full backtest each.

Four  = loans vs HYG, IG hazard raw edge, IG carry + roll-down, HY hazard raw edge   (as engine_combo.py)
Five  = the four plus NAV discount at the T-1 close (25 credit funds, ranked within bucket)

Usage: python engine_combo_nav.py <repo root> <folder holding sweep_*_pnl.csv>
"""
import math
import pathlib
import sys

REPO, S = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2])
sys.path.insert(0, str(REPO / "scripts" / "audit"))
from common import *  # noqa: E402,F401,F403

P = pd.concat([pd.read_csv(S / "sweep_xs_pnl.csv", index_col=0, parse_dates=True),
               pd.read_csv(S / "sweep_pairs_pnl.csv", index_col=0, parse_dates=True)], axis=1)
NAMES = {"Loans": "BKLN+SRLN vs HYG, data duration", "IGgap": "Hazard raw edge, IG", "IGcarry": "IG spread carry + roll-down",
         "HYgap": "Hazard raw edge, HY", "NAV": "NAV discount T-1 close"}
FOUR = ["Loans", "IGgap", "IGcarry", "HYgap"]
sh = lambda x: math.sqrt(252) * x.mean() / x.std(ddof=1)  # noqa: E731

fit_ig, fit_hy = signals.hazard_edge_fit(p, ig, 3.0, 3), signals.hazard_edge_fit(p, hy, 1.0, 2)
roll_ig = signals.rolldown_pct(fit_ig, ttm[ig], dur[ig], per_bp=True)
sig_nav = signals.nav_discount_lagged(p)
nav_cols = [c for c in credit if c in sig_nav.columns]
XS = {
    "IGgap": carried_weights(fit_ig.edges.shift(1), ig) + (False,),
    "IGcarry": carried_weights(((gs[ig] / 100 + roll_ig) / dur[ig]).shift(1), ig) + (True,),
    "HYgap": carried_weights(fit_hy.edges.shift(1), hy) + (False,),
    "NAV": carried_weights(sig_nav, nav_cols, groups) + (False,),
}
pos0 = {leg: pair_position(leg).fillna(0.0) for leg in ("BKLN", "SRLN")}


def books(h):
    out = {}
    w = pd.DataFrame({leg: (pos0[leg].rolling(h, min_periods=1).mean() if h > 1 else pos0[leg]) for leg in pos0})
    w["HYG"] = -w.sum(axis=1)
    out["Loans"] = (with_hedge(w, H), 0.9 / (2.1 * 2 + 0.2))
    for key, (w0, first, per_dur) in XS.items():
        w = w0.rolling(h, min_periods=1).mean() if h > 1 else w0
        if per_dur:
            w = (w / dlag[list(w.columns)]).fillna(0.0)
        w = per_gross(w)
        w.loc[w.index < first] = 0.0
        full = with_hedge(w, H)
        out[key] = (full, 0.95 / full.abs().sum(axis=1).max())
    return out


rows, yearly, pnl = {}, {}, {}
for h in (5, 20, 60):
    b = books(h)
    cols = sorted(set().union(*[set(f.columns) for f, _ in b.values()]))
    mult = {
        "equal_gross": {k: 1.0 / f.abs().sum(axis=1).loc["2020-03-03":].mean() for k, (f, s) in b.items()},
        "equal_vol": {k: s / P[f"{NAMES[k]} | {h}d"].std(ddof=1) for k, (f, s) in b.items()},
    }
    sep = pd.DataFrame({k: P[f"{NAMES[k]} | {h}d"] for k in NAMES})
    print(f"\nhold {h}: Sharpe of each separate run:", sep.apply(sh).round(2).to_dict())
    print(f"hold {h}: correlation of NAV discount daily PnL with the others:", sep.corr()["NAV"].drop("NAV").round(2).to_dict())
    for scheme, a in mult.items():
        for label, keys in (("four", FOUR), ("five", FOUR + ["NAV"])):
            comb = sum((b[k][0] * a[k]).reindex(columns=cols).fillna(0.0) for k in keys)
            m, _, res = run_engine("x", comb, 0.95 / comb.abs().sum(axis=1).max())
            d = res.daily
            r = d["pnl"] / 1e7
            pnl[(scheme, h, label)] = d["pnl"]
            rows[(scheme, h, label)] = {
                "sharpe": m["sharpe_project"], "net_fin": m["sharpe_net_fin"], "t": m["sharpe_project"] * math.sqrt(len(d) / 252),
                "ex2020": sh(r[d.index.year > 2020]), "pnl_k": m["ann_pnl_k"], "costs_k": m["ann_costs_k"], "vol_pct": m["ann_vol_pct"],
                "avg_gmv": m["avg_gmv_mm"], "max_gmv": m["max_gmv_mm"], "breach": m["breach_days"], "maxdd_pct": m["maxdd_pct"],
                "worst_day_k": m["worst_day_k"], "p90_unfilled": m["p90_unfilled"],
            }
            yearly[(scheme, h, label)] = r.groupby(d.index.year).apply(sh).round(2).to_dict()
            print("done:", scheme, h, label, flush=True)
        x, y = pnl[(scheme, h, "five")], pnl[(scheme, h, "four")]
        dlt = x / x.std(ddof=1) - y / y.std(ddof=1)
        rows[(scheme, h, "five")]["t_of_difference_vs_four"] = dlt.mean() / dlt.std(ddof=1) * math.sqrt(len(dlt))
        rows[(scheme, h, "five")]["years_five_higher"] = int((pd.Series(yearly[(scheme, h, "five")]) > pd.Series(yearly[(scheme, h, "four")])).sum())

out = pd.DataFrame(rows).T
out.index.names = ["weights", "hold_d", "strategies"]
out.to_csv(S / "engine_combo_nav.csv")
print()
print(out.round(2).to_string())
print("\nStatement's Sharpe by year")
print(pd.DataFrame(yearly).T.to_string())
