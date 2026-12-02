"""The combined four-strategy book at larger sizes (same construction as engine_combo.py).

Size x1 = the largest target gross is 0.95 of the engine's $57MM gross target (as in engine_combo.py). At larger
sizes the engine scales every position down on days when the target gross exceeds $57MM.

Usage: python engine_combo_size.py <repo root> <folder holding sweep_*_pnl.csv>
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


rows, yearly = {}, {}
for h in (20, 60):
    b = books(h)
    cols = sorted(set().union(*[set(f.columns) for f, _ in b.values()]))
    mult = {
        "equal_gross": {k: 1.0 / f.abs().sum(axis=1).loc["2020-03-03":].mean() for k, (f, s) in b.items()},
        "equal_vol": {k: s / P[f"{NAMES[k]} | {h}d"].std(ddof=1) for k, (f, s) in b.items()},
    }
    for scheme, a in mult.items():
        comb = sum((f * a[k]).reindex(columns=cols).fillna(0.0) for k, (f, s) in b.items())
        base = 0.95 / comb.abs().sum(axis=1).max()
        tgt = comb.abs().sum(axis=1) * base * 57.0  # target gross at size x1, $MM
        for size in (1.0, 1.25, 1.5, 2.0, 3.0):
            m, _, res = run_engine("x", comb, base * size)
            d = res.daily
            r = d["pnl"] / 1e7
            cut = d["gross_scale"] if "gross_scale" in d else pd.Series(1.0, index=d.index)
            rows[(scheme, h, size)] = {
                "sharpe": m["sharpe_project"], "net_fin": m["sharpe_net_fin"], "t": m["sharpe_project"] * math.sqrt(len(d) / 252),
                "ex2020": sh(r[d.index.year > 2020]), "pnl_k": m["ann_pnl_k"], "costs_k": m["ann_costs_k"], "vol_pct": m["ann_vol_pct"],
                "avg_gmv": m["avg_gmv_mm"], "max_gmv": m["max_gmv_mm"], "breach": m["breach_days"], "days_cut_back": int((cut < 0.999).sum()),
                "maxdd_pct": m["maxdd_pct"], "maxdd_usd_k": m["maxdd_usd_k"], "worst_day_k": m["worst_day_k"], "p90_unfilled": m["p90_unfilled"],
                "max_abs_dv01": m["max_abs_dv01"], "net_expo_mm": m["avg_net_expo_mm"],
            }
            yearly[(scheme, h, size)] = r.groupby(d.index.year).apply(sh).round(2).to_dict()
            d[["pnl", "gmv", "long_mv", "short_mv", "costs"]].to_csv(S / f"combo_{scheme}_{h}d_size{size:g}_daily.csv")
            print("done:", scheme, h, size, flush=True)
        print(scheme, h, "target gross at size x1, $MM: mean", round(tgt.mean(), 1), "median", round(tgt.median(), 1), "p95", round(tgt.quantile(0.95), 1), "max", round(tgt.max(), 1))

out = pd.DataFrame(rows).T
out.index.names = ["weights", "hold_d", "size"]
out.to_csv(S / "engine_combo_size.csv")
print(out.round(2).to_string())
print("\nStatement's Sharpe by year")
print(pd.DataFrame(yearly).T.to_string())
