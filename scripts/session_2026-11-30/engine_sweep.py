"""Full backtest (scaffold engine) of every book in docs/results_audit.md sections 5 and 6 at holds 1, 5, 20, 60.

Book construction follows scripts/audit/paper_books.py; the engine call follows scripts/audit/engine_runs.py.
Not included: the 3PM residual books (their target is a factor residual, which needs a reference-ETF leg the
audit scripts do not build).

Usage: python engine_sweep.py <repo root> <xs|pairs> <output dir>
"""
import math
import pathlib
import sys

REPO, MODE, OUTDIR = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2], pathlib.Path(sys.argv[3])
sys.path.insert(0, str(REPO / "scripts" / "audit"))
from common import *  # noqa: E402,F401,F403

HOLDS = (1, 5, 20, 60)
rows, pnls = {}, {}


def run(label, h, full, scale, first):
    m, _, res = run_engine(label, full, scale)
    d = res.daily
    r = d["pnl"] / 1e7
    rows[(label, h)] = {
        "statement": m["sharpe_project"], "net_fin": m["sharpe_net_fin"], "t_statement": m["sharpe_project"] * math.sqrt(len(d) / 252),
        "statement_ex2020": stats.sharpe(r[d.index.year > 2020]), "pnl_k": m["ann_pnl_k"], "costs_k": m["ann_costs_k"],
        "avg_gmv_mm": m["avg_gmv_mm"], "maxdd_pct": m["maxdd_pct"], "worst_day_k": m["worst_day_k"],
        "p90_unfilled": m["p90_unfilled"], "breach_days": m["breach_days"], "first": str(pd.Timestamp(first).date()),
    }
    pnls[f"{label} | {h}d"] = d["pnl"]
    print("done:", label, h, flush=True)


def xs(label, sig, cols, grp=None, per_dur=False, hedge=True):
    cols = [c for c in cols if c in sig.columns]
    w0, first = carried_weights(sig, cols, grp)
    for h in HOLDS:
        w = w0.rolling(h, min_periods=1).mean() if h > 1 else w0
        if per_dur:
            w = (w / dlag[cols]).fillna(0.0)
        w = per_gross(w)
        w.loc[w.index < first] = 0.0
        full = with_hedge(w, H) if hedge else w
        run(label, h, full, 0.95 / full.abs().sum(axis=1).max(), first)


if MODE == "xs":
    fit_ig, fit_hy = signals.hazard_edge_fit(p, ig, 3.0, 3), signals.hazard_edge_fit(p, hy, 1.0, 2)
    roll_ig = signals.rolldown_pct(fit_ig, ttm[ig], dur[ig], per_bp=True)
    xs("Hazard raw edge, IG", fit_ig.edges.shift(1), ig)
    xs("Hazard edge deviation z, IG", signals.edge_deviation_z(fit_ig.edges), ig)
    xs("Hazard raw edge, HY", fit_hy.edges.shift(1), hy)
    xs("Hazard edge deviation z, HY", signals.edge_deviation_z(fit_hy.edges), hy)
    xs("IG spread carry + roll-down", ((gs[ig] / 100 + roll_ig) / dur[ig]).shift(1), ig, per_dur=True)
    xs("IG spread roll-down only", (roll_ig / dur[ig]).shift(1), ig, per_dur=True)
    sig_nav, sig_nav3 = signals.nav_discount_lagged(p), signals.nav_discount_3pm(p)
    xs("NAV discount T-1 close", sig_nav, credit, groups)
    xs("NAV discount T-1 close (liquid)", sig_nav, liquid, groups)
    xs("NAV discount 3PM", sig_nav3, credit, groups)
    xs("NAV discount 3PM (liquid)", sig_nav3, liquid, groups)
    fit_ust = hazard.fit_curve_panel(ylds[ust], ttm[ust], None, lam=2.0, n_terms=3)
    roll_ust = signals.rolldown_pct(fit_ust, ttm[ust], dur[ust])
    curve_ust = [t for t in ust if dur[t].median() >= 1.0]
    xs("Rates carry + roll-down (no hedge)", ((ylds[ust].sub(bill * 100, axis=0) + roll_ust) / dur[ust]).shift(1), curve_ust,
       per_dur=True, hedge=False)
    tier, sig_lev, sig_naive = merton_tier_signals()
    xs("Merton leverage edge vs HYG", sig_lev, tier)
    xs("Naive spread-gap edge vs HYG", sig_naive, tier)
else:
    dur_alt = dur.copy()
    dur_alt[["BKLN", "SRLN"]] = 0.25
    H_alt = anchor_dollars(dur_alt)
    raw = {leg: pair_position(leg) for leg in ("BKLN", "SRLN", "SPHY", "USHY", "JNK", "SHYG", "SJNK")}
    books = [((leg,), "data duration", H) for leg in raw] + [(("BKLN", "SRLN"), "data duration", H)]
    books += [(("BKLN",), "loan duration 0.25", H_alt), (("SRLN",), "loan duration 0.25", H_alt), (("BKLN", "SRLN"), "loan duration 0.25", H_alt)]
    for legs, dlabel, H_ in books:
        first = min(raw[leg].dropna().index.min() for leg in legs)
        for h in HOLDS:
            w = pd.DataFrame({leg: (raw[leg].fillna(0.0).rolling(h, min_periods=1).mean() if h > 1 else raw[leg].fillna(0.0)) for leg in legs})
            w["HYG"] = -w.sum(axis=1)
            scale = 0.9 / (2.1 * len(legs) + (1.1 * len(legs) if dlabel.startswith("loan") else 0.2))
            run(f"{'+'.join(legs)} vs HYG, {dlabel}", h, with_hedge(w, H_), scale, first)

out = pd.DataFrame(rows).T
out.index.names = ["book", "hold_d"]
out.to_csv(OUTDIR / f"sweep_{MODE}.csv")
pd.DataFrame(pnls).to_csv(OUTDIR / f"sweep_{MODE}_pnl.csv")
num = out.drop(columns=["first"]).astype(float).round(2)
print("\nFull backtest, statement's Sharpe and related figures")
print(num.join(out["first"]).to_string())
print("\nStatement's Sharpe by hold")
print(num["statement"].unstack().to_string())
