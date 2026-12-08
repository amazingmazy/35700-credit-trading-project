"""Run team-book variants from a scratch copy of branch anthony-teambook.
    python run_team.py <scratch repo> <out dir> <name> [<name> ...]
names: seven | six | six_hazard | five_hazard | six_hazard_hy (six_hazard with the HY book also on the hazard model: 2 terms, lambda 1, R 40%) (six_hazard without the HY curve gap, hyedge60)
"""
import pathlib, pickle, sys, time, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
T, OUTD, NAMES = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]), sys.argv[3:]
sys.path.insert(0, str(T)); sys.path.insert(0, str(T / "scripts" / "audit")); sys.path.insert(0, str(T / "scripts" / "session_2026-12-03"))
import common as C                      # loads the market once (this branch's default: the 40-ETF screened universe)
import numpy as np, pandas as pd
from src.backtester import Backtester
from src.config import BacktestConfig
from src.research.team_book_analytics import robustness
from src.strategies.team_book import SLEEVES, MICHAEL_BOOKS, EarlyVolManaged, OverlaySleeve, PrecomputedSleeve, TeamBook, michael_books
market = C.market
print("universe:", len(C.p.tickers), "ETFs; IG funds:", len(C.ig), C.ig, flush=True)
SIX = tuple(k for k in SLEEVES if k != "nav60")
FIVE = tuple(k for k in SIX if k != "hyedge60")

def hazard_iggap(hold=20, lam=3.0):
    sys.argv = ["hazard_curve_fit.py", str(T), "IG", str(lam), str(OUTD)]
    import hazard_curve_fit as hf
    edges, theta, rmse = hf.fit_panel(C.ig, lam)
    edges.to_csv(OUTD / "hazard_edges_IG_lam3_universe40.csv")
    print("hazard fit on this universe: %d days, median error %.2f bp" % (rmse.notna().sum(), rmse.median()), flush=True)
    w0, first = C.carried_weights(edges.shift(1), C.ig)
    w = C.held(w0, hold); w.loc[w.index < first] = 0.0
    full = C.with_hedge(w, C.H)
    return full.rename(columns={t: market.symbol_for(t) for t in full.columns})

def hazard_hy(hold=60, lam=1.0):
    import os
    os.environ["HAZ_NTERMS"] = "2"
    sys.argv = ["hazard_curve_fit.py", str(T), "HY", str(lam), str(OUTD)]
    import importlib, hazard_curve_fit as hf
    hf = importlib.reload(hf)
    edges, theta, rmse = hf.fit_panel(C.hy, lam)
    edges.to_csv(OUTD / "hazard_edges_HY_lam1_n2_universe40.csv")
    print("HY hazard fit: %d days, median error %.2f bp" % (rmse.notna().sum(), rmse.median()), flush=True)
    w0, first = C.carried_weights(edges.shift(1), C.hy)
    w = C.held(w0, hold); w.loc[w.index < first] = 0.0
    full = C.with_hedge(w, C.H)
    return full.rename(columns={t: market.symbol_for(t) for t in full.columns})

def build(name):
    if name == "seven": return TeamBook(market=market)
    if name == "six": return TeamBook(market=market, sleeves=SIX)
    if name in ("six_hazard", "five_hazard", "six_hazard_hy"):
        KEEP = FIVE if name == "five_hazard" else SIX
        mb = michael_books(market, [b for b in KEEP if b in MICHAEL_BOOKS])
        old = mb["iggap20"]; mb["iggap20"] = hazard_iggap()
        both = old.index.intersection(mb["iggap20"].index)
        print("IG gap sleeve, hazard vs spread weights: mean daily correlation %.2f" % old.loc[both].corrwith(mb["iggap20"].loc[both].reindex(columns=old.columns).fillna(0.0), axis=1).mean(), flush=True)
        if name == "six_hazard_hy":
            old_hy = mb["hyedge60"]; mb["hyedge60"] = hazard_hy()
            both = old_hy.index.intersection(mb["hyedge60"].index)
            print("HY sleeve, hazard vs spread weights: mean daily correlation %.2f" % old_hy.loc[both].corrwith(mb["hyedge60"].loc[both].reindex(columns=old_hy.columns).fillna(0.0), axis=1).mean(), flush=True)
        objs = {k: EarlyVolManaged() if k == "vol_managed" else OverlaySleeve() if k == "overlay" else PrecomputedSleeve(mb[k]) for k in KEEP}
        return TeamBook(market=market, sleeve_objects=objs)
    raise ValueError(name)

OUTD.mkdir(parents=True, exist_ok=True)
for name in NAMES:
    t0 = time.time(); s = build(name)
    res = Backtester(market, s, BacktestConfig(), record_orders=False, record_targets=True).run()
    run = {"daily": res.daily, "pos": res.positions, "tgt": res.targets, "diag": s.diagnostics_frame(), "wh": s.weight_history, "names": s.names}
    pickle.dump(run, open(OUTD / f"{name}.pkl", "wb"))
    res.daily.to_csv(OUTD / f"{name}_daily.csv")
    tab = robustness(market, {name: run})
    tab.to_csv(OUTD / f"{name}_summary.csv")
    print(f"ran {name} in {time.time() - t0:.0f}s\n", tab.round(2).T.to_string(), flush=True)
