"""Run every team sleeve standalone through the same engine on the 40-ETF universe; save daily PnL + metrics.

Usage: python sleeves.py <repo root (credit-rv worktree)> <out dir>
"""
import pathlib
import pickle
import sys
import time

REPO, OUT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "scripts" / "audit"))
sys.path.insert(0, str(REPO))
from common import *  # noqa: F401,F403  (40-ETF market, panels, helpers)

from src.backtester import Backtester
from src.config import BacktestConfig
from src.strategies.combined import CombinedBook
from src.strategies.hedged_credit import HedgedCreditBase
from src.strategies.vol_managed import VolManagedCredit


# ---------------------------------------------------------------- Michael's books, exactly as engine_combo.py builds them
def xs_book(sig, cols, h, per_dur=False, grp=None):
    cols = [c for c in cols if c in sig.columns]
    w0, first = carried_weights(sig, cols, grp)
    w = w0.rolling(h, min_periods=1).mean() if h > 1 else w0
    if per_dur:
        w = (w / dlag[cols]).fillna(0.0)
    w = per_gross(w)
    w.loc[w.index < first] = 0.0
    full = with_hedge(w, H)
    return full, 0.95 / full.abs().sum(axis=1).max()


def loans(h):
    pos0 = {leg: pair_position(leg).fillna(0.0) for leg in ("BKLN", "SRLN")}
    w = pd.DataFrame({leg: pos0[leg].rolling(h, min_periods=1).mean() for leg in pos0})
    w["HYG"] = -w.sum(axis=1)
    return with_hedge(w, H), 0.9 / (2.1 * 2 + 0.2)


fit_ig, fit_hy = signals.hazard_edge_fit(p, ig, 3.0, 3), signals.hazard_edge_fit(p, hy, 1.0, 2)
roll_ig = signals.rolldown_pct(fit_ig, ttm[ig], dur[ig], per_bp=True)
sig_nav = signals.nav_discount_lagged(p)
BOOKS = {
    "M_loans20": loans(20),
    "M_loans60": loans(60),
    "M_hyedge60": xs_book(fit_hy.edges.shift(1), hy, 60),
    "M_igcarry20": xs_book(((gs[ig] / 100 + roll_ig) / dur[ig]).shift(1), ig, 20, per_dur=True),
    "M_iggap20": xs_book(fit_ig.edges.shift(1), ig, 20),
    "M_nav60": xs_book(sig_nav, credit, 60, grp=groups),
}
pickle.dump({k: (w, s) for k, (w, s) in BOOKS.items()}, open(OUT / "michael_weights.pkl", "wb"))


def run(name, strat):
    t0 = time.time()
    res = Backtester(market, strat, BacktestConfig(), record_orders=False).run()
    d = res.daily
    m = res.metrics(None, bill)
    pickle.dump({"daily": d, "metrics": m}, open(OUT / f"{name}.pkl", "wb"))
    print(f"{name:14s} sharpe {m['sharpe']:.2f}  avg gmv {d['gmv'].mean()/1e6:5.1f}MM  {time.time()-t0:.0f}s", flush=True)


for k, (w, s) in BOOKS.items():
    run(k, Lookup(k, (w * s).rename(columns=sym)))
run("T_base", HedgedCreditBase())
run("T_volmgd", VolManagedCredit())
lk = lambda k: Lookup(k, BOOKS[k][0].mul(BOOKS[k][1]).rename(columns=sym))  # noqa: E731
run("T_comboA", CombinedBook({
    "vol_managed": (VolManagedCredit(), 0.25), "loans": (lk("M_loans20"), 0.25),
    "hy_edge": (lk("M_hyedge60"), 0.25), "ig_carry": (lk("M_igcarry20"), 0.25)}))
