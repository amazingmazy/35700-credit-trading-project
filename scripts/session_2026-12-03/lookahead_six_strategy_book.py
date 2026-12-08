"""End-to-end look-ahead test of the six-strategy book with the hazard-model IG gap.

For a decision date T the raw files are rebuilt as they would look at 3:45PM on T (tests/test_lookahead.py::poison_raw:
day-T EOD values scrambled, every later EOD / 3PM row deleted, every corporate action declared after T deleted). The
whole book is then rebuilt from that data and run through the engine. Every target dated <= T and every daily PnL dated
< T must equal the full-data run. The trading universe is held fixed (it is a declared whole-sample filter).

    python lookahead_six.py <scratch repo of anthony-teambook> <cache dir> <T> [<T> ...]
"""
import pathlib, pickle, sys, time, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
T0, CACHE, DAYS = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]), sys.argv[3:]
sys.path.insert(0, str(T0)); sys.path.insert(0, str(T0 / "scripts" / "audit")); sys.path.insert(0, str(T0 / "scripts" / "session_2026-12-03"))
import numpy as np, pandas as pd
import common as C
sys.argv = ["hazard_curve_fit.py", str(T0), "IG", "3", str(CACHE)]
import hazard_curve_fit as hf
from src.backtester import Backtester
from src.config import BacktestConfig
from src.data_loader import DataLoader, MarketData
from src.performance import bill_rate_from_market
from src.research.panels import build_panels
from src.research.universe import in_bucket
from src.strategies.team_book import SLEEVES, MICHAEL_BOOKS, EarlyVolManaged, OverlaySleeve, PrecomputedSleeve, TeamBook, michael_books


def poison_raw(eod, snap, corp, T, seed=0):
    """Copied from tests/test_lookahead.py on branch anthony-teambook (that module needs pytest to import)."""
    rng = np.random.default_rng(seed)
    eod = eod[eod["date"] <= T].copy()
    num = [c for c in eod.columns if c not in ("symbol", "date") and pd.api.types.is_numeric_dtype(eod[c])]
    today = eod["date"] == T
    eod.loc[today, num] = eod.loc[today, num].to_numpy() * rng.uniform(0.3, 3.0, (today.sum(), len(num)))
    snap = snap[snap["date"] <= T].copy()
    corp = corp[corp["declared_date"] <= T].copy()
    return eod, snap, corp

SIX = tuple(k for k in SLEEVES if k != "nav60")

def hazard_iggap(market):
    p = build_panels(market)
    hf.p, hf.ylds, hf.ttm, hf.dur, hf.gs, hf.bill = p, p.a("yield"), p.a("avgttm"), p.a("duration"), p.a("gspread"), bill_rate_from_market(market)
    ig = in_bucket(p.tickers, "IG")
    edges, theta, rmse = hf.fit_panel(ig, 3.0)
    w0, first = C.carried_weights(edges.shift(1), ig)
    w = C.held(w0, 20); w.loc[w.index < first] = 0.0
    Hm = C.anchor_dollars(hf.dur); pos = {t: i for i, t in enumerate(hf.dur.columns)}
    Hn = np.nan_to_num(Hm[:, [pos[c] for c in w.columns], :])
    hp = pd.DataFrame(-(w.to_numpy()[:, :, None] * Hn).sum(axis=1), index=w.index, columns=C.anch)
    full = pd.concat([w, hp], axis=1)
    return full.rename(columns={t: market.symbol_for(t) for t in full.columns}), edges

def book(market):
    mb = michael_books(market, [b for b in SIX if b in MICHAEL_BOOKS])
    mb["iggap20"], edges = hazard_iggap(market)
    objs = {k: EarlyVolManaged() if k == "vol_managed" else OverlaySleeve() if k == "overlay" else PrecomputedSleeve(mb[k]) for k in SIX}
    return TeamBook(market=market, sleeve_objects=objs), mb

def run(market):
    s, mb = book(market)
    res = Backtester(market, s, BacktestConfig(), record_orders=False, record_targets=True).run()
    return {"tgt": res.targets, "pnl": res.daily["pnl"], "mb": mb, "close": market.eod["close"]}

r = DataLoader(T0 / "data").read_raw()
eod, snap, corp, sym = r["eod"], r["snap"], r["corp_actions"], r["symbology"]
full = MarketData.from_frames(eod, snap, corp, sym, universe_rule="screened")
fp = CACHE / "lookahead_full.pkl"
if fp.exists():
    A = pickle.load(open(fp, "rb"))
else:
    t0 = time.time(); A = run(full); pickle.dump(A, open(fp, "wb")); print(f"full run {time.time() - t0:.0f}s", flush=True)
for day in DAYS:
    T = pd.Timestamp(day); t0 = time.time()
    cut = MarketData.from_frames(*poison_raw(eod, snap, corp, T), sym, universe_rule="none")
    cut.quality = full.quality
    B = run(cut)
    cols = A["tgt"].columns.intersection(B["tgt"].columns)
    ta, tb = A["tgt"].loc[:T, cols].fillna(0.0), B["tgt"].loc[:T, cols].fillna(0.0)
    same_nan = bool((A["tgt"].loc[:T, cols].isna() == B["tgt"].loc[:T, cols].isna()).all().all())
    px = A["close"].reindex(index=ta.index, columns=cols).ffill()
    d_usd = ((ta - tb).abs() * px).sum(axis=1)
    gross = (ta.abs() * px).sum(axis=1)
    pa, pb = A["pnl"].loc[A["pnl"].index < T], B["pnl"].loc[B["pnl"].index < T]
    sleeves = {k: float((A["mb"][k].loc[:T].reindex(columns=B["mb"][k].columns).fillna(0.0) - B["mb"][k].loc[:T]).abs().to_numpy().max()) for k in A["mb"]}
    print(f"T = {day}: {len(ta)} decision dates, {int((gross > 0).sum())} with positions ({time.time() - t0:.0f}s)")
    print(f"   largest difference in any single target: {(ta - tb).abs().to_numpy().max():.3e} shares")
    print(f"   targets through T: max difference ${d_usd.max():,.2f} on any day (book gross ${gross.max() / 1e6:,.1f}MM max) ; identical: {bool((ta == tb).all().all())} ; same hold/trade pattern: {same_nan}")
    print(f"   daily PnL before T: max difference ${(pa - pb).abs().max():,.4f} ; days compared {len(pa)}")
    print(f"   precomputed sleeve weights through T, max |difference|: {sleeves}", flush=True)
