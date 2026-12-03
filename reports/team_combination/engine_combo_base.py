"""Engine verification of the recommended combinations on top of Tanvi's book.

Each combination is traded as ONE book through the Backtester: every day each sleeve gives its native target weights
(fractions of the $57MM gross target), these are multiplied by the sleeve's multiplier for that day (the weekly,
causal weights from combo_on_base.py, `cb_weights.pkl`) and summed, so shared legs (HYG, Treasury hedges) net before
trading. One 10% L1 rebalance band applies to the combined book; the engine then applies its gross scaling to $57MM,
the 3% volume cap, commissions and distributions. Compare with the paper result (multiplier x each sleeve's own
engine PnL, no netting).

Sleeves (artifact-free, as in combo_on_base.py): EarlyVolMgd (Tanvi), EarlyOverlay (ours), Michael's precomputed books.

Usage: python engine_combo_base.py <repo root (credit-rv worktree)> <results dir>
"""
import logging
import pathlib
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
REPO, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
sys.path.insert(0, str(REPO))
logging.disable(logging.WARNING)

from src.backtester import Backtester  # noqa: E402
from src.config import BacktestConfig  # noqa: E402
from src.data_loader import DataLoader  # noqa: E402
from src.strategies.combined import CombinedBook  # noqa: E402
from src.strategies.residual_reversion import ResidualReversion  # noqa: E402
from src.strategies.vol_managed import VolManagedCredit  # noqa: E402

CAP, G = 1e7, 57e6
MIN_HIST = 20


class EarlyVolMgd(VolManagedCredit):          # identical to artifact_free.py
    def __init__(self, **kw):
        super().__init__(min_history=MIN_HIST, **kw)
        self.full_rw = self.risk_window
        self.warmup = MIN_HIST

    def target_book(self, ctx):
        n = len(self.hedged_history(ctx))
        self.risk_window = max(MIN_HIST, min(self.full_rw, n))
        return super().target_book(ctx)


class EarlyOverlay(ResidualReversion):        # identical to combo_on_base.py
    def __init__(self, **kw):
        super().__init__(**kw)
        self.full_w, self.full_l = self.pca_window, self.resid_window
        self.warmup = 41

    def _compute(self, ctx):
        n = ctx.n_history
        self.pca_window = max(40, min(self.full_w, n))
        self.resid_window = min(self.full_l, self.pca_window)
        return super()._compute(ctx)


class OverlayWeights:
    """Overlay as a weight sleeve: its share targets -> fractions of G; 'hold' (NaN) keeps the overlay's own last
    weight, never the combined book's position."""

    def __init__(self):
        self.s = EarlyOverlay(pca_window=126, resid_window=60, n_factors=1, entry=1.25, exit_long=0.0,
                              exit_short=0.0, use_3pm=False, hedge_tolerance=None, min_trade_usd=0.0,
                              rebalance_band=0.0)
        self.warmup = self.s.warmup
        self.prev = None

    def target_weights(self, ctx):
        t = self.s.generate_targets(ctx)
        w = t * ctx.price / ctx.config.gmv_target
        if self.prev is not None:
            w = w.fillna(self.prev.reindex(w.index))
        self.prev = w.fillna(0.0)
        return self.prev


class Lookup:
    def __init__(self, W):
        self.W, self.warmup = W, 0

    def target_weights(self, ctx):
        return self.W.loc[ctx.date] if ctx.date in self.W.index else pd.Series(dtype=float)


class DynamicBook(CombinedBook):
    """CombinedBook whose sleeve shares change by date (multipliers on each sleeve's native weights)."""

    def __init__(self, sleeves, mult: pd.DataFrame, band=0.10):
        super().__init__({k: (v, 0.0) for k, v in sleeves.items()}, band=band)
        self.mult = mult
        self.log = []

    def sleeve_weights(self, ctx):
        m = self.mult.loc[:ctx.date]
        row = m.iloc[-1] if len(m) else pd.Series(0.0, index=self.mult.columns)
        cols = {}
        for label, (sleeve, _) in self.sleeves.items():
            w = pd.Series(dtype=float) if ctx.n_history < int(getattr(sleeve, "warmup", 0)) \
                else sleeve.target_weights(ctx)                      # every sleeve runs every day (state)
            cols[label] = pd.Series(w, dtype=float).reindex(ctx.symbols).fillna(0.0) * float(row.get(label, 0.0))
        sw = pd.DataFrame(cols, index=ctx.symbols)
        self.log.append({"date": ctx.date, "gross_pre_net": sw.abs().sum().sum() * G,
                         "gross_net": sw.sum(axis=1).abs().sum() * G,
                         **{f"g_{k}": v * G for k, v in sw.abs().sum().items()}})
        return sw


md = DataLoader(REPO / "data").load()
MW = pickle.load(open(OUT / "michael_weights.pkl", "rb"))


def michael(k):
    w, s = MW[f"M_{k}"]
    return Lookup((w * s).rename(columns={t: md.symbol_for(t) for t in w.columns}))


CBW = pickle.load(open(OUT / "cb_weights.pkl", "rb"))["weights"]
RUNS = [("base + overlay + all Michael (loans60)", "equal gross (Tanvi)"),
        ("base + overlay + all Michael (loans60)", "Kelly, Sharpe prior 0.5"),
        ("base + overlay + Michael ex-NAV", "equal gross (Tanvi)"),
        ("base + overlay + Michael ex-NAV", "Kelly, Sharpe prior 0.5")]

RUNS += [("base + overlay + all Michael (loans60)", "equal gross, net-scaled to $54MM")]
NET_TARGET = 54e6
cache = OUT / "engine_combo_runs.pkl"
runs = pickle.load(open(cache, "rb")) if cache.exists() else {}


def get_mult(sname, meth):
    """'net-scaled': the equal-gross multipliers times NET_TARGET / (netted target gross of the unscaled book, trailing
    20-day mean through t-1), capped at 2x. Netting inside the combined book leaves gross unused; this puts it back."""
    if "net-scaled" not in meth:
        return CBW[sname][meth]
    m = CBW[sname]["equal gross (Tanvi)"]
    ng = runs[f"{sname} | equal gross (Tanvi)"]["log"]["gross_net"].reindex(m.index)
    f = (NET_TARGET / ng.replace(0, np.nan).rolling(20, min_periods=5).mean().shift(1)).clip(upper=2.0).fillna(1.0)
    return m.mul(f, axis=0)

for sname, meth in RUNS:
    key = f"{sname} | {meth}"
    if key in runs:
        continue
    t0 = time.time()
    mult = get_mult(sname, meth)
    sleeves = {}
    for c in mult.columns:
        sleeves[c] = EarlyVolMgd() if c == "base" else OverlayWeights() if c == "overlay" else michael(c)
    book = DynamicBook(sleeves, mult)
    res = Backtester(md, book, BacktestConfig(), record_orders=False, record_targets=True).run()
    runs[key] = {"daily": res.daily, "log": pd.DataFrame(book.log).set_index("date"),
                 "pos": res.positions, "tgt": res.targets}
    pickle.dump(runs, open(cache, "wb"))
    print(f"ran {key}  {time.time() - t0:.0f}s", flush=True)

# ----------------------------------------------------------------------------- compare with the paper results
af = pickle.load(open(OUT / "artifact_free_runs.pkl", "rb"))
D = {"base": af["volmgd"]["daily"], "overlay": pickle.load(open(OUT / "overlay_early.pkl", "rb"))["daily"]}
for k in ["loans60", "hyedge60", "igcarry20", "iggap20", "nav60"]:
    D[k] = pickle.load(open(OUT / f"M_{k}.pkl", "rb"))["daily"]
idx = md.dates
R = pd.DataFrame({k: d["pnl"].reindex(idx).fillna(0) / CAP for k, d in D.items()})
close = md.eod["close"]


def sharpe(x):
    return np.sqrt(252) * x.mean() / x.std()


def stats(x):
    c = x.cumsum()
    return {"SR full": sharpe(x), "SR from 2020-04-03": sharpe(x["2020-04-03":]), "SR ex-2020": sharpe(x[x.index.year != 2020]),
            "ret %/yr": x.mean() * 25200, "vol %": x.std() * np.sqrt(252) * 100, "maxDD %": (c.cummax() - c).max() * 100,
            "crash %": x["2020-02-20":"2020-03-23"].sum() * 100, "2022 %": x["2022"].sum() * 100}


rows, yrs = [], {}
for key, r in runs.items():
    sname, meth = key.split(" | ")
    mult = get_mult(sname, meth)
    paper = (mult.shift(1).fillna(0.0) * R[mult.columns]).sum(axis=1)
    d, lg = r["daily"].reindex(idx), r["log"]
    eng = d["pnl"].fillna(0) / CAP
    tgt = r["tgt"].reindex(index=r["pos"].index, columns=r["pos"].columns).fillna(0.0)
    cl = close.reindex(index=r["pos"].index, columns=r["pos"].columns)
    miss = ((r["pos"] - tgt).abs() * cl).sum(axis=1) / (tgt.abs() * cl).sum(axis=1).replace(0, np.nan)
    after = slice("2020-04-03", None)
    for lab, x in [("paper", paper), ("engine", eng)]:
        rows.append({"set": sname, "method": meth, "run": lab, **stats(x)})
    rows[-1].update({
        "avg gross $MM": d["gmv"][after].mean() / 1e6,
        "pre-net gross $MM": lg["gross_pre_net"][after].mean() / 1e6,
        "netted target gross $MM": lg["gross_net"][after].mean() / 1e6,
        "days gross scaled %": (d["gross_scale"] < 0.999).mean() * 100,
        "costs %/yr": d["costs"].sum() / CAP * 100 / (len(d) / 252),
        "turnover x/yr": d["turnover"].sum() / (len(d) / 252),
        "fill miss % (median)": miss[after].median() * 100,
        "corr paper": np.corrcoef(paper, eng)[0, 1],
    })
    yrs[(sname, meth, "paper")] = paper.groupby(paper.index.year).sum() * 100
    yrs[(sname, meth, "engine")] = eng.groupby(eng.index.year).sum() * 100
T = pd.DataFrame(rows)
T.to_csv(OUT / "ecb_summary.csv", index=False)
Y = pd.DataFrame(yrs).T
Y.to_csv(OUT / "ecb_by_year.csv")
base = R["base"]
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
print(T.round(2).to_string(index=False))
print("\nPnL % of capital by year")
print(Y.round(1).to_string())
print("\nbase alone (engine):", {k: round(v, 2) for k, v in stats(base).items()})
