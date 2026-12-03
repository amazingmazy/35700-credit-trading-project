"""Artifact-free comparison of our core and Tanvi's vol-managed book, and a study of our core's short-duration tilt.

Artifacts removed
  1. Start date: both books may trade once 20 days of history exist (Feb 3, 2020), with their estimation windows
     expanding to their usual lengths (core: 63 days; Tanvi: 40 days). Nothing else in either book changes.
  2. Floating-rate duration: the rate-neutral core hedges loans (BKLN, SRLN) and floating-rate notes (FLRN, FLTR,
     VRIG, FLOT) at 0.25 years instead of the data's 3.6 / 1.6 years. The "as built" core keeps the data's values,
     which leaves a net short-duration tilt. rate_tilt = as_built - neutral is that tilt's own PnL.

Usage: python artifact_free.py <repo root> <out dir>
"""
import logging
import pathlib
import pickle
import sys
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
from src.research.panels import hedged_return  # noqa: E402
from src.strategies import VolManagedCredit  # noqa: E402
from src.strategies.credit_core import (QUARTER, CompositeStrategy, DurationDial, ValueCreditCore,  # noqa: E402
                                        _symbol, dv01_per_share)

CAP = 1e7
MIN_HIST = 20
FLOATERS = ("BKLN", "SRLN", "FLRN", "FLTR", "VRIG", "FLOT")


class EarlyCore(ValueCreditCore):
    """ValueCreditCore whose vol / ADV windows expand from MIN_HIST days to their full length; optional floater
    duration override in the DV01 the hedge reads."""

    def __init__(self, floater_dur=None, **kw):
        super().__init__(**kw)
        self.full_vol, self.full_adv = self.vol_days, self.adv_days
        self.floater_dur = floater_dur
        self.warmup = MIN_HIST + 1

    def _rebalance(self, ctx):
        n = ctx.n_history
        self.vol_days = max(MIN_HIST, min(self.full_vol, n))
        self.adv_days = max(MIN_HIST, min(self.full_adv, n))
        super()._rebalance(ctx)

    def dv01_usd(self, ctx):
        if self._target is None:
            return 0.0
        d = dv01_per_share(ctx).copy()
        if self.floater_dur is not None:
            for t in FLOATERS:
                s = _symbol(ctx, t)
                if s is not None and s in d.index:
                    d[s] = ctx.price[s] * self.floater_dur * 1e-4
        return float((self._target * d).fillna(0.0).sum())


def core_book(floater_dur):
    core = EarlyCore(floater_dur=floater_dur, notional=10e6, vol_days=QUARTER, adv_days=QUARTER, tilt=1.0,
                     min_spread_bp=50.0)
    s = CompositeStrategy([core, DurationDial(core, mode=0.0)])
    s.core = core
    return s


class EarlyVolMgd(VolManagedCredit):
    """Tanvi's book with its 40-day risk window expanding from MIN_HIST days."""

    def __init__(self, **kw):
        super().__init__(min_history=MIN_HIST, **kw)
        self.full_rw = self.risk_window
        self.warmup = MIN_HIST

    def target_book(self, ctx):
        n = len(self.hedged_history(ctx))
        self.risk_window = max(MIN_HIST, min(self.full_rw, n))
        return super().target_book(ctx)


md = DataLoader(REPO / "data").load()
cache = OUT / "artifact_free_runs.pkl"
runs = pickle.load(open(cache, "rb")) if cache.exists() else {}
for name, mk in {"core_as_built": lambda: core_book(None), "core_neutral": lambda: core_book(0.25),
                 "volmgd": lambda: EarlyVolMgd()}.items():
    if name in runs:
        continue
    s = mk()
    res = Backtester(md, s, BacktestConfig(), record_orders=False).run()
    diag = pd.DataFrame(getattr(getattr(s, "core", None), "diagnostics", []) or [])
    runs[name] = {"daily": res.daily, "pos": res.positions, "diag": diag}
    pickle.dump(runs, open(cache, "wb"))
    print("ran", name, "first trade", res.daily.index[res.daily.gmv > 0][0].date(), flush=True)
late = pickle.load(open(OUT / "regime_runs.pkl", "rb"))  # the original (late-start) runs

idx = md.dates
P = pd.DataFrame({k: v["daily"]["pnl"].reindex(idx).fillna(0) / CAP for k, v in runs.items()})
P["rate_tilt"] = P["core_as_built"] - P["core_neutral"]
P["orig_core"] = late["core"]["daily"]["pnl"].reindex(idx).fillna(0) / CAP
P["orig_volmgd"] = late["volmgd"]["daily"]["pnl"].reindex(idx).fillna(0) / CAP
DIV = pd.DataFrame({k: v["daily"]["dividends"].reindex(idx).fillna(0) / CAP for k, v in runs.items()})

# market factors and state variables (state variables lagged one day)
tk = md.ticker_for
tr = md.total_return.rename(columns=tk)
dur = md.eod["duration"].rename(columns=tk).ffill()
yld = md.eod["yield"].rename(columns=tk).ffill()
anch = ["SHY", "IEI", "IEF", "TLH", "TLT"]
credit_f = hedged_return(tr[["HYG"] + anch], dur[["HYG"] + anch], anchors=tuple(anch))["HYG"].fillna(0)
ief = tr["IEF"].fillna(0)
y10 = yld["IEF"]
cash = yld[["BIL", "SGOV", "SHV"]].median(axis=1)
slope = yld[["TLT", "VGLT", "SPTL"]].median(axis=1) - cash
hy_spread = yld["HYG"] - np.interp(dur["HYG"], [dur["IEI"].median(), dur["IEF"].median()], [0, 1]) * 0 - yld["IEI"]
state = pd.DataFrame({"y10": y10, "slope": slope, "hy_spread": hy_spread, "dy63": y10 - y10.shift(63),
                      "cash": cash}).shift(1)


def sharpe(x):
    return np.sqrt(252) * x.mean() / x.std() if x.std() > 0 else np.nan


def summary(x):
    c = x.cumsum()
    return {"sharpe": sharpe(x), "ret_pct": x.mean() * 25200, "vol_pct": x.std() * np.sqrt(252) * 100,
            "maxdd_pct": (c.cummax() - c).max() * 100, "total_pct": x.sum() * 100}


WINDOWS = {"full sample": (idx[0], idx[-1]), "from 2020-04-03": (pd.Timestamp("2020-04-03"), idx[-1])}
PER = [("crash", "2020-02-20", "2020-03-23"), ("rebound", "2020-03-24", "2020-06-30"), ("H2-2020", "2020-07-01", "2020-12-31"),
       ("2021", "2021-01-01", "2021-12-31"), ("2022", "2022-01-01", "2022-12-31"), ("2023", "2023-01-01", "2023-12-31"),
       ("2024", "2024-01-01", "2024-12-31"), ("2025-26", "2025-01-01", "2026-12-31")]
cols = ["core_neutral", "core_as_built", "volmgd", "orig_core", "orig_volmgd"]
rows = []
for w, (a, z) in WINDOWS.items():
    for c in cols:
        rows.append({"window": w, "book": c, **summary(P[c][a:z])})
T1 = pd.DataFrame(rows)
T1.to_csv(OUT / "af_summary.csv", index=False)
T2 = pd.DataFrame({c: {p: P[c][a:z].sum() * 100 for p, a, z in PER} for c in cols + ["rate_tilt"]})
T2.to_csv(OUT / "af_periods.csv")

# ---- the rate tilt: size, variance effect and cost, by period
X = lambda m: np.column_stack([np.ones(m.sum()), credit_f[m], ief[m]])  # noqa: E731
rows = []
for p, a, z in PER + [("full", str(idx[0].date()), str(idx[-1].date()))]:
    m = (idx >= a) & (idx <= z)
    b = np.linalg.lstsq(X(m), P["rate_tilt"][m].to_numpy(), rcond=None)[0]
    n, rt = P["core_neutral"][m], P["rate_tilt"][m]
    rows.append({
        "period": p, "tilt_dv01_usd_per_bp": b[2] * CAP * dur["IEF"].median() / 1e4,
        "tilt_pnl_pct": rt.sum() * 100, "tilt_carry_pct": (DIV["core_as_built"] - DIV["core_neutral"])[m].sum() * 100,
        "corr(credit, IEF)": np.corrcoef(credit_f[m], ief[m])[0, 1], "corr(neutral, tilt)": np.corrcoef(n, rt)[0, 1],
        "vol_neutral": n.std() * np.sqrt(252) * 100, "vol_as_built": P["core_as_built"][m].std() * np.sqrt(252) * 100,
        "sharpe_neutral": sharpe(n), "sharpe_as_built": sharpe(P["core_as_built"][m]),
        "y10_avg": y10[m].mean(), "cash_avg": cash[m].mean(), "dy10_bp": (y10[m].iloc[-1] - y10[m].iloc[0]) * 100,
    })
T3 = pd.DataFrame(rows).set_index("period")
T3.to_csv(OUT / "af_rate_tilt.csv")

# ---- conditional on the rate / spread environment (state known at T-1), live days only
live = idx >= pd.Timestamp("2020-02-03")
S = state[live]
D = P[live].assign(credit=credit_f[live], ief=ief[live])
buckets = {
    "10y level": pd.cut(S["y10"], [-1, 2.0, 3.5, 99], labels=["<2%", "2-3.5%", ">3.5%"]),
    "10y 3m change": pd.cut(S["dy63"] * 100, [-999, -25, 25, 999], labels=["falling >25bp", "flat", "rising >25bp"]),
    "curve slope (long-cash)": pd.cut(S["slope"], [-9, 0, 1.0, 9], labels=["inverted", "0-1%", ">1%"]),
    "HY spread vs IEI": pd.qcut(S["hy_spread"], 3, labels=["tight", "mid", "wide"]),
}
rows = []
for var, cat in buckets.items():
    for lab in cat.cat.categories:
        m = (cat == lab).to_numpy()
        if m.sum() < 40:
            continue
        d = D[m]
        rows.append({"state": var, "bucket": str(lab), "days": int(m.sum()),
                     "corr(credit, IEF)": d["credit"].corr(d["ief"]),
                     "corr(neutral, tilt)": d["core_neutral"].corr(d["rate_tilt"]),
                     "tilt_ret_pct_yr": d["rate_tilt"].mean() * 25200,
                     "neutral_ret_pct_yr": d["core_neutral"].mean() * 25200,
                     "vol_neutral": d["core_neutral"].std() * np.sqrt(252) * 100,
                     "vol_as_built": d["core_as_built"].std() * np.sqrt(252) * 100,
                     "sharpe_neutral": sharpe(d["core_neutral"]), "sharpe_as_built": sharpe(d["core_as_built"])})
T4 = pd.DataFrame(rows)
T4.to_csv(OUT / "af_conditional.csv", index=False)

# ---- alpha vs spreads and rates (monthly): neutral core's excess over its credit beta, on start-of-month state
mo = D.resample("ME").sum()
Sm = S.resample("ME").first()
beta = np.polyfit(D["credit"], D["core_neutral"], 1)[0]
alpha_m = (mo["core_neutral"] - beta * mo["credit"]) * 100
reg = pd.DataFrame({"alpha": alpha_m, "core": mo["core_neutral"] * 100, "tilt": mo["rate_tilt"] * 100,
                    "hy_spread": Sm["hy_spread"], "y10": Sm["y10"], "slope": Sm["slope"],
                    "dy10_bp": (D["ief"].resample("ME").sum() * -100 / dur["IEF"].median() * 100)}).dropna()
out = []
for ycol in ["core", "alpha", "tilt"]:
    for xs in [["hy_spread"], ["y10"], ["slope"], ["hy_spread", "y10"], ["dy10_bp"]]:
        Xm = np.column_stack([np.ones(len(reg))] + [reg[c] for c in xs])
        b, *_ = np.linalg.lstsq(Xm, reg[ycol].to_numpy(), rcond=None)
        e = reg[ycol].to_numpy() - Xm @ b
        cov = np.linalg.inv(Xm.T @ Xm) * (e @ e) / (len(reg) - Xm.shape[1])
        t = b / np.sqrt(np.diag(cov))
        out.append({"y (monthly %)": ycol, "x": "+".join(xs), **{f"b_{c}": b[i + 1] for i, c in enumerate(xs)},
                    **{f"t_{c}": t[i + 1] for i, c in enumerate(xs)}, "r2": 1 - e.var() / reg[ycol].var()})
T5 = pd.DataFrame(out)
T5.to_csv(OUT / "af_alpha_regressions.csv", index=False)

# ---- empirical vs modified duration: rolling 126d beta of raw ETF returns on IEF, scaled to years
emp = {}
for t in ["HYG", "SJNK", "BKLN", "LQD", "VCSH"]:
    if t in tr:
        b = tr[t].rolling(126).cov(tr["IEF"]) / tr["IEF"].rolling(126).var()
        emp[t] = {p: float((b[a:z] * dur["IEF"][a:z]).mean()) for p, a, z in PER}
        emp[t]["modified (data)"] = float(dur[t].median())
T6 = pd.DataFrame(emp).T
T6.to_csv(OUT / "af_empirical_duration.csv")

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
for name, t in [("SUMMARY", T1.round(2)), ("PERIOD RETURNS %", T2.round(2)), ("RATE TILT", T3.round(2)),
                ("CONDITIONAL", T4.round(2)), ("ALPHA REGRESSIONS (monthly)", T5.round(3)), ("EMPIRICAL DURATION (yrs)", T6.round(2))]:
    print(f"\n==== {name}\n{t.to_string()}")
print("\ncredit beta of neutral core:", round(beta, 3))
