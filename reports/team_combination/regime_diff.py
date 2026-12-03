"""Why do our core and Tanvi's vol-managed book diverge by regime? Engine reruns with positions, PnL attribution
by bucket (credit legs vs Treasury hedge legs), exposure and rates/spread betas by period.

Usage: python regime_diff.py <repo root> <out dir>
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
from src.research.universe import bucket_of  # noqa: E402
from src.strategies import CreditCoreDial, VolManagedCredit  # noqa: E402
from src.strategies.credit_core import QUARTER  # noqa: E402

CAP = 1e7
md = DataLoader(REPO / "data").load()
tick = pd.Series({s: md.ticker_for(s) for s in md.symbols})
close = md.eod["close"]
tr = md.total_return

cache = OUT / "regime_runs.pkl"
if cache.exists():
    runs = pickle.load(open(cache, "rb"))
else:
    runs = {}
    for name, mk in {
        "core": lambda: CreditCoreDial(overlay=False, notional=10e6, hedge=0.0, vol_days=QUARTER, adv_days=QUARTER,
                                       tilt=1.0, min_spread_bp=50.0),
        "volmgd": lambda: VolManagedCredit(),
    }.items():
        s = mk()
        res = Backtester(md, s, BacktestConfig(), record_orders=False).run()
        diag = pd.DataFrame(getattr(getattr(s, "core", None), "diagnostics", []) or [])
        runs[name] = {"daily": res.daily, "pos": res.positions, "diag": diag}
        print(name, "sharpe", np.sqrt(252) * res.daily.pnl.mean() / res.daily.pnl.std(), flush=True)
    pickle.dump(runs, open(cache, "wb"))

PER = [("pre-crash", "2020-01-02", "2020-02-19"), ("crash", "2020-02-20", "2020-03-23"),
       ("rebound", "2020-03-24", "2020-06-30"), ("H2-2020", "2020-07-01", "2020-12-31"), ("2021", "2021-01-01", "2021-12-31"),
       ("2022 hikes", "2022-01-01", "2022-12-31"), ("2023", "2023-01-01", "2023-12-31"), ("2024", "2024-01-01", "2024-12-31"),
       ("2025-26", "2025-01-01", "2026-12-31")]

hyg, ief = md.symbol_for("HYG"), md.symbol_for("IEF")
spread_f = (tr[hyg] - tr[ief]).fillna(0)
rates_f = tr[ief].fillna(0)

tables = {}
for name, r in runs.items():
    pos = r["pos"].reindex(tr.index).fillna(0.0)
    dollars = pos * close                              # $ held after close T
    att = dollars.shift(1) * tr                       # PnL on T from positions held over close T-1 -> T
    att = att.fillna(0.0)
    b = bucket_of(tick.reindex(att.columns).fillna("?")).values
    b = np.where(b == "Other", tick.reindex(att.columns).fillna("?").values, b)  # EMB etc. by name
    by_b = att.T.groupby(b).sum().T
    exp_b = dollars.T.groupby(b).sum().T
    daily = r["daily"].reindex(tr.index)
    rows = []
    for lab, a, z in PER:
        m = (att.index >= a) & (att.index <= z)
        pn = by_b[m].sum() / CAP * 100
        ex = exp_b[m].mean() / 1e6
        y = daily["pnl"][m].fillna(0) / CAP
        X = np.column_stack([np.ones(m.sum()), spread_f[m], rates_f[m]])
        beta = np.linalg.lstsq(X, y.to_numpy(), rcond=None)[0]
        credit_cols = [c for c in pn.index if c != "UST"]
        rows.append({
            "period": lab, "total_pct": y.sum() * 100,
            "credit_legs_pct": pn[credit_cols].sum(), "ust_hedge_pct": pn.get("UST", 0.0),
            "costs_pct": -daily["costs"][m].sum() / CAP * 100 if "costs" in daily else np.nan,
            "credit_long_mm": ex[credit_cols].clip(lower=0).sum(), "ust_short_mm": ex.get("UST", 0.0),
            "net_dv01_k": daily["dv01"][m].mean() / 1e3, "beta_spread(HYG-IEF)": beta[1], "beta_rates(IEF)": beta[2],
            **{f"pnl_{k}": v for k, v in pn[credit_cols].items() if abs(v) > 0.05},
            **{f"exp_{k}": v for k, v in ex[credit_cols].items() if abs(v) > 0.05},
        })
    t = pd.DataFrame(rows).set_index("period")
    tables[name] = t
    t.to_csv(OUT / f"regime_{name}.csv")

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
for name, t in tables.items():
    print(f"\n==== {name}")
    core = ["total_pct", "credit_legs_pct", "ust_hedge_pct", "costs_pct", "credit_long_mm", "ust_short_mm", "net_dv01_k",
            "beta_spread(HYG-IEF)", "beta_rates(IEF)"]
    print(t[core].round(2).to_string())
    print(t[[c for c in t.columns if c.startswith("pnl_")]].round(2).to_string())
    print(t[[c for c in t.columns if c.startswith("exp_")]].round(1).to_string())

# volmgd multiplier implied by gross; core holdings detail
d = runs["volmgd"]["daily"]
mult = d["gmv"] / (0.6 * BacktestConfig().gmv_target)
print("\nvolmgd implied multiplier by period:")
for lab, a, z in PER:
    print(f"  {lab:10s} mean {mult[a:z].mean():.2f}  min {mult[a:z].min():.2f}  max {mult[a:z].max():.2f}")
cd = runs["core"]["diag"]
if len(cd):
    cd = cd.set_index("date")
    print("\ncore diagnostics (monthly), selected:")
    print(cd[["n_names", "invested", "avg_own_spread_bp", "avg_duration", "top_value"]].iloc[[0, 1, 2, 3, 6, 12, 24, 30, 36, 48, 60, -1]].to_string())
