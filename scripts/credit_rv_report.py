"""Results behind docs/credit_rv_strategy.md: the final strategy, its parts, and the alternatives it was chosen over.

    python scripts/credit_rv_report.py            # runs the backtests (about 10 minutes on 8 cores)

All runs use the default 40-ETF trading universe and the engine's rules. Writes results/credit_rv/summary.csv,
by_year.csv and daily PnL per run (not committed), and prints the tables used in the document.
"""
from __future__ import annotations

import logging
import math
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtester import Backtester  # noqa: E402
from src.config import BacktestConfig  # noqa: E402
from src.data_loader import DataLoader  # noqa: E402
from src.performance import PerformanceAnalyzer, bill_rate_from_market, sharpe_ratio  # noqa: E402
from src.strategies import CreditCoreDial, CreditRV, ResidualReversion, VolManagedCredit  # noqa: E402
from src.strategies.credit_core import QUARTER  # noqa: E402

OUT = ROOT / "results" / "credit_rv"
CORE = dict(notional=10e6, hedge=0.0, vol_days=QUARTER, adv_days=QUARTER, tilt=1.0, min_spread_bp=50.0)
OV = dict(pca_window=126, resid_window=60, n_factors=1, entry=1.25, exit_long=0.0, exit_short=0.0, use_3pm=False,
          hedge_tolerance=None, min_trade_usd=0.0, rebalance_band=0.0)

RUNS = {
    "credit_rv": ("Final: core + overlay, equal-risk weight", lambda: CreditRV()),
    "core_only": ("Core only (fully hedged, $10MM)", lambda: CreditCoreDial(overlay=False, **CORE)),
    "overlay_only": ("Overlay only (unit weight)", lambda: ResidualReversion(**OV)),
    "fixed_w1": ("Core + overlay, fixed weight 1", lambda: CreditCoreDial(overlay_kwargs=OV, overlay_weight=1.0, **CORE)),
    "fixed_w3": ("Core + overlay, fixed weight 3", lambda: CreditCoreDial(overlay_kwargs=OV, overlay_weight=3.0, **CORE)),
    "entry_175": ("Final with entry 1.75 (in-sample best)", lambda: CreditRV(entry=1.75)),
    "two_factor": ("Final with 2 factors (credit-neutral overlay)", lambda: CreditRV(n_factors=2)),
    "tanvi_vol_managed": ("Reference: Tanvi's vol-managed credit", lambda: VolManagedCredit()),
}


def run_one(name: str) -> str:
    logging.disable(logging.WARNING)
    md = DataLoader(ROOT / "data").load()
    strat = RUNS[name][1]()
    res = Backtester(md, strat, BacktestConfig(), record_orders=False).run()
    m = PerformanceAnalyzer(BacktestConfig()).summary(res, None, bill_rate_from_market(md))
    diag = pd.DataFrame(getattr(strat, "diagnostics", [])) if isinstance(strat, CreditRV) else pd.DataFrame()
    with open(OUT / f"{name}.pkl", "wb") as f:
        pickle.dump({"daily": res.daily, "metrics": m, "diag": diag}, f)
    return name


def table() -> None:
    rows, years = {}, {}
    for name, (label, _) in RUNS.items():
        p = OUT / f"{name}.pkl"
        if not p.exists():
            continue
        r = pickle.load(open(p, "rb"))
        d, m = r["daily"], r["metrics"]
        pnl, y = d["pnl"], d.index.year
        row = {
            "Sharpe (project)": m["sharpe"], "Sharpe net of financing": m["sharpe_net_of_financing"],
            "ex-2020": sharpe_ratio(pnl[y != 2020] / 1e7), "2020-22": sharpe_ratio(pnl[y <= 2022] / 1e7),
            "2023-26": sharpe_ratio(pnl[y >= 2023] / 1e7), "net PnL $K": pnl.sum() / 1e3,
            "ann. vol %": 100 * m["annualized_vol"], "max DD %": 100 * m["max_drawdown_pct"],
            "2022 PnL $K": pnl[y == 2022].sum() / 1e3, "costs $K/yr": m["annualized_costs"] / 1e3,
            "avg GMV $MM": m["avg_gmv"] / 1e6, "max GMV $MM": m["max_gmv"] / 1e6, "breach days": m["gmv_breach_days"],
        }
        if len(r["diag"]):
            dg = r["diag"]
            row["overlay weight (median)"] = float(dg["w1"].median())
            row["days overlay capacity-scaled %"] = 100 * float((dg["capacity_scale"] < 1).mean())
        rows[label] = row
        years[label] = pnl.groupby(y).sum() / 1e3
    T = pd.DataFrame(rows).T
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "summary.csv")
    pd.DataFrame(years).to_csv(OUT / "by_year.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:,.2f}".format):
        print(T.to_string())
        print("\nNet PnL by year ($K):")
        print(pd.DataFrame(years).round(0).to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [n for n in RUNS if not (OUT / f"{n}.pkl").exists()]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for n in ex.map(run_one, todo):
            print("done", n, flush=True)
    table()
