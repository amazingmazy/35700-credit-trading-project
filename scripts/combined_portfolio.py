"""Combined portfolio: our volatility-managed credit book plus the teammates' three audited books, traded as ONE
book through the engine (src/strategies/combined.py).

    python scripts/combined_portfolio.py

The teammates' books are rebuilt with their helpers in scripts/audit/common.py, line for line as in
scripts/audit/engine_runs.py (the rebuild reproduces their section 8 figures), and enter as `Lookup` sleeves of
precomputed weights. When their strategies are registered classes, replace each Lookup with the class.

Sleeve weights are the books' own engine weights (fractions of the $57MM target, after their scale factors)
times an equal share. Writes results/combined/{comparison.csv, daily_pnl.csv}.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "audit"))
sys.path.insert(0, str(ROOT))

from common import (  # noqa: E402  (loads the market and the research panels on import)
    H, Lookup, carried_weights, dlag, dur, gs, held, hy, ig, market, p, pair_position, per_gross, signals, sym, ttm,
    with_hedge,
)
import pandas as pd  # noqa: E402

from src.backtester import Backtester  # noqa: E402
from src.config import BacktestConfig  # noqa: E402
from src.performance import PerformanceAnalyzer, bill_rate_from_market, max_drawdown, sharpe_ratio  # noqa: E402
from src.strategies.combined import CombinedBook  # noqa: E402
from src.strategies.vol_managed import VolManagedCredit  # noqa: E402

OUT = ROOT / "results" / "combined"
CAP = 1e7


# ----------------------------------------------------------------------------- teammates' books (engine weights)
def loans_vs_hyg(hold: int) -> pd.DataFrame:
    pos0 = {leg: pair_position(leg).fillna(0.0) for leg in ("BKLN", "SRLN")}
    w = pd.DataFrame({leg: pos0[leg].rolling(hold, min_periods=1).mean() for leg in ("BKLN", "SRLN")})
    w["HYG"] = -w.sum(axis=1)
    return with_hedge(w, H) * (0.9 / (2.1 * 2 + 0.2))


def hy_raw_edge(hold: int = 60) -> pd.DataFrame:
    edge = signals.hazard_edge_fit(p, hy, 1.0, 2).edges
    w0, first = carried_weights(edge.shift(1), hy)
    w = held(w0, hold)
    w.loc[w.index < first] = 0.0
    return with_hedge(w, H) * 0.9


def ig_carry_rolldown(hold: int = 20) -> pd.DataFrame:
    fit_ig = signals.hazard_edge_fit(p, ig, 3.0, 3)
    roll_ig = signals.rolldown_pct(fit_ig, ttm[ig], dur[ig], per_bp=True)
    w0, first = carried_weights(((gs[ig] / 100 + roll_ig) / dur[ig]).shift(1), ig)
    w = per_gross((w0.rolling(hold, min_periods=1).mean() / dlag[ig]).fillna(0.0))
    w.loc[w.index < first] = 0.0
    full = with_hedge(w, H)
    return full * (0.95 / full.abs().sum(axis=1).max())


def lookup(name: str, w: pd.DataFrame) -> Lookup:
    return Lookup(name, w.rename(columns=sym))


# ----------------------------------------------------------------------------- runs
def summarise(label: str, book: CombinedBook) -> tuple[dict, pd.Series]:
    config = BacktestConfig()
    r = Backtester(market, book, config, record_orders=False).run()
    m = PerformanceAnalyzer(config).summary(r, None, bill_rate_from_market(market))
    pnl, d, idx = r.daily["pnl"], r.daily, r.daily.index
    row = {
        "sharpe_project": m["sharpe"],
        "sharpe_net_of_financing": m["sharpe_net_of_financing"],
        "sharpe_excl_2020": sharpe_ratio(pnl[idx.year != 2020] / CAP),
        "sharpe_2020_22": sharpe_ratio(pnl[idx.year <= 2022] / CAP),
        "sharpe_2023_26": sharpe_ratio(pnl[idx.year >= 2023] / CAP),
        "annual_pnl_k": m["annualized_net_pnl"] / 1e3,
        "annual_vol_pct": 100 * m["annualized_vol"],
        "max_dd_pct": 100 * m["max_drawdown_pct"],
        "max_dd_usd_k": m["max_drawdown_usd"] / 1e3,
        "mar_2020_pnl_k": pnl[(idx >= "2020-03-01") & (idx < "2020-04-01")].sum() / 1e3,
        "avg_gmv_mm": d["gmv"].mean() / 1e6,
        "max_gmv_mm": d["gmv"].max() / 1e6,
        "gmv_breach_days": m["gmv_breach_days"],
        "total_costs_k": d["costs"].sum() / 1e3,
        "trading_days": m["trading_days"],
        "avg_abs_dv01": d["dv01"].abs().mean(),
        "audit_required_d5": m["sharpe_audit_required"],
    }
    print(f"done: {label}", flush=True)
    return row, pnl


def main() -> pd.DataFrame:
    ig20, hy60 = ig_carry_rolldown(20), hy_raw_edge(60)
    runs = {
        "A: vol + loans(20d) + hy edge + ig carry": {
            "vol_managed": (VolManagedCredit(), 0.25), "loans": (lookup("loans20", loans_vs_hyg(20)), 0.25),
            "hy_edge": (lookup("hy60", hy60), 0.25), "ig_carry": (lookup("ig20", ig20), 0.25),
        },
        "B: vol + loans(60d) + hy edge + ig carry": {
            "vol_managed": (VolManagedCredit(), 0.25), "loans": (lookup("loans60", loans_vs_hyg(60)), 0.25),
            "hy_edge": (lookup("hy60", hy60), 0.25), "ig_carry": (lookup("ig20", ig20), 0.25),
        },
        "C: teammates' three only, loans(20d)": {
            "loans": (lookup("loans20", loans_vs_hyg(20)), 1 / 3), "hy_edge": (lookup("hy60", hy60), 1 / 3),
            "ig_carry": (lookup("ig20", ig20), 1 / 3),
        },
    }
    rows, pnls = {}, {}
    for label, sleeves in runs.items():
        rows[label], pnls[label] = summarise(label, CombinedBook(sleeves))
    table = pd.DataFrame(rows).T
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "comparison.csv")
    pd.DataFrame(pnls).to_csv(OUT / "daily_pnl.csv")
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:,.2f}".format):
        print("\n", table.T.to_string())
    return table


if __name__ == "__main__":
    main()
