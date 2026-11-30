"""Section 2 of docs/combined_portfolio.md: the volatility-managed credit book (component 1) against the unmanaged
base book, the run without seeding, and the robustness grid.

    python scripts/robustness_vol_managed.py

Runs through the engine on the full sample:
  * the unmanaged base book at every rebalance band;
  * VolManagedCredit for every (EWMA half-life, rebalance band) pair;
  * VolManagedCredit at the chosen setting (20-day half-life, 10% band) with seed_from_history=False, i.e. a
    volatility reference built only from the strategy's own trading history.
Writes results/vol_managed/section2.csv (base book against component 1, and the run without seeding) and
results/vol_managed/robustness_vol_managed.csv (every run). Sharpe is the project formula unless marked
"net of financing".
"""
from __future__ import annotations

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtester import Backtester  # noqa: E402
from src.config import BacktestConfig  # noqa: E402
from src.data_loader import DataLoader  # noqa: E402
from src.performance import PerformanceAnalyzer, bill_rate_from_market, max_drawdown, sharpe_ratio  # noqa: E402
from src.strategies.hedged_credit import HedgedCreditBase  # noqa: E402
from src.strategies.vol_managed import VolManagedCredit  # noqa: E402

HALFLIVES = (10, 20, 40)
BANDS = (0.05, 0.10, 0.20)
CHOSEN = (20, 0.10)  # half-life, band used for component 1
_MARKET = None


def _init(data_dir: str) -> None:
    global _MARKET
    _MARKET = DataLoader(data_dir).load()


def _run(spec: tuple[str, float | None, float]) -> dict:
    kind, halflife, band = spec
    if kind == "base":
        strategy = HedgedCreditBase(band=band)
    else:
        strategy = VolManagedCredit(halflife=halflife, band=band, seed_from_history=(kind == "vol_managed"))
    config = BacktestConfig()
    r = Backtester(_MARKET, strategy, config, record_orders=False).run()
    m = PerformanceAnalyzer(config).summary(r, None, bill_rate_from_market(_MARKET))
    d, cap = r.daily, config.initial_capital
    pnl, idx = d["pnl"], d.index
    equity = cap + pnl.cumsum()
    return {
        "strategy": kind, "halflife": halflife, "band": band,
        "sharpe_project": m["sharpe"],
        "sharpe_net_of_financing": m.get("sharpe_net_of_financing"),
        "sharpe_excl_2020": sharpe_ratio(pnl[idx.year != 2020] / cap),
        "max_dd_pct": 100 * m["max_drawdown_pct"],
        "max_dd_usd": m["max_drawdown_usd"],
        "max_dd_trough": (equity.cummax() - equity).idxmax().date(),
        "max_dd_pct_excl_2020": 100 * max_drawdown(pnl[idx.year != 2020], cap)[1],
        "pnl_mar_2020_usd": float(pnl[(idx >= "2020-03-01") & (idx < "2020-04-01")].sum()),
        "annual_pnl_usd": m["annualized_net_pnl"],
        "annual_vol_pct": 100 * m["annualized_vol"],
        "avg_gmv_mm": d["gmv"].mean() / 1e6,
        "max_gmv_mm": d["gmv"].max() / 1e6,
        "total_costs_usd": float(d["costs"].sum()),
        "trading_days": m["trading_days"],
        "gmv_breach_days": int(d["gmv_breach"].sum()),
    }


def main(data_dir: str = "data", out: str = "results/vol_managed") -> pd.DataFrame:
    specs = (
        [("base", None, b) for b in BANDS]
        + [("vol_managed", h, b) for h, b in itertools.product(HALFLIVES, BANDS)]
        + [("vol_managed_no_seeding", *CHOSEN)]
    )
    with ProcessPoolExecutor(max_workers=4, initializer=_init, initargs=(data_dir,)) as pool:
        rows = list(pool.map(_run, specs))
    table = pd.DataFrame(rows)
    chosen = (table["band"] == CHOSEN[1]) & (table["halflife"].isna() | (table["halflife"] == CHOSEN[0]))
    section2 = table[chosen].set_index("strategy").T
    Path(out).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(out) / "robustness_vol_managed.csv", index=False)
    section2.to_csv(Path(out) / "section2.csv")
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:,.2f}".format):
        print("Base book against component 1, and component 1 without seeding (20-day half-life, 10% band):")
        print(section2.to_string())
        print("\nRobustness grid:")
        grid = table[table["strategy"] != "vol_managed_no_seeding"]
        print(grid[["strategy", "halflife", "band", "sharpe_project", "sharpe_excl_2020", "max_dd_pct",
                    "pnl_mar_2020_usd", "total_costs_usd", "trading_days"]].to_string(index=False))
    return table


if __name__ == "__main__":
    main()
