"""Backtest grid for the residual_reversion strategy (used by reports/residual_reversion.md).

Runs every configuration on the full sample and saves daily results, signals and diagnostics to
results/residual_reversion_grid/<name>.pkl. Run from the repo root:
    python reports/run_residual_reversion.py
"""
from __future__ import annotations

import logging
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtester import Backtester  # noqa: E402
from src.data_loader import DataLoader  # noqa: E402
from src.strategies import BuyAndHold, LiquidBasketHold, ResidualReversion  # noqa: E402

OUT = ROOT / "results" / "residual_reversion_grid"

V0 = dict(max_name_frac=0.05, hedge_tickers=None, min_trade_usd=50_000.0, rebalance_band=0.0)
CONFIGS: dict[str, dict] = {"v0_preregistered": V0, "v1_final": {}}
for entry in (1.25, 1.75, 2.25):
    for exit_name, ex in (("AL", dict(exit_long=0.5, exit_short=0.75)), ("mean", dict(exit_long=0.0, exit_short=0.0))):
        for use_3pm in (True, False):
            CONFIGS[f"grid_e{entry}_x{exit_name}_3pm{int(use_3pm)}"] = dict(entry=entry, use_3pm=use_3pm, **ex)
for k in (1, 5):
    CONFIGS[f"k{k}"] = dict(n_factors=k)
# Entry-threshold sweep on the slow family (exit at the mean, no 3PM update), at two position sizes.
SLOW = dict(exit_long=0.0, exit_short=0.0, use_3pm=False)
for entry in (2.25, 2.75, 3.25, 4.0):
    for size in (0.02, 0.05):
        CONFIGS[f"sweep_e{entry}_n{int(size * 100)}"] = dict(entry=entry, max_name_frac=size, **SLOW)

# Long-only benchmarks bought on the strategy's first trading day (same warm-up), same engine and costs.
WARMUP = ResidualReversion().warmup
BENCHMARKS = {
    "bench_liquid10_10mm": lambda: LiquidBasketHold(n=10, notional=10e6, warmup=WARMUP),
    "bench_liquid10_57mm": lambda: LiquidBasketHold(n=10, notional=57e6, warmup=WARMUP),
    "bench_agg_10mm": lambda: BuyAndHold("AGG", notional=10e6),
}


def make_strategy(name: str):
    if name in BENCHMARKS:
        strat = BENCHMARKS[name]()
        strat.warmup = WARMUP
        return strat
    return ResidualReversion(**CONFIGS[name])


def run_one(name: str) -> str:
    logging.disable(logging.WARNING)
    md = DataLoader(ROOT / "data").load()
    strat = make_strategy(name)
    res = Backtester(md, strat, record_orders=False).run()
    with open(OUT / f"{name}.pkl", "wb") as f:
        pickle.dump({"config": CONFIGS.get(name, {}), "daily": res.daily, "signals": res.signals,
                     "positions": res.positions, "diagnostics": getattr(strat, "diagnostics", []),
                     "members": getattr(strat, "members", [])}, f)
    return name


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [n for n in [*CONFIGS, *BENCHMARKS] if not (OUT / f"{n}.pkl").exists()]
    with ProcessPoolExecutor(max_workers=6) as ex:
        for n in ex.map(run_one, todo):
            print("done", n, flush=True)
