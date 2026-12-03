"""Every strategy we built, re-run on the 40-ETF trading universe (reports/universe40_strategies.md).

The universe is src/universe.py (same rule and thresholds as src/data_quality.py on branch
universe-40-filter): 213 symbology ETFs -> 46 with complete corporate-action records -> 40 after the
liquidity and data-coverage screen. Runs that used a fixed 253-day warm-up before keep it, so they compare
like for like with the earlier full-universe results.

    python reports/run_universe40.py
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
from src.config import BacktestConfig  # noqa: E402
from src.data_loader import DataLoader  # noqa: E402
from src.strategies import BuyAndHold, CreditCoreDial, InSampleMax, LiquidBasketHold, ResidualReversion  # noqa: E402
from src.strategies.credit_core import INSAMPLE_CORE, INSAMPLE_OV  # noqa: E402
from src.universe import blocked_symbols  # noqa: E402

OUT = ROOT / "results" / "universe40"
W = 253  # fixed warm-up used by the earlier residual-reversion / credit-core / benchmark runs
SLOW = dict(entry=2.25, exit_long=0.0, exit_short=0.0, use_3pm=False)
OV40 = dict(INSAMPLE_OV, pca_window=126, n_factors=1, entry=1.75)   # best overlay on the 40-ETF search


def retuned(scale: float):
    """Best core + best overlay from the 40-ETF search (tangency weight ~2 on the overlay), scaled."""
    return CreditCoreDial(notional=20e6 * scale, overlay_kwargs=OV40, overlay_weight=2.0 * scale, **INSAMPLE_CORE)


RUNS = {
    # residual-reversion stat arb (reports/residual_reversion.md)
    "rr_v1": (lambda: ResidualReversion(), None),
    "rr_walkforward": (lambda: ResidualReversion(**SLOW), None),
    "rr_k1": (lambda: ResidualReversion(n_factors=1), None),
    # value credit core + duration dial + overlay (reports/credit_core_dial.md)
    "core_unhedged": (lambda: CreditCoreDial(hedge=1.0, overlay=False), W),
    "core_hedged": (lambda: CreditCoreDial(hedge=0.0, overlay=False), W),
    "core_static50": (lambda: CreditCoreDial(hedge=0.5, overlay=False), W),
    "core_dial": (lambda: CreditCoreDial(hedge="dial", overlay=False), W),
    "full": (lambda: CreditCoreDial(hedge="dial", overlay=True), W),
    "full_hedged": (lambda: CreditCoreDial(hedge=0.0, overlay=True), W),
    # in-sample optimised (reports/insample_optimization.md)
    "insample_max": (lambda: InSampleMax(), None),
    "insample40_s0.4": (lambda: retuned(0.4), None),
    "insample40_s0.5": (lambda: retuned(0.5), None),
    # benchmarks
    "liquid10_10mm": (lambda: LiquidBasketHold(n=10, notional=10e6, warmup=W), W),
    "liquid10_20mm": (lambda: LiquidBasketHold(n=10, notional=20e6, warmup=W), W),
    "agg_10mm": (lambda: BuyAndHold("AGG", notional=10e6), W),
}


def run_one(name: str) -> str:
    logging.disable(logging.WARNING)
    md = DataLoader(ROOT / "data").load()
    factory, warmup = RUNS[name]
    strat = factory()
    if warmup is not None:
        strat.warmup = warmup
    res = Backtester(md, strat, BacktestConfig(blocked_symbols=blocked_symbols(md)), record_orders=False).run()
    out = {"daily": res.daily, "positions": res.positions, "signals": res.signals}
    with open(OUT / f"{name}.pkl", "wb") as f:
        pickle.dump(out, f)
    return name


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [n for n in RUNS if not (OUT / f"{n}.pkl").exists()]
    with ProcessPoolExecutor(max_workers=11) as ex:
        for n in ex.map(run_one, todo):
            print("done", n, flush=True)
