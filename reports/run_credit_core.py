"""Backtests for the credit core + duration dial + overlay design (reports/credit_core_dial.md).

Each run adds one piece, so each layer's contribution can be read off:
  core_unhedged   core only, keeps 100% of its DV01
  core_hedged     core with DV01 fully hedged (Asvanunt & Richardson: credit premium only)
  core_static50   core with a fixed 50% hedge = the dial's neutral point (control for the dial)
  core_dial       core with the duration dial
  full            core + dial + residual-reversion overlay (the proposed strategy)
  full_static50   core + fixed 50% hedge + overlay
  full_hedged     core + full hedge + overlay (ADDED AFTER seeing the results above: post hoc)
  overlay_stable  overlay alone, stable hedge (compare with grid_e2.25_xmean_3pm0)
  bench_liquid10_20mm  long-only buy-and-hold of the 10 most liquid ETFs, same $20MM notional

    python reports/run_credit_core.py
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
from src.strategies import CreditCoreDial, LiquidBasketHold, ResidualReversion  # noqa: E402
from src.strategies.credit_core import OVERLAY_DEFAULTS  # noqa: E402

OUT = ROOT / "results" / "credit_core"
WARMUP = 253

RUNS = {
    "core_unhedged": lambda: CreditCoreDial(hedge=1.0, overlay=False),
    "core_hedged": lambda: CreditCoreDial(hedge=0.0, overlay=False),
    "core_static50": lambda: CreditCoreDial(hedge=0.5, overlay=False),
    "core_dial": lambda: CreditCoreDial(hedge="dial", overlay=False),
    "full": lambda: CreditCoreDial(hedge="dial", overlay=True),
    "full_static50": lambda: CreditCoreDial(hedge=0.5, overlay=True),
    "full_hedged": lambda: CreditCoreDial(hedge=0.0, overlay=True),          # post hoc, see docstring
    "overlay_stable": lambda: ResidualReversion(**OVERLAY_DEFAULTS),
    "bench_liquid10_20mm": lambda: LiquidBasketHold(n=10, notional=20e6, warmup=WARMUP),
}


def run_one(name: str) -> str:
    logging.disable(logging.WARNING)
    md = DataLoader(ROOT / "data").load()
    strat = RUNS[name]()
    strat.warmup = WARMUP
    res = Backtester(md, strat, record_orders=False).run()
    out = {"daily": res.daily, "positions": res.positions, "signals": res.signals}
    for part in ("core", "dial", "overlay"):
        comp = getattr(strat, part, None)
        if comp is not None:
            out[f"{part}_diag"] = comp.diagnostics
    if isinstance(strat, ResidualReversion):
        out["overlay_diag"] = strat.diagnostics
    with open(OUT / f"{name}.pkl", "wb") as f:
        pickle.dump(out, f)
    return name


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [n for n in RUNS if not (OUT / f"{n}.pkl").exists()]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for n in ex.map(run_one, todo):
            print("done", n, flush=True)
