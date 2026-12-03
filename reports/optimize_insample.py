"""In-sample Sharpe optimisation (project objective: full-sample Sharpe, all 1,699 days, rf = 0).

Stage 1: core variants (no overlay). Stage 2: overlay variants alone. Stage 3: blends of the best
core and overlay series, chosen on their daily PnL and then confirmed with a real end-to-end backtest.
Decisions stay causal (same DecisionContext / look-ahead tests); only the parameter choice is in-sample.

    python reports/optimize_insample.py stage1
    python reports/optimize_insample.py stage2
    python reports/optimize_insample.py confirm   # runs CONFIRM configs
    add --screened to run on the 40-ETF trading universe (src/universe.py); results go to results/opt_screened
"""
from __future__ import annotations

import itertools
import logging
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtester import Backtester  # noqa: E402
from src.config import BacktestConfig  # noqa: E402
from src.universe import blocked_symbols  # noqa: E402
from src.data_loader import DataLoader  # noqa: E402
from src.strategies import CreditCoreDial, ResidualReversion  # noqa: E402

SCREENED = "--screened" in sys.argv
OUT = ROOT / "results" / ("opt_screened" if SCREENED else "opt")

STAGE1 = {}
for f, vd, tilt, ms in itertools.product((0.0, 0.25), (21, 63, 126, 252), (0.0, 1.0, 2.0), (50.0, 150.0)):
    STAGE1[f"core_f{f}_vd{vd}_t{tilt}_s{int(ms)}"] = ("core", dict(hedge=f, vol_days=vd, tilt=tilt, min_spread_bp=ms))

STAGE2 = {}
for pw, k, e in itertools.product((126, 252), (1, 2, 3), (1.25, 1.75, 2.25)):
    STAGE2[f"ov_pw{pw}_k{k}_e{e}"] = ("overlay", dict(pca_window=pw, n_factors=k, entry=e, exit_long=0.0,
                                                      exit_short=0.0, use_3pm=False))
for pw in (126, 252):
    STAGE2[f"ov_pw{pw}_k1_AL3pm"] = ("overlay", dict(pca_window=pw, n_factors=1))   # A&L exits, 3PM update

# Stage 3 (chosen from blend_insample.py): best core + 1-factor overlay (126d PCA) + 2-factor overlay
# (252d PCA), tangency weights 1 : 1.01 : 1.53, scaled by s so gross fits under the $57MM target.
CORE_BEST = dict(hedge=0.25, vol_days=63, tilt=1.0, min_spread_bp=50.0)
OV_SLOW = dict(exit_long=0.0, exit_short=0.0, use_3pm=False, entry=1.25, hedge_tolerance=None)
OV_K1 = dict(OV_SLOW, pca_window=126, n_factors=1)
OV_K2 = dict(OV_SLOW, pca_window=252, n_factors=2)
CONFIRM: dict[str, tuple[str, dict]] = {}
for s in (0.30, 0.40, 0.50):
    CONFIRM[f"combo3_s{s}"] = ("combo", dict(CORE_BEST, notional=20e6 * s, overlay_kwargs=OV_K1,
                                             overlay_weight=1.01 * s, extra_overlays=[(OV_K2, 1.53 * s)]))
CONFIRM["combo2_s0.5"] = ("combo", dict(CORE_BEST, notional=10e6, overlay_kwargs=OV_K1, overlay_weight=0.79))


def build(kind: str, kw: dict):
    if kind == "core":
        return CreditCoreDial(overlay=False, **kw)
    if kind == "overlay":
        return ResidualReversion(**kw)
    if kind == "combo":
        return CreditCoreDial(overlay=True, **kw)
    raise ValueError(kind)


def run_one(item) -> str:
    name, (kind, kw), screened = item
    logging.disable(logging.WARNING)
    md = DataLoader(ROOT / "data").load()
    strat = build(kind, kw)
    cfg = BacktestConfig(blocked_symbols=blocked_symbols(md) if screened else frozenset())
    res = Backtester(md, strat, cfg, record_orders=False).run()
    with open(OUT / f"{name}.pkl", "wb") as f:
        pickle.dump({"kind": kind, "kw": kw, "daily": res.daily, "warmup": strat.warmup}, f)
    return name


def run(configs: dict, workers: int = 11) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(n, c, SCREENED) for n, c in configs.items() if not (OUT / f"{n}.pkl").exists()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for n in ex.map(run_one, todo):
            print("done", n, flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    run({"stage1": STAGE1, "stage2": STAGE2, "confirm": CONFIRM}[stage])
