"""Our in-sample strategy under three data treatments (reports/universe_and_dividends.md).

  full_raw      : all 213 ETFs, supplied distribution file as is (the insample_max submission)
  full_imputed  : all 213 ETFs, missing Dec 2024 - Jul 2025 distributions imputed (src/dividend_gaps.py)
  clean46_*     : Michael/Tanvi universe (167 ETFs blocked); the strategy as tuned, its three components alone,
                  and the blend re-weighted for this universe (stage 2, after the components finish)

    python reports/run_universe_dividends.py           # stage 1
    python reports/run_universe_dividends.py refit     # stage 2: re-weighted blend on clean46
"""
from __future__ import annotations

import json
import logging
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
from src.dividend_gaps import exclusion_list  # noqa: E402
from src.strategies import CreditCoreDial, InSampleMax, ResidualReversion  # noqa: E402
from src.strategies.credit_core import INSAMPLE_CORE, INSAMPLE_OV  # noqa: E402

OUT = ROOT / "results" / "universe_dividends"
OV1 = dict(INSAMPLE_OV, pca_window=126, n_factors=1)
OV2 = dict(INSAMPLE_OV, pca_window=252, n_factors=2)

RUNS = {
    "full_raw": ("insample", {}, False, False),
    "full_imputed": ("insample", {}, True, False),
    "clean46_insample": ("insample", {}, False, True),
    "clean46_core": ("core", {}, False, True),
    "clean46_ov1": ("overlay", OV1, False, True),
    "clean46_ov2": ("overlay", OV2, False, True),
    "full_imputed_core": ("core", {}, True, False),
    "full_imputed_ov1": ("overlay", OV1, True, False),
    "full_imputed_ov2": ("overlay", OV2, True, False),
}


def clean_blocked() -> frozenset:
    md = DataLoader(ROOT / "data").load()
    ca = md.corp_actions
    splits = ca.loc[ca["inferred"].astype(bool) & (ca["kind"] == "split"), "symbol"]
    return frozenset(exclusion_list(md.cash_dividend, splits))


def build(kind: str, kw: dict):
    if kind == "insample":
        return InSampleMax(**kw)
    if kind == "core":
        return CreditCoreDial(overlay=False, notional=20e6, **INSAMPLE_CORE)
    if kind == "overlay":
        return ResidualReversion(**kw)
    if kind == "blend":
        w1, w2, scale = kw["w1"], kw["w2"], kw["scale"]
        return CreditCoreDial(notional=20e6 * scale, overlay_kwargs=OV1, overlay_weight=w1 * scale,
                              extra_overlays=[(OV2, w2 * scale)], **INSAMPLE_CORE)
    raise ValueError(kind)


def run_one(item) -> str:
    name, (kind, kw, impute, restrict) = item
    logging.disable(logging.WARNING)
    md = DataLoader(ROOT / "data").load(impute_dividends=impute)
    cfg = BacktestConfig(blocked_symbols=clean_blocked() if restrict else frozenset())
    res = Backtester(md, build(kind, kw), cfg, record_orders=False).run()
    with open(OUT / f"{name}.pkl", "wb") as f:
        pickle.dump({"daily": res.daily, "positions": res.positions}, f)
    return name


def tangency(names: list[str]) -> np.ndarray:
    X = np.column_stack([pickle.load(open(OUT / f"{n}.pkl", "rb"))["daily"]["pnl"].to_numpy() for n in names])
    z = np.linalg.solve(np.cov(X.T), X.mean(0))
    return z / z[0]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    runs = dict(RUNS)
    if len(sys.argv) > 1 and sys.argv[1] == "refit":
        for prefix in ("clean46", "full_imputed"):
            w = tangency([f"{prefix}_core", f"{prefix}_ov1", f"{prefix}_ov2"])
            print(prefix, "tangency weights core : ov1 : ov2 =", np.round(w, 3))
            json.dump({"weights": list(w)}, open(OUT / f"{prefix}_weights.json", "w"))
            for s in (0.4, 0.5, 0.6):
                runs[f"{prefix}_refit_s{s}"] = ("blend", {"w1": max(w[1], 0), "w2": max(w[2], 0), "scale": s},
                                               prefix == "full_imputed", prefix == "clean46")
        runs = {k: v for k, v in runs.items() if "refit" in k}
    todo = [(n, c) for n, c in runs.items() if not (OUT / f"{n}.pkl").exists()]
    with ProcessPoolExecutor(max_workers=9) as ex:
        for n in ex.map(run_one, todo):
            print("done", n, flush=True)
