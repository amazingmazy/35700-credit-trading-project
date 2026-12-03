"""Perturbation look-ahead test for Michael's precomputed weight books (they bypass the engine's info guard).

For each test date T: rebuild the raw files as known at 3:45PM on T (day-T EOD scrambled, later rows and later
corporate actions deleted), rebuild the market, the research panels and every book, and compare rows <= T with
the clean build. Universe held fixed (declared full-sample filter). Scale factors are reported separately.

Usage: python lookahead_michael.py <repo root>
"""
import importlib
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")
REPO = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO / "scripts" / "audit"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import numpy as np
import pandas as pd

import src.data_loader as dl
from test_lookahead import poison_raw

ORIG_LOAD = dl.DataLoader.load


def build(c):
    def xs_book(sig, cols, h, per_dur=False, grp=None):
        cols = [x for x in cols if x in sig.columns]
        w0, first = c.carried_weights(sig, cols, grp)
        w = w0.rolling(h, min_periods=1).mean() if h > 1 else w0
        if per_dur:
            w = (w / c.dlag[cols]).fillna(0.0)
        w = c.per_gross(w)
        w.loc[w.index < first] = 0.0
        full = c.with_hedge(w, c.H)
        return full, 0.95 / full.abs().sum(axis=1).max()

    def loans(h):
        pos0 = {leg: c.pair_position(leg).fillna(0.0) for leg in ("BKLN", "SRLN")}
        w = pd.DataFrame({leg: pos0[leg].rolling(h, min_periods=1).mean() for leg in pos0})
        w["HYG"] = -w.sum(axis=1)
        return c.with_hedge(w, c.H), 0.9 / (2.1 * 2 + 0.2)

    fit_ig, fit_hy = c.signals.hazard_edge_fit(c.p, c.ig, 3.0, 3), c.signals.hazard_edge_fit(c.p, c.hy, 1.0, 2)
    roll_ig = c.signals.rolldown_pct(fit_ig, c.ttm[c.ig], c.dur[c.ig], per_bp=True)
    return {
        "loans20": loans(20),
        "hyedge60": xs_book(fit_hy.edges.shift(1), c.hy, 60),
        "igcarry20": xs_book(((c.gs[c.ig] / 100 + roll_ig) / c.dur[c.ig]).shift(1), c.ig, 20, per_dur=True),
        "iggap20": xs_book(fit_ig.edges.shift(1), c.ig, 20),
        "nav60": xs_book(c.signals.nav_discount_lagged(c.p), c.credit, 60, grp=c.groups),
        "_liquid": (pd.DataFrame({"liquid": [",".join(c.liquid)]}), 1.0),
    }


def load_common():
    sys.modules.pop("common", None)
    return importlib.import_module("common")


clean = build(load_common())
loader = dl.DataLoader(REPO / "data")
raw = loader.read_raw()
full = ORIG_LOAD(loader)
print("raw keys:", list(raw))

for T in ["2020-03-16", "2021-06-15", "2022-09-30", "2024-05-15"]:
    T = pd.Timestamp(T)
    eod, snap, corp = poison_raw(raw["eod"], raw["snap"], raw["corp_actions"], T)
    cut = dl.MarketData.from_frames(eod, snap, corp, raw["symbology"], universe_rule="none")
    cut.quality = full.quality
    dl.DataLoader.load = lambda self, *a, **k: cut  # noqa: E731
    pois = build(load_common())
    dl.DataLoader.load = ORIG_LOAD
    for k, (w, s) in clean.items():
        w2, s2 = pois[k]
        if k == "_liquid":
            print(f"T={T.date()} liquid list same: {w.iloc[0,0] == w2.iloc[0,0]}")
            continue
        a, b = w.loc[:T], w2.loc[:T].reindex_like(w.loc[:T])
        diff = float((a - b).abs().max().max())
        print(f"T={T.date()} {k:10s} max |dw| rows<=T: {diff:.2e}   scale clean {s:.4f} poisoned {s2:.4f}", flush=True)
