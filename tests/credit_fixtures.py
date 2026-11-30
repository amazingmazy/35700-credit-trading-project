"""Synthetic market for the hedged-credit strategies: real tickers, a calm regime then a stressed one.

Each day a rates shock dy moves every fund by -duration x dy. Credit funds also load on a common credit
factor f and an idiosyncratic shock. In the second half ("stress", from STRESS_START) f is three times as
volatile and the idiosyncratic shocks shrink, so both volatility and cross-fund correlation rise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import MarketData

CREDIT = ("HYG", "JNK", "LQD")
ANCHORS = ("SHY", "IEF", "TLT")
DURATION = {"HYG": 3.5, "JNK": 3.2, "LQD": 8.0, "SHY": 1.9, "IEF": 7.0, "TLT": 16.0}
N_DATES = 160
STRESS_START = 100
DATES = pd.bdate_range("2023-01-02", periods=N_DATES)


def simulate_returns(seed: int = 7, stress: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = N_DATES
    dy = rng.normal(0, 0.0005, n)  # rates shock (yield change, decimal)
    f_vol = np.where(np.arange(n) >= STRESS_START, 0.006, 0.002) if stress else np.full(n, 0.002)
    e_vol = np.where(np.arange(n) >= STRESS_START, 0.0005, 0.002) if stress else np.full(n, 0.002)
    f = rng.normal(0, 1, n) * f_vol
    out = {}
    for t, d in DURATION.items():
        r = -d * dy
        if t in CREDIT:
            r = r + 0.0002 + f + rng.normal(0, 1, n) * e_vol
        out[t] = r
    return pd.DataFrame(out, index=DATES)


def make_credit_frames(seed: int = 7, stress: bool = True):
    """Long-format EOD / 3PM / corp-action / symbology frames (symbol = ticker) like the supplied files."""
    rets = simulate_returns(seed, stress)
    eod_rows, snap_rows = [], []
    for t in rets.columns:
        px = 100.0 * np.cumprod(1 + rets[t].to_numpy())
        for k, d in enumerate(DATES):
            c = px[k]
            eod_rows.append({
                "symbol": t, "date": d, "open": c, "high": c, "low": c, "close": c,
                "bid": c - 0.01, "ask": c + 0.01, "volume": 5_000_000.0,
                "duration": DURATION[t], "dv01": c * DURATION[t] / 100.0, "spread": 100.0,
            })
            snap_rows.append({"symbol": t, "date": d, "last": c, "bid": c - 0.01, "ask": c + 0.01})
    corp_cols = ["symbol", "declared_date", "ex_date", "record_date", "payable_date",
                 "dividend_amount", "dividend_frequency", "dividend_type", "ex_date_adj"]
    corp = pd.DataFrame(columns=corp_cols)
    for c in ("declared_date", "ex_date", "record_date", "payable_date", "ex_date_adj"):
        corp[c] = pd.to_datetime(corp[c])
    symbology = pd.DataFrame({"symbol": list(rets.columns), "ticker": list(rets.columns)})
    return pd.DataFrame(eod_rows), pd.DataFrame(snap_rows), corp, symbology


def make_credit_market(seed: int = 7, stress: bool = True) -> MarketData:
    return MarketData.from_frames(*make_credit_frames(seed, stress))


# Small windows so the strategies become active early in the 160-day sample.
FAST = dict(credit=CREDIT, anchors=ANCHORS, risk_window=20, min_history=20, lookback=120, duration_override={})
