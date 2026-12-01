"""Look-ahead audit for the full pipeline: raw files -> DataLoader -> DecisionContext -> strategy -> risk.

Main test (perturbation): for a decision date T, rebuild MarketData from RAW frames in which
  * every EOD row dated T has its values scrambled (the day-T close/volume are unknown at 3:45PM),
  * every EOD and 3PM row after T is deleted,
  * every corporate action declared after T is deleted,
then rerun the backtest. Every strategy target and signal dated <= T, and every daily PnL dated < T,
must equal the clean run exactly. Because the data is rebuilt from raw frames, this also catches
leaks in the loader (calendar, cleaning, total returns), not only in the strategy. The trading universe is
the one exception: it is a declared full-sample data-quality filter, so both runs use the clean universe.

A control strategy that deliberately peeks at the day-T close must FAIL the same check, which shows
the test can actually detect a leak.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtester import Backtester
from src.data_loader import DataLoader, MarketData
from src.strategies import ResidualReversion, residual_reversion
from src.strategies.base import Strategy

REAL_DATA = Path(__file__).resolve().parents[1] / "data"


# ---------------------------------------------------------------------------- helpers
def poison_raw(eod, snap, corp, T, seed=0):
    """Raw frames as they would look to someone who only knows what is public at 3:45PM on T."""
    rng = np.random.default_rng(seed)
    eod = eod[eod["date"] <= T].copy()
    num = [c for c in eod.columns if c not in ("symbol", "date") and pd.api.types.is_numeric_dtype(eod[c])]
    today = eod["date"] == T
    eod.loc[today, num] = eod.loc[today, num].to_numpy() * rng.uniform(0.3, 3.0, (today.sum(), len(num)))
    snap = snap[snap["date"] <= T].copy()
    corp = corp[corp["declared_date"] <= T].copy()
    return eod, snap, corp


def run_pair(raw, make_strategy, T, universe_rule: str = "screened"):
    """Clean run vs a run on data poisoned from day T on.

    The trading universe (src/data_quality.py) is a declared full-sample filter (docs/universe.md, section 6),
    so it is held fixed: the poisoned market uses the clean market's universe. Everything else (calendar,
    returns, corporate actions, the strategy and the engine) is rebuilt from the poisoned data and must be
    causal.
    """
    eod, snap, corp, sym = raw
    full = MarketData.from_frames(eod, snap, corp, sym, universe_rule=universe_rule)
    cut = MarketData.from_frames(*poison_raw(eod, snap, corp, T), sym, universe_rule="none")
    cut.quality = full.quality
    a = Backtester(full, make_strategy(), record_targets=True, record_orders=False).run()
    b = Backtester(cut, make_strategy(), record_targets=True, record_orders=False).run()
    return a, b


def assert_same_through(a, b, T):
    pd.testing.assert_frame_equal(a.targets.loc[:T], b.targets.loc[:T])
    if not a.signals.empty or not b.signals.empty:
        pd.testing.assert_frame_equal(a.signals.loc[:T], b.signals.loc[:T])
    before = a.daily.index < T
    pd.testing.assert_series_equal(a.daily.loc[before, "pnl"], b.daily.loc[b.daily.index < T, "pnl"])


def synthetic_raw(n_sym=30, n_days=120, seed=1):
    """Factor-plus-mean-reverting-residual ETF panel in the supplied raw-file layout."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    syms = [f"S{i:02d}" for i in range(n_sym)]
    f = rng.normal(0, 0.004, (n_days, 2))
    beta = rng.uniform(0.3, 1.5, (2, n_sym))
    e = np.zeros((n_days, n_sym))
    for t in range(1, n_days):
        e[t] = 0.7 * e[t - 1] + rng.normal(0, 0.002, n_sym)
    r = f @ beta + np.diff(e, axis=0, prepend=0)
    close = 50 * np.cumprod(1 + r, axis=0)
    dur = rng.uniform(1, 10, n_sym)
    eod_rows, snap_rows = [], []
    for t, d in enumerate(dates):
        for j, s in enumerate(syms):
            c = close[t, j]
            eod_rows.append({"symbol": s, "date": d, "close": c, "bid": c - .01, "ask": c + .01,
                             "volume": 2e6, "duration": dur[j], "dv01": c * dur[j] / 100})
            p = (close[t - 1, j] if t else c) * (1 + 0.7 * r[t, j])  # 3PM price: part of the day's move
            snap_rows.append({"symbol": s, "date": d, "last": p, "bid": p - .02, "ask": p + .02})
    cols = ["symbol", "declared_date", "ex_date", "record_date", "payable_date",
            "dividend_amount", "dividend_frequency", "dividend_type", "ex_date_adj"]
    corp_rows = []
    for k, t in enumerate(range(20, n_days, 15)):
        ex = dates[t]
        corp_rows.append({"symbol": syms[k % n_sym], "declared_date": ex - pd.Timedelta(days=10), "ex_date": ex,
                          "record_date": ex, "payable_date": ex, "dividend_amount": 0.15,
                          "dividend_frequency": "Monthly", "dividend_type": "Income", "ex_date_adj": ex})
    corp = pd.DataFrame(corp_rows, columns=cols)
    sym = pd.DataFrame({"symbol": syms, "ticker": [f"T{s}" for s in syms]})
    return pd.DataFrame(eod_rows), pd.DataFrame(snap_rows), corp, sym


def small_rr():
    return ResidualReversion(pca_window=60, resid_window=30, n_factors=2, min_adv=0.0, adv_days=20,
                             min_vol=0.0, max_reversion_days=1e9, hedge_tickers=None, n_hedge=4,
                             min_trade_usd=0.0, rebalance_band=0.0)


class PeekAtClose(Strategy):
    """Control: cheats by reading the day-T close. The audit must catch it."""

    name = "peek"

    def generate_targets(self, ctx):
        close_T = ctx._market.eod["close"].iloc[ctx._i]
        w = (close_T - close_T.mean()) / close_T.std()
        return ctx.weights_to_shares(w / w.abs().sum(), gross=1e6)


# ---------------------------------------------------------------------------- tests
class TestStrategyUsesOnlyPublicContext:
    def test_no_private_access_in_source(self):
        # any attribute access like ctx._market / ctx._i would bypass the information rule
        tree = ast.parse(inspect.getsource(residual_reversion))
        private = [n.attr for n in ast.walk(tree)
                   if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                   and n.value.id == "ctx" and n.attr.startswith("_")]
        assert private == []

    def test_partial_return_ignores_inferred_corp_actions(self):
        # inferred splits are detected from the day-T close; the strategy must not read them
        src = inspect.getsource(ResidualReversion._partial_return)
        assert '~ca["inferred"]' in src


class TestPerturbationSynthetic:
    @pytest.fixture(scope="class")
    def raw(self):
        return synthetic_raw()

    def test_strategy_actually_trades(self, raw):
        res = Backtester(MarketData.from_frames(*raw), small_rr()).run()
        assert res.daily["traded_shares"].iloc[61:].gt(0).sum() > 20
        assert not res.signals.empty

    @pytest.mark.parametrize("t", [70, 95, 119])
    def test_residual_reversion_no_lookahead(self, raw, t):
        T = pd.bdate_range("2023-01-02", periods=120)[t]
        a, b = run_pair(raw, small_rr, T)
        assert_same_through(a, b, T)

    def test_control_peeking_strategy_is_detected(self, raw):
        T = pd.bdate_range("2023-01-02", periods=120)[80]
        a, b = run_pair(raw, PeekAtClose, T)
        with pytest.raises(AssertionError):
            assert_same_through(a, b, T)


@pytest.mark.slow
@pytest.mark.skipif(not (REAL_DATA / "etf_data_eod.parquet").exists(), reason="supplied data not present")
class TestPerturbationRealData:
    """Default strategy on the supplied data, including the days next to the two inferred splits."""

    @pytest.fixture(scope="class")
    def raw(self):
        r = DataLoader(REAL_DATA).read_raw()
        return r["eod"], r["snap"], r["corp_actions"], r["symbology"]

    @pytest.mark.parametrize("day", ["2021-04-12", "2021-04-13", "2022-03-24", "2022-03-25", "2023-03-13",
                                     "2025-04-07"])
    def test_default_strategy_no_lookahead(self, raw, day):
        eod, snap, corp, sym = raw
        dates = pd.DatetimeIndex(sorted(set(eod["date"]) & set(snap["date"])))
        i = dates.get_loc(pd.Timestamp(day))
        lo, hi = dates[i - 300], dates[min(i + 5, len(dates) - 1)]
        window = (eod[(eod.date >= lo) & (eod.date <= hi)], snap[(snap.date >= lo) & (snap.date <= hi)], corp, sym)
        T = dates[i]
        a, b = run_pair(window, ResidualReversion, T)
        assert a.daily["traded_shares"].loc[:T].gt(0).any()  # the strategy is live in the window
        assert_same_through(a, b, T)
