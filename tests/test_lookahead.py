"""Look-ahead audit of the full pipeline: rebuild the market from raw files poisoned from day T on and compare runs."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import strategies
from data import DataLoader, MarketData
from engine import Backtester
from strategies import ResidualReversion, Strategy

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
    """Clean run vs a run on data poisoned from day T on; the full-sample universe screen is held fixed."""
    eod, snap, corp, sym = raw
    full = MarketData.from_frames(eod, snap, corp, sym, universe_rule=universe_rule)
    cut = MarketData.from_frames(*poison_raw(eod, snap, corp, T), sym, universe_rule="none")
    cut.quality = full.quality
    a = Backtester(full, make_strategy(), record_targets=True).run()
    b = Backtester(cut, make_strategy(), record_targets=True).run()
    return a, b


def assert_same_through(a, b, T):
    """Targets dated <= T and daily PnL dated < T must be identical in the two runs."""
    pd.testing.assert_frame_equal(a.targets.loc[:T], b.targets.loc[:T])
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
                             min_vol=0.0, max_reversion_days=1e9, hedge_tickers=("TS00", "TS01", "TS02", "TS03"),
                             min_trade_usd=0.0, rebalance_band=0.0)


class PeekAtClose(Strategy):
    """Control: cheats by reading the day-T close. The audit must catch it."""

    name = "peek"

    def generate_targets(self, ctx):
        close_T = ctx._market.eod["close"].iloc[ctx._i]
        w = (close_T - close_T.mean()) / close_T.std()
        return ctx.calc_shares_from_weights(w / w.abs().sum(), gross=1e6)


# ---------------------------------------------------------------------------- tests
class TestStrategyUsesOnlyPublicContext:
    def test_no_private_access_in_source(self):
        # any attribute access like ctx._market / ctx._i would bypass the information rule
        tree = ast.parse(inspect.getsource(strategies))
        private = [n.attr for n in ast.walk(tree)
                   if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                   and n.value.id == "ctx" and n.attr.startswith("_")]
        assert private == []


class TestPerturbationSynthetic:
    @pytest.fixture(scope="class")
    def raw(self):
        return synthetic_raw()

    def test_strategy_actually_trades(self, raw):
        res = Backtester(MarketData.from_frames(*raw), small_rr()).run()
        assert res.daily["traded_shares"].iloc[61:].gt(0).sum() > 20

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
    """Default strategy on 300-day windows of the supplied data."""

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
