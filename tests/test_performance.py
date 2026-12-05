import math

import numpy as np
import pandas as pd
import pytest

from data import MarketData
from engine import (SHARPE_AUDIT_THRESHOLD, PerformanceAnalyzer, get_bill_rate, calc_drawdowns, calc_equity_curve,
                    calc_financing_charge, calc_max_drawdown, calc_sharpe_ratio)
from conftest import TRADING_DATES, make_frames, make_market

C0 = 10_000_000


class TestRequiredMetrics:
    def test_sharpe_by_hand(self):
        r = pd.Series([0.01, -0.005, 0.002, 0.004])
        expected = math.sqrt(252) * r.mean() / r.std(ddof=1)
        assert calc_sharpe_ratio(r) == pytest.approx(expected)
        assert r.std(ddof=1) != r.std(ddof=0)  # guards ddof choice

    def test_sharpe_undefined(self):
        assert np.isnan(calc_sharpe_ratio(pd.Series([0.01])))
        assert np.isnan(calc_sharpe_ratio(pd.Series([0.0, 0.0, 0.0])))
        assert np.isnan(calc_sharpe_ratio(pd.Series([], dtype=float)))

    def test_drawdown_by_hand(self):
        pnl = pd.Series([-100.0, 50.0, -200.0, 300.0])
        # V = 9,999,900 / 9,999,950 / 9,999,750 / 10,000,050 ; M includes V0 = 10MM
        dd_usd, dd_pct = calc_max_drawdown(pnl, C0)
        assert dd_usd == pytest.approx(250.0)
        assert dd_pct == pytest.approx(250.0 / C0)

    def test_drawdown_includes_v0(self):
        assert calc_max_drawdown(pd.Series([-100.0]), C0)[0] == pytest.approx(100.0)

    def test_drawdown_positive_magnitudes(self):
        dd_usd, dd_pct = calc_drawdowns(pd.Series([10.0, 20.0, -5.0]), C0)
        assert (dd_usd >= 0).all() and (dd_pct >= 0).all()
        assert calc_max_drawdown(pd.Series([], dtype=float), C0) == (0.0, 0.0)

    def test_equity_curve(self):
        assert list(calc_equity_curve(pd.Series([1.0, 2.0]), C0)) == [C0 + 1, C0 + 3]

    def test_required_metric_set(self):
        pnl = pd.Series([1000.0, -500.0, 2000.0])
        m = PerformanceAnalyzer().calc_required_metrics(pnl)
        assert m["annualized_net_pnl"] == pytest.approx(252 * pnl.mean())
        assert m["sharpe"] == pytest.approx(calc_sharpe_ratio(pnl / C0))
        assert m["n_days"] == 3

    def test_risk_free_rate_is_annualized(self):
        r = pd.Series([0.01, -0.005, 0.002, 0.004])
        assert calc_sharpe_ratio(r, 252, rf=0.0252) == pytest.approx(calc_sharpe_ratio(r - 0.0001))
        assert calc_sharpe_ratio(r, 252, rf=0.0252) < calc_sharpe_ratio(r)


class TestNetOfFinancing:
    """Working metric: PnL after charging the T-bill rate on the net $ exposure carried overnight."""

    def daily(self, long_mv, short_mv, pnl):
        idx = pd.bdate_range("2024-01-01", periods=len(pnl))
        return pd.DataFrame({"long_mv": long_mv, "short_mv": short_mv, "pnl": pnl}, index=idx)

    def test_financing_charge_by_hand(self):
        idx = pd.bdate_range("2024-01-01", periods=3)
        net = pd.Series([0.0, 25_200_000.0, 25_200_000.0], index=idx)
        rate = pd.Series(0.05, index=idx)
        charge = calc_financing_charge(net, rate)
        # exposure is charged the day AFTER it is put on: 25.2MM x 5% / 252 = 5,000
        assert list(charge) == pytest.approx([0.0, 0.0, 5000.0])

    def test_long_only_book_loses_the_bill_rate(self):
        n = 50
        rng = np.random.default_rng(1)
        pnl = 60e6 * 0.05 / 252 + rng.normal(0, 500.0, n)  # earns exactly the bill rate plus noise
        d = self.daily(np.full(n, 60e6), np.zeros(n), pnl)
        m = PerformanceAnalyzer().calc_financing_adjusted_metrics(d, pd.Series(0.05, index=d.index))
        assert m["annualized_financing_charge"] == pytest.approx(60e6 * 0.05 * (n - 1) / n)
        assert abs(m["sharpe_net_of_financing"]) < 3 < calc_sharpe_ratio(d["pnl"] / C0)
        assert m["avg_net_exposure"] == pytest.approx(60e6)

    def test_dollar_neutral_book_is_unchanged(self):
        n = 30
        pnl = np.random.default_rng(2).normal(100.0, 1000.0, n)
        d = self.daily(np.full(n, 30e6), np.full(n, -30e6), pnl)
        m = PerformanceAnalyzer().calc_financing_adjusted_metrics(d, pd.Series(0.05, index=d.index))
        assert m["annualized_financing_charge"] == 0.0
        assert m["sharpe_net_of_financing"] == pytest.approx(calc_sharpe_ratio(d["pnl"] / C0))

    def test_audit_flag_above_threshold(self):
        n = 40
        pnl = 2000.0 + np.random.default_rng(3).normal(0, 100.0, n)
        d = self.daily(np.zeros(n), np.zeros(n), pnl)
        pa = PerformanceAnalyzer()
        assert pa.calc_financing_adjusted_metrics(d, pd.Series(0.05, index=d.index))["sharpe_audit_required"]
        d2 = self.daily(np.zeros(n), np.zeros(n), np.random.default_rng(4).normal(0, 100.0, n))
        assert not pa.calc_financing_adjusted_metrics(d2, pd.Series(0.05, index=d2.index))["sharpe_audit_required"]
        assert SHARPE_AUDIT_THRESHOLD == 1.0

    def test_bill_rate_from_market_and_summary(self):
        eod, snap, corp, sym = make_frames()
        eod["yield"] = np.where(eod["symbol"] == "A", 5.0, 9.0)
        eod.loc[(eod["symbol"] == "A") & (eod["date"] == TRADING_DATES[4]), "yield"] = 12602.0  # outlier
        m = MarketData.from_frames(eod, snap, corp, sym)
        rate = get_bill_rate(m, ticker="AAA")
        assert rate.notna().all() and np.allclose(rate, 0.05)  # lagged, outlier dropped, leading gap filled
        assert get_bill_rate(m, ticker="ZZZ") is None
        assert get_bill_rate(make_market(), ticker="AAA") is None  # no yield field
