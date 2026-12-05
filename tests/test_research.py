"""Signal library: buckets, panels and rates hedge, trailing z-score, spread curve, and signal timing."""
import math

import numpy as np
import pandas as pd
import pytest

import signals
from signals import (BUCKET_OF, HEDGE_ANCHORS, Panels, calc_hedged_return, calc_rates_return, create_panels,
                     get_buckets, get_tickers_in_bucket)
from conftest import ALL_DATES, TRADING_DATES, base_prices, make_market

DUR = dict(SHY=1.9, IEI=4.4, IEF=7.5, TLH=13.0, TLT=17.0, LQD=8.5, VCIT=6.2, VCSH=2.7, VCLT=13.0, IGIB=6.1,
           IGSB=2.8, SPIB=4.2, USIG=6.9, HYG=3.4, JNK=3.5, USHY=3.6, SJNK=2.4, BKLN=3.6)
TICKERS = list(DUR)
CREDIT_BETA = dict(LQD=1.0, VCIT=0.8, VCSH=0.3, VCLT=1.4, IGIB=0.8, IGSB=0.3, SPIB=0.5, USIG=0.9,
                   HYG=1.0, JNK=1.05, USHY=1.0, SJNK=0.7, BKLN=0.5)


def make_panels(n=260, seed=0) -> Panels:
    """Synthetic panels: one parallel rates factor, one credit factor, idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    dy, cs = rng.normal(0, 5e-4, n), rng.normal(0, 1e-3, n)
    frame = lambda f: pd.DataFrame({t: f(t) for t in TICKERS}, index=idx)
    ret = frame(lambda t: -DUR[t] * dy + CREDIT_BETA.get(t, 0.0) * cs
                + (rng.normal(0, 2e-4, n) if t in CREDIT_BETA else 0.0))
    duration = frame(lambda t: np.full(n, DUR[t]))
    ttm = duration * 1.2
    level = 120.0 - 40.0 * (1 - np.exp(-ttm)) / ttm  # spread curve rising with maturity
    gspread = level + frame(lambda t: rng.normal(0, 3.0, n))
    gspread[[t for t in TICKERS if t not in CREDIT_BETA]] = 0.0  # Treasuries carry no spread
    return Panels(
        tickers=TICKERS, bucket=get_buckets(TICKERS), close=100.0 * (1.0 + ret).cumprod(),
        volume=frame(lambda t: np.full(n, 1e6)),
        analytics={"duration": duration, "avgttm": ttm, "gspread": gspread},
    )


def poison_after(p: Panels, k: int) -> Panels:
    """Corrupt everything a day-k decision may not see: EOD rows >= k."""
    q = make_panels()
    for panel in (q.close, q.volume, *q.analytics.values()):
        panel.iloc[k:] = 7.7
    return q


class TestUniverse:
    def test_buckets(self):
        assert BUCKET_OF["HYG"] == "HY" and BUCKET_OF["LQD"] == "IG" and BUCKET_OF["BKLN"] == "Loan"
        assert BUCKET_OF["EUHY"] == "HY-Global" and BUCKET_OF["TLT"] == "UST"
        assert get_buckets(["HYG", "ZZZ"]).tolist() == ["HY", "Other"]
        assert get_tickers_in_bucket(["TLT", "HYG", "LQD", "ZZZ"], "IG", "HY") == ["HYG", "LQD"]
        assert set(HEDGE_ANCHORS) <= {t for t, b in BUCKET_OF.items() if b == "UST"}

    def test_no_ticker_in_two_buckets(self):
        assert len(BUCKET_OF) == 30 + 40 + 4 + 23 + 4 + 2 + 3


class TestPanels:
    def test_build_from_market(self, market):
        p = create_panels(market)
        assert p.tickers == ["AAA", "BBB", "CCC"] and list(p.close.columns) == p.tickers
        assert set(p.analytics) == {"duration", "dv01", "spread"} and p.get_analytic("duration").iloc[0, 0] == 5.0

    def test_clean_only_drops_excluded(self):
        prices = base_prices()
        prices["B"][list(ALL_DATES).index(TRADING_DATES[5]):] = 25.0  # unrecorded split
        m = make_market(prices=prices)
        assert create_panels(m).tickers == ["AAA", "CCC"]

    def test_rates_hedge_removes_a_parallel_move(self):
        idx = pd.bdate_range("2024-01-01", periods=6)
        dy = np.array([0.0, 1e-3, -2e-3, 5e-4, 0.0, 1e-3])
        dur = pd.DataFrame({"S": 2.0, "L": 10.0, "MID": 6.0, "XL": 20.0}, index=idx)
        ret = pd.DataFrame({c: -dur[c].to_numpy() * dy for c in dur}, index=idx)
        rr = calc_rates_return(ret, dur, anchors=("S", "L"))
        assert rr.iloc[0].isna().all()  # the duration is lagged one row
        np.testing.assert_allclose(rr["MID"].iloc[1:], ret["MID"].iloc[1:], atol=1e-15)
        # flat beyond the anchors
        np.testing.assert_allclose(rr["XL"].iloc[1:], 20.0 * (ret["L"].iloc[1:] / 10.0), atol=1e-15)
        np.testing.assert_allclose(calc_hedged_return(ret, dur, anchors=("S", "L")).iloc[1:], 0.0, atol=1e-15)

    def test_hedge_skips_days_with_a_missing_anchor(self):
        p = make_panels(30)
        ret = p.close.pct_change()
        ret.loc[ret.index[10], "IEF"] = np.nan
        assert calc_hedged_return(ret, p.get_analytic("duration")).loc[ret.index[10]].isna().all()
        hedged = calc_hedged_return(ret, p.get_analytic("duration"))
        assert hedged[list(HEDGE_ANCHORS)].iloc[11:].abs().max().max() < 1e-12


class TestStats:
    def test_trailing_z_excludes_the_current_row(self):
        x = pd.Series(np.arange(50, dtype=float))
        z = signals.calc_trailing_zscore(x, window=10, min_periods=5)
        assert z.iloc[:5].isna().all()
        assert z.iloc[20] == pytest.approx((20 - np.arange(10, 20).mean()) / np.arange(10, 20).std(ddof=1))
        assert signals.calc_trailing_zscore(pd.Series(np.ones(30)), 10, 5).isna().all()  # zero variance


class TestHazard:
    def test_loadings(self):
        X = signals.calc_nelson_siegel_loadings(np.array([0.5, 5.0, 30.0]), lam=2.0)
        assert X.shape == (3, 3) and np.allclose(X[:, 0], 1.0)
        assert X[0, 1] > X[1, 1] > X[2, 1] > 0  # the slope loading decays with maturity
        assert signals.calc_nelson_siegel_loadings(np.array([1.0]), 2.0, n_terms=2).shape == (1, 2)
        with pytest.raises(ValueError):
            signals.calc_nelson_siegel_loadings(np.array([1.0]), 2.0, n_terms=4)

    def setup_method(self):
        idx = pd.bdate_range("2024-01-01", periods=5)
        ttm = np.tile([1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0], (5, 1))
        self.ttm = pd.DataFrame(ttm, index=idx, columns=list("abcdefgh"))
        self.theta = np.array([150.0, -60.0, 20.0])
        loadings = signals.calc_nelson_siegel_loadings(self.ttm.iloc[0].to_numpy(), 2.0)
        self.spread = pd.DataFrame(loadings @ self.theta, index=self.ttm.columns).T
        self.spread = pd.concat([self.spread] * 5).set_axis(idx)

    def test_fit_recovers_an_exact_curve_and_isolates_a_bump(self):
        fit = signals.calibrate_curve_panel(self.spread, self.ttm, lam=2.0)
        np.testing.assert_allclose(fit.theta.iloc[0], self.theta, rtol=1e-8)
        assert fit.edges.abs().max().max() < 1e-8 and fit.rmse.max() < 1e-8
        bumped = self.spread.copy()
        bumped.loc[bumped.index[2], "d"] += 30.0
        e = signals.calibrate_curve_panel(bumped, self.ttm, lam=2.0).edges.loc[bumped.index[2]]
        assert e["d"] > 15 and e["d"] == e.max() and abs(e.sum()) < 30

    def test_skips_thin_cross_sections_and_respects_weights(self):
        thin = self.spread.copy()
        thin.iloc[1, :4] = np.nan  # only 4 names left, fewer than n_terms + 3
        fit = signals.calibrate_curve_panel(thin, self.ttm, lam=2.0)
        assert fit.edges.iloc[1].isna().all() and np.isnan(fit.rmse.iloc[1]) and fit.edges.iloc[0].notna().all()
        bumped = self.spread.copy()
        bumped["d"] += 30.0
        w = pd.DataFrame(1.0, index=bumped.index, columns=bumped.columns)
        w["d"] = 1e-9  # a name with no weight does not pull the curve
        edges = signals.calibrate_curve_panel(bumped, self.ttm, w, lam=2.0).edges
        assert edges["d"].iloc[0] == pytest.approx(30.0, abs=1e-4)

    def test_slope_matches_a_finite_difference(self):
        fit = signals.calibrate_curve_panel(self.spread, self.ttm, lam=2.0)
        s = fit.calc_slope(self.ttm, step=0.25)
        curve = lambda t: signals.calc_nelson_siegel_loadings(np.array([t]), 2.0) @ self.theta
        assert s["d"].iloc[0] == pytest.approx(float((curve(5.0) - curve(4.75))[0] / 0.25))
        short = self.ttm.copy()
        short["a"] = 0.2  # shorter than the step
        assert signals.calibrate_curve_panel(self.spread, self.ttm, lam=2.0).calc_slope(short)["a"].isna().all()

    def test_credit_triangle(self):
        assert signals.calc_implied_hazard(300.0, 0.4) == pytest.approx(500.0)
        with pytest.raises(ValueError):
            signals.calc_implied_hazard(100.0, 1.0)
        gap = signals.calc_log_hazard_gap(pd.Series([300.0, -5.0]), pd.Series([300.0, 300.0]), 0.8, 0.4)
        assert gap.iloc[0] == pytest.approx(math.log(3.0)) and np.isnan(gap.iloc[1])


class TestSignalTiming:
    """Every signal dated T must be unchanged when data a day-T decision cannot see is corrupted."""

    K = 200

    def check(self, fn):
        base = fn(make_panels())
        bad = fn(poison_after(make_panels(), self.K))
        pd.testing.assert_frame_equal(base.iloc[: self.K + 1], bad.iloc[: self.K + 1])
        assert base.iloc[self.K - 20: self.K + 1].notna().any().any()  # the signal is populated near T
        assert not base.iloc[self.K + 1:].equals(bad.iloc[self.K + 1:])  # and the corruption does bite later
        return base

    def test_rolldown(self):
        ig = get_tickers_in_bucket(TICKERS, "IG")

        def rd(p):
            fit = signals.calibrate_spread_curve(p, ig)
            return signals.calc_rolldown_pct(fit, p.get_analytic("avgttm")[ig], p.get_analytic("duration")[ig]).shift(1)

        out = self.check(rd)
        # the synthetic spread curve slopes up, most steeply at the short end
        assert (out[["VCSH", "IGSB", "SPIB"]].iloc[100:].mean() > 0).all()


class TestSignalValues:
    def test_liquidity_weights(self):
        p = make_panels()
        w = signals.calc_liquidity_weights(p, ["VCSH", "VCLT"]).iloc[-1]
        assert w["VCSH"] > w["VCLT"] > 0  # same volume, shorter duration gets more weight
