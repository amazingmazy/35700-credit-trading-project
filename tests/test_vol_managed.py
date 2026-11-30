"""V2 volatility-managed credit: volatility maths, multiplier, and behaviour in the synthetic stress regime."""
import numpy as np
import pandas as pd
import pytest

from src.backtester import Backtester
from src.strategies.hedged_credit import HedgedCreditBase
from src.strategies.vol_managed import VolManagedCredit, VolTimer, basket_returns, ewma_vol, vol_multiplier
from tests.credit_fixtures import FAST, STRESS_START, make_credit_market


@pytest.fixture(scope="module")
def credit_market():
    return make_credit_market()


class TestHelpers:
    def test_ewma_vol_of_constant_is_zero(self):
        assert ewma_vol(pd.Series(0.001, index=range(50)), 10) == pytest.approx(0.0)

    def test_ewma_vol_scales_with_returns(self):
        r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 200))
        assert ewma_vol(3 * r, 20) == pytest.approx(3 * ewma_vol(r, 20))

    def test_ewma_vol_needs_min_obs(self):
        assert np.isnan(ewma_vol(pd.Series([0.01, -0.01]), 10))

    def test_vol_multiplier(self):
        assert vol_multiplier(0.02, 0.01, cap=5) == pytest.approx(0.5)
        assert vol_multiplier(0.005, 0.01, cap=1.5) == pytest.approx(1.5)  # capped
        assert vol_multiplier(np.nan, 0.01, cap=2) == 1.0
        assert vol_multiplier(0.0, 0.01, cap=2) == 1.0

    def test_basket_returns_drops_incomplete_rows(self):
        hr = pd.DataFrame({"a": [0.01, np.nan, 0.03], "b": [0.02, 0.02, 0.01]})
        b = basket_returns(hr, pd.Series({"a": 0.5, "b": 0.5}))
        assert list(b.index) == [0, 2] and b.iloc[0] == pytest.approx(0.015)


W = pd.Series({"a": 1.0})
T = pd.Timestamp("2024-06-03")  # decision date; the timers key their history by the returns' own index


class TestVolTimer:
    def test_without_seeding_waits_for_reference(self):
        timer = VolTimer(halflife=5, ref_min_obs=3, seed_from_history=False)
        hr = pd.DataFrame({"a": np.random.default_rng(1).normal(0, 0.01, 40)})
        out = [timer.multiplier(T, hr.iloc[:n], W) for n in range(30, 34)]
        assert out[:3] == [1.0, 1.0, 1.0] and len(timer.history) == 4

    def test_seeding_gives_a_reference_on_the_first_call(self):
        rng = np.random.default_rng(4)
        r = np.r_[rng.normal(0, 0.002, 60), rng.normal(0, 0.02, 10)]  # calm, then a spike
        hr = pd.DataFrame({"a": r})
        assert VolTimer(halflife=10, ref_min_obs=20).multiplier(T, hr, W) < 0.5
        assert VolTimer(halflife=10, ref_min_obs=20, seed_from_history=False).multiplier(T, hr, W) == 1.0

    def test_seeded_values_use_only_returns_up_to_their_date(self):
        hr = pd.DataFrame({"a": np.random.default_rng(5).normal(0, 0.01, 50)})
        timer = VolTimer(halflife=10, ref_min_obs=1)
        timer.multiplier(T, hr, W)
        for end in (15, 30, 48):
            assert timer.history[end] == pytest.approx(ewma_vol(hr["a"].iloc[: end + 1], 10))

    def test_multiplier_is_reference_over_current(self):
        hr = pd.DataFrame({"a": np.random.default_rng(2).normal(0, 0.01, 200)})
        timer = VolTimer(halflife=10, ref_min_obs=5, seed_from_history=False)
        timer.history = {k: 0.004 for k in range(-50, 0)}  # earlier dates: reference median 0.004
        expected = min(timer.cap, 0.004 / ewma_vol(hr["a"], 10))
        assert timer.multiplier(T, hr, W) == pytest.approx(expected)

    def test_reference_uses_only_earlier_dates(self):
        hr = pd.DataFrame({"a": np.random.default_rng(3).normal(0, 0.01, 60)})  # last return date = 59
        timer = VolTimer(ref_min_obs=1, seed_from_history=False)
        timer.history = {59: 99.0, 100: 99.0}  # dated on or after the latest return: must be ignored
        assert timer.multiplier(T, hr, W) == 1.0


class TestStrategy:
    def test_never_reached_reference_equals_base_book(self, credit_market):
        base = Backtester(credit_market, HedgedCreditBase(**FAST), record_targets=True).run()
        vm = Backtester(credit_market, VolManagedCredit(ref_min_obs=10_000, **FAST), record_targets=True).run()
        pd.testing.assert_frame_equal(base.targets, vm.targets)

    def test_cuts_gross_in_stress(self, credit_market):
        r = Backtester(credit_market, VolManagedCredit(**{**FAST, "band": 0.0})).run()
        g = r.daily["gmv"]
        calm = g.iloc[STRESS_START - 30:STRESS_START].mean()
        stress = g.iloc[STRESS_START + 20:].mean()
        assert stress < 0.6 * calm

    def test_gross_capped_at_target(self, credit_market):
        r = Backtester(credit_market, VolManagedCredit(**{**FAST, "band": 0.0})).run()
        assert r.daily["gmv"].max() <= 57e6 * 1.01 and not r.daily["gmv_breach"].any()
