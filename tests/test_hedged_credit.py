"""Hedged credit base book: hedge maths, gross limits, rebalance band, and no look-ahead for every variant."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.backtester import Backtester
from src.config import BacktestConfig
from src.context import DecisionContext
from src.research.panels import hedged_return
from src.strategies.hedged_credit import HedgedCreditBase, l1_change, treasury_hedge
from src.strategies.vol_managed import VolManagedCredit
from tests.credit_fixtures import ANCHORS, CREDIT, DURATION, FAST, make_credit_market, simulate_returns

ANCHOR_DUR = pd.Series({"SHY": 2.0, "IEF": 7.0, "TLT": 16.0})
ALL_VARIANTS = [HedgedCreditBase, VolManagedCredit]


@pytest.fixture(scope="module")
def credit_market():
    return make_credit_market()


class TestTreasuryHedge:
    @pytest.mark.parametrize("d", [2.0, 3.5, 7.0, 10.0, 15.9])
    def test_dv01_neutral_inside_anchor_range(self, d):
        h = treasury_hedge(pd.Series({"X": 1_000.0}), pd.Series({"X": d}), ANCHOR_DUR)
        assert (h * ANCHOR_DUR).sum() == pytest.approx(-1_000.0 * d)
        assert (h <= 0).all()

    def test_uses_the_two_bracketing_anchors(self):
        h = treasury_hedge(pd.Series({"X": 1.0}), pd.Series({"X": 4.5}), ANCHOR_DUR)
        assert h["TLT"] == 0 and h["SHY"] < 0 and h["IEF"] < 0
        # D = 4.5 is halfway between 2 and 7, so each anchor takes half of the duration-dollars
        assert h["SHY"] * 2.0 == pytest.approx(h["IEF"] * 7.0)

    @pytest.mark.parametrize("d,anchor", [(0.25, "SHY"), (20.0, "TLT")])
    def test_outside_range_uses_nearest_anchor(self, d, anchor):
        h = treasury_hedge(pd.Series({"X": 1.0}), pd.Series({"X": d}), ANCHOR_DUR)
        assert h[anchor] == pytest.approx(-d / ANCHOR_DUR[anchor])
        assert (h.drop(anchor) == 0).all()

    def test_missing_duration_gets_no_hedge(self):
        h = treasury_hedge(pd.Series({"X": 1.0}), pd.Series({"X": np.nan}), ANCHOR_DUR)
        assert (h == 0).all()

    def test_short_credit_gets_long_hedge(self):
        h = treasury_hedge(pd.Series({"X": -1.0}), pd.Series({"X": 5.0}), ANCHOR_DUR)
        assert (h >= 0).all() and (h * ANCHOR_DUR).sum() == pytest.approx(5.0)


class TestHedgedHistory:
    """The strategy computes hedged returns one new day at a time with src.research.panels.hedged_return
    (whose maths is tested in tests/test_research.py). Day-by-day must equal one pass over the full history."""

    @staticmethod
    def one_pass(market, override):
        tick = market.tickers()
        cols = list(CREDIT) + list(ANCHORS)
        sym = {t: s for s, t in tick.items()}
        ret = market.total_return[[sym[t] for t in cols]].set_axis(cols, axis=1)
        dur = market.eod["duration"][[sym[t] for t in cols]].set_axis(cols, axis=1).copy()
        for t, d in override.items():
            dur[t] = d
        return hedged_return(ret, dur, anchors=ANCHORS)[list(CREDIT)]

    @pytest.mark.parametrize("override", [{}, {"HYG": 0.25}], ids=["data duration", "override"])
    def test_day_by_day_equals_one_pass(self, credit_market, override):
        s = HedgedCreditBase(**{**FAST, "duration_override": override, "lookback": 400})
        hr = None
        for i in range(30, len(credit_market.dates)):
            ctx = DecisionContext(credit_market, i, pd.Series(0.0, index=credit_market.symbols), 1e7, BacktestConfig())
            hr = s.hedged_history(ctx)
        expected = self.one_pass(credit_market, override).iloc[1:-1]  # dates before the last decision date
        pd.testing.assert_frame_equal(hr.iloc[1:], expected.loc[hr.index[1:]], check_names=False, check_freq=False)

    def test_hedge_removes_exactly_the_rates_part(self, credit_market):
        # fixture: every fund returns -duration x dy, credit funds add a credit part. IEF returns -7 x dy, so the
        # credit part is ret - duration x ret_IEF / 7, and the hedged return must equal it exactly.
        sim = simulate_returns()
        s = HedgedCreditBase(**FAST)
        ctx = DecisionContext(credit_market, 120, pd.Series(0.0, index=credit_market.symbols), 1e7, BacktestConfig())
        hr = s.hedged_history(ctx).iloc[1:]
        credit_part = pd.DataFrame({t: sim[t] - DURATION[t] * sim["IEF"] / DURATION["IEF"] for t in CREDIT})
        pd.testing.assert_frame_equal(hr, credit_part.loc[hr.index], check_names=False, check_freq=False, atol=1e-12)


def test_l1_change():
    a = pd.Series({"x": 0.5, "y": -0.5})
    assert l1_change(a, a) == 0
    assert l1_change(a, pd.Series({"x": 0.5})) == pytest.approx(0.5)
    assert l1_change(pd.Series(dtype=float), a) == np.inf


class TestBaseBook:
    @pytest.fixture(scope="class")
    def run(self, credit_market):
        return Backtester(credit_market, HedgedCreditBase(**FAST), BacktestConfig(), record_targets=True).run()

    def test_long_credit_short_treasuries(self, run):
        last = run.positions.iloc[-1]
        assert (last[list(CREDIT)] > 0).all()
        assert (last[list(ANCHORS)] <= 0).all() and last[list(ANCHORS)].sum() < 0

    def test_book_is_rates_hedged(self, run, credit_market):
        q = run.positions.iloc[-1]
        dv01 = credit_market.eod["dv01"].iloc[-1] / 100
        net, gross = float((q * dv01).sum()), float((q.abs() * dv01).sum())
        assert abs(net) < 0.02 * gross

    def test_gross_at_base_fraction_and_never_breaches(self, run):
        d = run.daily
        assert not d["gmv_breach"].any()
        active = d["gmv"].iloc[FAST["risk_window"] + 2:]
        # between rebalances gross drifts with prices, by at most about the 10% band
        assert active.max() <= 0.6 * 57e6 * 1.10
        assert active.min() >= 0.6 * 57e6 * 0.85

    def test_band_holds_small_changes(self, credit_market):
        wide = Backtester(credit_market, HedgedCreditBase(**{**FAST, "band": 10.0})).run()
        tight = Backtester(credit_market, HedgedCreditBase(**{**FAST, "band": 0.0})).run()
        trade_days = lambda r: r.orders.loc[r.orders["filled_quantity"] != 0, "date"].nunique()
        assert trade_days(wide) == 1  # enters once, never rebalances
        assert trade_days(tight) > 50

    def test_warmup_no_trades(self, run):
        assert (run.positions.iloc[: FAST["risk_window"]] == 0).all().all()

    def test_bad_base_gross_rejected(self):
        with pytest.raises(ValueError):
            HedgedCreditBase(base_gross=0.0)


class TestNoLookahead:
    @pytest.mark.parametrize("cls", ALL_VARIANTS, ids=lambda c: c.__name__)
    @pytest.mark.parametrize("k", [60, 110])
    def test_poisoning_day_T_and_future_does_not_change_decisions(self, credit_market, cls, k):
        kwargs = {**FAST, "band": 0.0}
        base = Backtester(credit_market, cls(**kwargs), record_targets=True).run()
        poisoned = copy.deepcopy(credit_market)
        for name, panel in poisoned.eod.items():
            panel.iloc[k:] = 1e9 if name != "volume" else 0.0
        poisoned.total_return.iloc[k:] = 5.0
        for panel in poisoned.snap.values():
            panel.iloc[k + 1:] = 1e9
        bad = Backtester(poisoned, cls(**kwargs), record_targets=True).run()
        pd.testing.assert_frame_equal(base.targets.iloc[: k + 1], bad.targets.iloc[: k + 1])
