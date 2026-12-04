"""CombinedBook: sleeves traded as one book."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.backtester import Backtester
from src.strategies.base import Strategy, WeightStrategy
from src.strategies.combined import CombinedBook, SharesSleeve
from src.strategies.hedged_credit import HedgedCreditBase
from src.strategies.vol_managed import VolManagedCredit
from tests.credit_fixtures import FAST, make_credit_market


class Fixed(WeightStrategy):
    """Constant weights by ticker."""

    def __init__(self, by_ticker: dict[str, float]):
        self.by_ticker = by_ticker

    def target_weights(self, ctx):
        return pd.Series({ctx.symbol_for(t): w for t, w in self.by_ticker.items()})


@pytest.fixture(scope="module")
def credit_market():
    return make_credit_market()


def test_book_is_share_weighted_sum_and_nets_shared_legs(credit_market):
    a, b = Fixed({"HYG": 0.5, "SHY": -0.5}), Fixed({"HYG": -0.25, "LQD": 0.75})
    book = CombinedBook({"a": (a, 0.5), "b": (b, 0.5)}, band=0.0)
    r = Backtester(credit_market, book, record_targets=True).run()
    sw = book.last_sleeve_weights
    assert sw.loc["HYG", "a"] == pytest.approx(0.25) and sw.loc["HYG", "b"] == pytest.approx(-0.125)
    last = r.targets.iloc[-1]
    price = credit_market.snap["price"].iloc[-1]
    w = last * price / 57e6
    assert w["HYG"] == pytest.approx(0.125, abs=1e-4)  # 0.25 - 0.125: netted before trading
    assert w["LQD"] == pytest.approx(0.375, abs=1e-4) and w["SHY"] == pytest.approx(-0.25, abs=1e-4)


def test_single_sleeve_at_full_share_reproduces_the_strategy(credit_market):
    alone = Backtester(credit_market, HedgedCreditBase(**FAST), record_targets=True).run()
    combo = Backtester(credit_market, CombinedBook({"base": (HedgedCreditBase(**FAST), 1.0)}), record_targets=True).run()
    pd.testing.assert_frame_equal(alone.targets, combo.targets)


def test_gross_within_target_and_no_breach(credit_market):
    book = CombinedBook({
        "vol": (VolManagedCredit(**FAST), 0.5), "base": (HedgedCreditBase(**FAST), 0.25),
        "fixed": (Fixed({"JNK": 1.0}), 0.25),
    }, band=0.0)
    d = Backtester(credit_market, book).run().daily
    assert d["gmv"].max() <= 57e6 * 1.02 and not d["gmv_breach"].any()


@pytest.mark.parametrize("sleeves,err", [
    ({}, ValueError),
    ({"a": (Fixed({"HYG": 1.0}), 0.7), "b": (Fixed({"LQD": 1.0}), 0.4)}, ValueError),  # shares > 1
    ({"a": (Fixed({"HYG": 1.0}), -0.1)}, ValueError),
    ({"a": (object(), 0.5)}, TypeError),
])
def test_invalid_sleeves_rejected(sleeves, err):
    with pytest.raises(err):
        CombinedBook(sleeves)


def test_shares_above_one_need_explicit_limit_and_stay_within_gross_target(credit_market):
    sleeves = {"a": (Fixed({"HYG": 0.6, "SHY": -0.4}), 1.0), "b": (Fixed({"JNK": 0.6, "IEF": -0.4}), 1.0)}
    with pytest.raises(ValueError):
        CombinedBook(sleeves)  # shares sum to 2 > default limit of 1
    d = Backtester(credit_market, CombinedBook(sleeves, band=0.0, max_total_share=2.0)).run().daily
    # target gross is 2x the gross target; the risk check scales the whole book down to it
    assert d["gmv"].max() <= 57e6 * 1.02 and d["gmv"].iloc[5:].min() >= 57e6 * 0.95
    assert not d["gmv_breach"].any()


class SharesTargets(Strategy):
    """Share targets with an explicit hold (NaN) on odd days for HYG."""

    def __init__(self):
        self.calls = 0

    def generate_targets(self, ctx):
        self.calls += 1
        hyg, lqd = ctx.symbol_for("HYG"), ctx.symbol_for("LQD")
        return pd.Series({hyg: np.nan if self.calls % 2 == 0 else 1000.0 * self.calls, lqd: 500.0})


def test_shares_sleeve_reproduces_share_strategy(credit_market):
    alone = Backtester(credit_market, HedgedCreditBase(**FAST), record_targets=True).run()
    wrapped = CombinedBook({"base": (SharesSleeve(HedgedCreditBase(**{**FAST, "band": 0.0})), 1.0)})
    combo = Backtester(credit_market, wrapped, record_targets=True).run()
    pd.testing.assert_frame_equal(alone.targets, combo.targets, atol=1e-6)


def test_shares_sleeve_hold_keeps_its_own_previous_target(credit_market):
    sleeve = SharesSleeve(SharesTargets())
    book = CombinedBook({"s": (sleeve, 0.5)}, band=0.0)
    r = Backtester(credit_market, book, record_targets=True).run()
    hyg, lqd = credit_market.symbol_for("HYG"), credit_market.symbol_for("LQD")
    # call 1 -> 1000 HYG, call 2 -> NaN (hold 1000), call 3 -> 3000; the book holds half of each
    assert r.targets[hyg].iloc[:3].round(6).tolist() == [500.0, 500.0, 1500.0]
    assert np.allclose(r.targets[lqd], 250.0)
    assert np.allclose(r.targets.drop(columns=[hyg, lqd]), 0.0)  # omitted symbols are flat


def test_no_lookahead(credit_market):
    def make():
        return CombinedBook({"vol": (VolManagedCredit(**FAST), 0.5), "fixed": (Fixed({"LQD": 1.0, "IEF": -1.0}), 0.25)}, band=0.0)

    k = 90
    base = Backtester(credit_market, make(), record_targets=True).run()
    poisoned = copy.deepcopy(credit_market)
    for name, panel in poisoned.eod.items():
        panel.iloc[k:] = 1e9 if name != "volume" else 0.0
    poisoned.total_return.iloc[k:] = 5.0
    for panel in poisoned.snap.values():
        panel.iloc[k + 1:] = 1e9
    bad = Backtester(poisoned, make(), record_targets=True).run()
    pd.testing.assert_frame_equal(base.targets.iloc[: k + 1], bad.targets.iloc[: k + 1])
