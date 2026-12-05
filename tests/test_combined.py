"""TeamBook: strategies traded as one book."""
import copy

import pandas as pd
import pytest

from engine import Backtester
from strategies import HedgedCreditBase, TeamBook, VolManagedCredit
from credit_fixtures import FAST, make_credit_market


class Fixed:
    """Constant weights by ticker."""

    def __init__(self, by_ticker: dict[str, float]):
        self.by_ticker = by_ticker

    def calc_target_weights(self, ctx):
        return pd.Series({ctx.get_symbol(t): w for t, w in self.by_ticker.items()})


@pytest.fixture(scope="module")
def credit_market():
    return make_credit_market()


def test_gross_within_target_and_no_breach(credit_market):
    book = TeamBook({
        "vol": VolManagedCredit(**FAST), "base": HedgedCreditBase(**FAST), "fixed": Fixed({"JNK": 1.0}),
    }, band=0.0)
    d = Backtester(credit_market, book).run().daily
    assert d["gmv"].max() <= 57e6 * 1.02 and not d["gmv_breach"].any()


def test_no_lookahead(credit_market):
    def make():
        return TeamBook({"vol": VolManagedCredit(**FAST), "fixed": Fixed({"LQD": 1.0, "IEF": -1.0})}, band=0.0)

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
