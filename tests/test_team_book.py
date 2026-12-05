"""TeamBook: equal-gross sizing, net scaling, and causality of the four precomputed books."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data import DataLoader, MarketData
from engine import Backtester, get_bill_rate
from signals import create_panels, calibrate_hazard_curve_panel, get_tickers_in_bucket
from strategies import TeamBook, create_precomputed_strategy_weights
from credit_fixtures import make_credit_market
from test_lookahead import poison_raw

REAL_DATA = Path(__file__).resolve().parents[1] / "data"


class Fixed:
    def __init__(self, by_ticker):
        self.by_ticker = by_ticker

    def calc_target_weights(self, ctx):
        return pd.Series({ctx.get_symbol(t): w for t, w in self.by_ticker.items()})


@pytest.fixture(scope="module")
def credit_market():
    return make_credit_market()


def run(market, **kw):
    book = TeamBook(**kw)
    Backtester(market, book).run()
    return book, book.get_diagnostics_df()


def books(market):
    """The four precomputed books, with the IG hazard edges fitted as in calibrate_ig_hazard_edges."""
    p = create_panels(market)
    edges, _ = calibrate_hazard_curve_panel(p, get_tickers_in_bucket(p.tickers, "IG"), get_bill_rate(market), lam=3.0)
    return create_precomputed_strategy_weights(market, p, edges)


def test_equal_gross_across_strategies(credit_market):
    # gross 1.0 vs 0.25 natively, no shared legs: after sizing both strategies hold the same gross
    a, b = Fixed({"HYG": 0.5, "SHY": -0.5}), Fixed({"LQD": 0.25})
    book, dg = run(credit_market, strategies={"a": a, "b": b}, net_target=40e6, band=0.0)
    late = dg.iloc[30:]
    assert np.allclose(late["gross_a"], late["gross_b"], rtol=1e-9)


def test_net_scaling_hits_target_after_netting(credit_market):
    # the two strategies share HYG with opposite signs, so netting frees gross; scaling puts it back
    a, b = Fixed({"HYG": 0.5, "SHY": -0.5}), Fixed({"HYG": -0.5, "LQD": 0.5})
    book, dg = run(credit_market, strategies={"a": a, "b": b}, net_target=40e6, band=0.0)
    late = dg.iloc[30:]
    assert late["gross_net"].iloc[-1] == pytest.approx(40e6, rel=1e-6)
    assert (late["gross_pre_net"] > late["gross_net"] + 1e6).all()


def test_scale_is_capped(credit_market):
    a, b = Fixed({"HYG": 0.5, "SHY": -0.5}), Fixed({"HYG": -0.5, "SHY": 0.5})   # nets to nothing
    _, dg = run(credit_market, strategies={"a": a, "b": b}, net_target=40e6, max_scale=2.0, band=0.0)
    assert dg["scale"].max() <= 2.0 + 1e-12


def test_strategy_gets_weight_only_after_it_has_traded(credit_market):
    class Late(Fixed):
        def calc_target_weights(self, ctx):
            return super().calc_target_weights(ctx) if ctx.n_history >= 50 else pd.Series(dtype=float)

    a, b = Fixed({"HYG": 0.5, "SHY": -0.5}), Late({"LQD": 0.5})
    _, dg = run(credit_market, strategies={"a": a, "b": b}, net_target=40e6, band=0.0, min_live_days=20)
    first_b = dg.index[dg["gross_b"] > 0][0]
    assert dg.index.get_loc(first_b) == 50 + 20       # seasoned: 20 days of positions before it gets gross
    _, dg1 = run(credit_market, strategies={"a": Fixed({"HYG": 0.5, "SHY": -0.5}), "b": Late({"LQD": 0.5})},
                 net_target=40e6, band=0.0, min_live_days=1)
    assert dg1.index.get_loc(dg1.index[dg1["gross_b"] > 0][0]) == 51   # unseasoned: from the next day


@pytest.mark.slow
@pytest.mark.skipif(not (REAL_DATA / "etf_data_eod.parquet").exists(), reason="supplied data not present")
@pytest.mark.parametrize("day", ["2020-03-16", "2022-06-13", "2025-04-07"])
def test_precomputed_strategies_no_lookahead(day):
    """Weights dated <= T are identical when day-T EOD values are scrambled and everything after T is removed."""
    r = DataLoader(REAL_DATA).read_raw()
    eod, snap, corp, sym = r["eod"], r["snap"], r["corp_actions"], r["symbology"]
    T = pd.Timestamp(day)
    full = MarketData.from_frames(eod, snap, corp, sym)
    cut = MarketData.from_frames(*poison_raw(eod, snap, corp, T), sym, universe_rule="none")
    cut.quality = full.quality
    a, b = books(full), books(cut)
    for k in a:
        cols = a[k].columns.intersection(b[k].columns)
        pd.testing.assert_frame_equal(a[k].loc[:T, cols], b[k].loc[:T, cols], check_freq=False)
        assert a[k].loc[:T].abs().sum().sum() > 0
