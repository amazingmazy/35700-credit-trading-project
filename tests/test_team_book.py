"""TeamBook: equal-gross sizing, net scaling, and causality of Michael's precomputed books."""
import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtester import Backtester
from src.data_loader import DataLoader, MarketData
from src.strategies import team_book
from src.strategies.base import WeightStrategy
from src.strategies.team_book import TeamBook, michael_books
from tests.credit_fixtures import make_credit_market
from tests.test_lookahead import poison_raw

REAL_DATA = Path(__file__).resolve().parents[1] / "data"


class Fixed(WeightStrategy):
    def __init__(self, by_ticker):
        self.by_ticker = by_ticker

    def target_weights(self, ctx):
        return pd.Series({ctx.symbol_for(t): w for t, w in self.by_ticker.items()})


@pytest.fixture(scope="module")
def credit_market():
    return make_credit_market()


def run(market, **kw):
    book = TeamBook(**kw)
    Backtester(market, book, record_orders=False).run()
    return book, book.diagnostics_frame()


def test_equal_gross_across_sleeves(credit_market):
    # gross 1.0 vs 0.25 natively, no shared legs: after sizing both sleeves hold the same gross
    a, b = Fixed({"HYG": 0.5, "SHY": -0.5}), Fixed({"LQD": 0.25})
    book, dg = run(credit_market, sleeve_objects={"a": a, "b": b}, net_target=40e6, band=0.0)
    late = dg.iloc[30:]
    assert np.allclose(late["gross_a"], late["gross_b"], rtol=1e-9)


def test_net_scaling_hits_target_after_netting(credit_market):
    # the two sleeves share HYG with opposite signs, so netting frees gross; scaling puts it back
    a, b = Fixed({"HYG": 0.5, "SHY": -0.5}), Fixed({"HYG": -0.5, "LQD": 0.5})
    book, dg = run(credit_market, sleeve_objects={"a": a, "b": b}, net_target=40e6, band=0.0)
    late = dg.iloc[30:]
    assert late["gross_net"].iloc[-1] == pytest.approx(40e6, rel=1e-6)
    assert (late["gross_pre_net"] > late["gross_net"] + 1e6).all()


def test_scale_is_capped(credit_market):
    a, b = Fixed({"HYG": 0.5, "SHY": -0.5}), Fixed({"HYG": -0.5, "SHY": 0.5})   # nets to nothing
    _, dg = run(credit_market, sleeve_objects={"a": a, "b": b}, net_target=40e6, max_scale=2.0, band=0.0)
    assert dg["scale"].max() <= 2.0 + 1e-12


def test_sleeve_gets_weight_only_after_it_has_traded(credit_market):
    class Late(Fixed):
        def target_weights(self, ctx):
            return super().target_weights(ctx) if ctx.n_history >= 50 else pd.Series(dtype=float)

    a, b = Fixed({"HYG": 0.5, "SHY": -0.5}), Late({"LQD": 0.5})
    _, dg = run(credit_market, sleeve_objects={"a": a, "b": b}, net_target=40e6, band=0.0, min_live_days=20)
    first_b = dg.index[dg["gross_b"] > 0][0]
    assert dg.index.get_loc(first_b) == 50 + 20       # seasoned: 20 days of positions before it gets gross
    _, dg1 = run(credit_market, sleeve_objects={"a": Fixed({"HYG": 0.5, "SHY": -0.5}), "b": Late({"LQD": 0.5})},
                 net_target=40e6, band=0.0, min_live_days=1)
    assert dg1.index.get_loc(dg1.index[dg1["gross_b"] > 0][0]) == 51   # unseasoned: from the next day


def test_no_net_scaling_keeps_scale_one(credit_market):
    a, b = Fixed({"HYG": 0.5, "SHY": -0.5}), Fixed({"HYG": -0.5, "LQD": 0.5})
    _, dg = run(credit_market, sleeve_objects={"a": a, "b": b}, net_target=None, band=0.0)
    assert (dg["scale"] == 1.0).all()


def test_needs_market_for_michael_books():
    with pytest.raises(ValueError):
        TeamBook()


def test_no_private_context_access():
    tree = ast.parse(inspect.getsource(team_book))
    private = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
               and n.value.id == "ctx" and n.attr.startswith("_")]
    assert private == []


@pytest.mark.slow
@pytest.mark.skipif(not (REAL_DATA / "etf_data_eod.parquet").exists(), reason="supplied data not present")
@pytest.mark.parametrize("day", ["2020-03-16", "2022-06-13", "2025-04-07"])
def test_michael_books_no_lookahead(day):
    """Weights dated <= T are identical when day-T EOD values are scrambled and everything after T is removed."""
    r = DataLoader(REAL_DATA).read_raw()
    eod, snap, corp, sym = r["eod"], r["snap"], r["corp_actions"], r["symbology"]
    T = pd.Timestamp(day)
    full = MarketData.from_frames(eod, snap, corp, sym)
    cut = MarketData.from_frames(*poison_raw(eod, snap, corp, T), sym, universe_rule="none")
    cut.quality = full.quality
    a, b = michael_books(full), michael_books(cut)
    for k in a:
        cols = a[k].columns.intersection(b[k].columns)
        pd.testing.assert_frame_equal(a[k].loc[:T, cols], b[k].loc[:T, cols], check_freq=False)
        assert a[k].loc[:T].abs().sum().sum() > 0
