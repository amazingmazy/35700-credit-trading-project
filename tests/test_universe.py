"""Trading-universe screen (src/universe.py): each filter excludes the ETF it should, and main uses it."""
from __future__ import annotations

import numpy as np

from src.data_loader import MarketData
from src.universe import blocked_symbols, screen, trading_universe
from tests.conftest import ALL_DATES, make_frames


def market_with(problem: str) -> MarketData:
    eod, snap, corp, sym = make_frames(volume={"C": 1.0} if problem == "illiquid" else 1_000_000.0)
    if problem == "analytics":
        eod.loc[(eod.symbol == "B") & eod.date.isin(ALL_DATES[2:5]), "dv01"] = np.nan
    if problem == "data_stop":
        snap = snap[~((snap.symbol == "A") & snap.date.isin(ALL_DATES[-6:]))]
    if problem == "price_gap":
        eod.loc[(eod.symbol == "B") & (eod.date == ALL_DATES[4]), "close"] = np.nan
    return MarketData.from_frames(eod, snap, corp, sym)


def reasons(m):
    s = screen(m)
    return dict(zip(s["ticker"], s["excluded_by"]))


def test_clean_market_all_tradable():
    m = market_with("none")
    assert list(trading_universe(m)) == list(m.symbols) and blocked_symbols(m) == frozenset()


def test_illiquid_excluded():
    assert reasons(market_with("illiquid")) == {"AAA": "", "BBB": "", "CCC": "liquid"}


def test_missing_analytics_excluded():
    assert reasons(market_with("analytics"))["BBB"] == "analytics_complete"


def test_data_stop_excluded():
    assert reasons(market_with("data_stop"))["AAA"] == "data_to_end"


def test_missing_close_excluded():
    assert reasons(market_with("price_gap"))["BBB"] == "price_data_complete"
