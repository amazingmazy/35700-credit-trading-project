"""Trading-universe screen (universe_rule="screened", src/data_quality.py): each check excludes the ETF it should,
the excluded ETFs are never held, and the corporate-action rule is unchanged underneath."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data_quality as dq
from src.backtester import Backtester
from src.config import BacktestConfig
from src.context import DecisionContext
from src.data_loader import DataLoader, MarketData
from tests.conftest import ALL_DATES, FixedTargets, make_frames


def market(problem: str = "none", rule: str = "screened") -> MarketData:
    eod, snap, corp, sym = make_frames(volume={"C": 1_000.0} if problem == "illiquid" else 1_000_000.0)
    if problem == "analytics":
        eod.loc[(eod.symbol == "B") & eod.date.isin(ALL_DATES[2:5]), "dv01"] = np.nan
    if problem == "data_stop":
        snap = snap[~((snap.symbol == "A") & snap.date.isin(ALL_DATES[-6:]))]
    if problem == "price_gap":
        eod.loc[(eod.symbol == "B") & (eod.date == ALL_DATES[4]), "close"] = np.nan
    if problem == "split":
        eod.loc[(eod.symbol == "B") & (eod.date >= ALL_DATES[7]), "close"] *= 2.0
        snap.loc[(snap.symbol == "B") & (snap.date >= ALL_DATES[7]), ["last", "bid", "ask"]] *= 2.0
    return MarketData.from_frames(eod, snap, corp, sym, universe_rule=rule)


def first_failed(m: MarketData) -> dict:
    return dict(zip(m.quality.screen.index, m.quality.screen["excluded_by"]))


class TestChecks:
    def test_clean_market_all_tradable(self):
        m = market()
        assert list(m.quality.excluded) == [] and m.quality.screen["tradable"].all()

    def test_illiquid(self):
        assert first_failed(market("illiquid")) == {"A": "", "B": "", "C": "liquid"}

    def test_missing_analytics(self):
        assert first_failed(market("analytics"))["B"] == "analytics_complete"

    def test_data_stops_before_end(self):
        assert first_failed(market("data_stop"))["A"] == "data_to_end"

    def test_missing_close(self):
        assert first_failed(market("price_gap"))["B"] == "price_data_complete"

    def test_unrecorded_split_still_excluded_first(self):
        m = market("split")
        assert first_failed(m)["B"] == "complete_corp_actions"
        assert list(m.quality.excluded_corp_actions) == ["B"]


class TestRules:
    def test_corp_actions_rule_ignores_the_screen(self):
        m = market("illiquid", rule="corp_actions")
        assert list(m.quality.excluded) == [] and m.quality.screen is None

    def test_none_rule_excludes_nothing_but_reports(self):
        m = market("split", rule="none")
        assert list(m.quality.excluded) == [] and list(m.quality.excluded_corp_actions) == ["B"]

    def test_unknown_rule_rejected(self):
        with pytest.raises(ValueError):
            market(rule="bogus")

    def test_summary_counts(self):
        s = market("illiquid").quality.summary()
        assert s["universe_rule"] == "screened" and s["n_clean"] == 2
        assert s["excluded_by_check"] == {"tradable": 2, "liquid": 1}

    def test_dataloader_defaults_to_screened(self, tmp_path):
        eod, snap, corp, sym = make_frames(volume={"C": 1_000.0})
        eod.to_parquet(tmp_path / "etf_data_eod.parquet")
        snap.to_parquet(tmp_path / "etf_data_3pm.parquet")
        corp.to_parquet(tmp_path / "etf_dividends_splits.parquet")
        sym.to_parquet(tmp_path / "etf_symbology.parquet")
        assert list(DataLoader(tmp_path).load().quality.excluded) == ["C"]
        assert list(DataLoader(tmp_path).load(universe_rule="corp_actions").quality.excluded) == []


class TestEngine:
    def test_screened_out_etf_not_in_universe_and_never_held(self):
        m = market("illiquid")
        ctx = DecisionContext(m, 5, pd.Series(0.0, index=m.symbols), 1e7, BacktestConfig())
        assert "C" not in ctx.universe(1) and "A" in ctx.universe(1)
        r = Backtester(m, FixedTargets({"A": 100.0, "C": 100.0}), BacktestConfig()).run()
        assert (r.positions["C"] == 0).all() and (r.positions["A"].iloc[1:] > 0).all()
        assert (r.daily["n_blocked"] > 0).all()


def test_thresholds_are_the_documented_values():
    # docs/universe.md states these numbers; change both together.
    assert dq.MIN_DOLLAR_VOLUME == 5e6
    assert dq.MIN_PRICE_COVERAGE == 0.99
    assert dq.MIN_ANALYTICS_COVERAGE == 0.95
    assert dq.SCREEN_ANALYTICS_FIELDS == ("yield", "duration", "dv01")
    assert dq.END_TOLERANCE_DAYS == 5
