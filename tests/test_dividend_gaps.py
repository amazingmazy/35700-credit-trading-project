"""Gap detection, the clean-universe exclusion list, distribution imputation, and blocked symbols."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtester import Backtester
from src.config import BacktestConfig
from src.context import DecisionContext
from src.dividend_gaps import exclusion_list, gap_months, impute_distributions, monthly_payers, validate_imputation
from tests.conftest import FixedTargets, TRADING_DATES, make_market

DATES = pd.bdate_range("2022-01-03", "2024-12-31")
SYMS = [f"F{i:02d}" for i in range(20)]


def monthly_ca(missing: dict[str, list[str]] | None = None, amount: float = 0.1) -> pd.DataFrame:
    """Built-style corp-action table: every fund pays on the first trading day of each month."""
    missing = missing or {}
    firsts = pd.Series(DATES, index=DATES).groupby(DATES.to_period("M")).first()
    rows = []
    for s in SYMS:
        for m, d in firsts.items():
            if str(m) in missing.get(s, []) or str(m) in missing.get("*", []):
                continue
            rows.append({"symbol": s, "kind": "cash", "dividend_type": "Income", "dividend_amount": amount,
                         "ex_date_adj": d, "trade_date": d, "inferred": False})
    return pd.DataFrame(rows)


def cash_panel(ca: pd.DataFrame) -> pd.DataFrame:
    p = pd.DataFrame(0.0, index=DATES, columns=SYMS)
    for r in ca.itertuples():
        p.loc[r.trade_date, r.symbol] += r.dividend_amount
    return p


class TestDetection:
    def test_gap_month_and_exclusions(self):
        # most funds miss 2024-03; F00-F03 still have their record
        miss = {s: ["2024-03"] for s in SYMS[4:]}
        cash = cash_panel(monthly_ca(miss))
        assert [str(g) for g in gap_months(monthly_payers(cash))] == ["2024-03"]
        exc = exclusion_list(cash, split_symbols=["F00"])
        assert set(exc) == set(SYMS[4:]) | {"F00"}

    def test_isolated_missing_record_is_not_a_gap(self):
        cash = cash_panel(monthly_ca({"F05": ["2024-03"]}))
        assert len(gap_months(monthly_payers(cash))) == 0
        assert len(exclusion_list(cash)) == 0


class TestImputation:
    def test_imputes_missing_month_from_a_year_earlier(self):
        ca = monthly_ca({"F07": ["2024-03"]})
        ca.loc[(ca.symbol == "F07") & (ca.trade_date >= "2023-12-01"), "dividend_amount"] = 0.12
        imp = impute_distributions(ca, DATES, pd.PeriodIndex(["2024-03"], freq="M"))
        assert list(imp["symbol"]) == ["F07"]                         # only the fund that is missing it
        d = imp["ex_date_adj"].iloc[0]
        assert d.to_period("M") == pd.Period("2024-03") and d in DATES
        assert imp["dividend_amount"].iloc[0] == pytest.approx(0.12)  # recent amount, not last year's
        assert imp["inferred"].all() and (imp["declared_date"] <= imp["ex_date_adj"]).all()

    def test_validation_on_complete_months_recovers_records(self):
        res = validate_imputation(monthly_ca(), DATES, pd.period_range("2024-01", "2024-06", freq="M"))
        assert res["recall"] > 0.95 and res["precision"] > 0.95
        assert res["median_abs_amount_error"] == pytest.approx(0.0)


class TestBlockedSymbols:
    def test_blocked_not_in_universe_and_never_held(self):
        cfg = BacktestConfig(blocked_symbols=frozenset({"B"}))
        m = make_market()
        ctx = DecisionContext(m, 5, pd.Series(0.0, index=m.symbols), 1e7, cfg)
        assert "B" not in ctx.universe(1) and "A" in ctx.universe(1)
        r = Backtester(m, FixedTargets({"A": 100.0, "B": 100.0}), cfg).run()
        assert (r.positions["B"] == 0).all() and (r.positions["A"].iloc[1:] > 0).all()
