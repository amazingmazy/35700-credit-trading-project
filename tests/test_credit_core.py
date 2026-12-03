"""Tests for the value credit core, duration dial and composite (src/strategies/credit_core.py)."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtester import Backtester
from src.config import BacktestConfig
from src.context import DecisionContext
from src.data_loader import DataLoader, MarketData
from src.strategies import CompositeStrategy, CreditCoreDial, DurationDial, InSampleMax, ValueCreditCore, credit_core
from src.strategies.base import Strategy
from src.strategies.credit_core import curve_yield, treasury_curve
from tests.test_lookahead import assert_same_through, run_pair

REAL_DATA = Path(__file__).resolve().parents[1] / "data"
N_DAYS = 120
DATES = pd.bdate_range("2024-01-02", periods=N_DAYS)

# ticker -> (duration, spread over the Treasury curve in %, name)
TSY = {
    "BIL": (0.1, 0.0, "TBILL"), "SGOV": (0.1, 0.0, "TBILL"), "SHV": (0.3, 0.0, "SHORT TREASURY"),
    "SHY": (1.9, 0.0, "1-3 YEAR TREASURY"), "VGSH": (1.9, 0.0, "SHORT-TERM TREASURY"),
    "IEI": (4.4, 0.0, "3-7 YEAR TREASURY"), "VGIT": (5.0, 0.0, "INTERMEDIATE TREASURY"),
    "IEF": (7.5, 0.0, "7-10 YEAR TREASURY"),
    "TLT": (17.0, 0.0, "20+ YEAR TREASURY"), "VGLT": (16.0, 0.0, "LONG-TERM TREASURY"),
}
TIPS_T = {"TIP": (6.8, None, "TIPS BOND"), "SCHP": (6.8, None, "US TIPS")}
CREDIT = {f"C{i:02d}": (2.0 + 0.5 * i, 0.8 + 0.25 * i, f"CORP BOND {i}") for i in range(12)}
CREDIT["EMLC"] = (5.0, 4.0, "EM LOCAL CCY BOND")        # excluded by name
CREDIT["LOWS"] = (5.0, 0.2, "AGENCY BOND")              # excluded: spread < 50bp
ALL = {**TSY, **TIPS_T, **CREDIT}


def tsy_yield(t: int, dur: float, rising: bool) -> float:
    level = 4.0 + (0.004 * t if rising else -0.004 * t)
    return level + 0.08 * dur                            # upward-sloping curve


def make_raw(rising: bool = True, seed: int = 0, bad_print: bool = False):
    rng = np.random.default_rng(seed)
    eod, snap = [], []
    for j, (tk, (dur, spr, _)) in enumerate(ALL.items()):
        px = 100.0
        for t, d in enumerate(DATES):
            if tk in TIPS_T:
                y = 1.5 + (0.003 * t if rising else -0.003 * t)
            else:
                y = tsy_yield(t, dur, rising) + spr
            if t:
                dy = y - prev_y
                ret = y / 100 / 252 - dur * dy / 100 + rng.normal(0, 0.0005 * (1 + (spr or 0.0)))
                px *= 1 + ret
            prev_y = y
            yld = 10.0 if (bad_print and tk == "VGSH" and t >= N_DAYS - 10) else y
            eod.append({"symbol": tk, "date": d, "close": px, "volume": 5e6, "yield": yld, "duration": dur,
                        "dv01": px * dur / 100})
            snap.append({"symbol": tk, "date": d, "last": px, "bid": px - .01, "ask": px + .01})
    cols = ["symbol", "declared_date", "ex_date", "record_date", "payable_date",
            "dividend_amount", "dividend_frequency", "dividend_type", "ex_date_adj"]
    corp = pd.DataFrame(columns=cols)
    for c in ("declared_date", "ex_date", "record_date", "payable_date", "ex_date_adj"):
        corp[c] = pd.to_datetime(corp[c])
    sym = pd.DataFrame({"symbol": list(ALL), "ticker": list(ALL), "name": [v[2] for v in ALL.values()]})
    return pd.DataFrame(eod), pd.DataFrame(snap), corp, sym


def small_core(**kw):
    return ValueCreditCore(**{"notional": 5e6, "vol_days": 40, "adv_days": 10, "min_adv": 1e6, **kw})


def small_book(mode="dial", **core_kw):
    core = small_core(**core_kw)
    dial = DurationDial(core, mode=mode, trend_windows=(5, 10, 20))
    return core, dial, CompositeStrategy([core, dial], min_trade_usd=0.0, rebalance_band=0.0)


@pytest.fixture(scope="module")
def market():
    return MarketData.from_frames(*make_raw())


def ctx_at(m, i, positions=None):
    pos = positions if positions is not None else pd.Series(0.0, index=m.symbols)
    return DecisionContext(m, i, pos, 1e7, BacktestConfig())


class TestTreasuryCurve:
    def test_buckets_sorted_and_interpolated(self, market):
        c = treasury_curve(ctx_at(market, 60))
        assert list(c.index) == ["cash", "short", "inter", "ten", "long"]
        assert c["duration"].is_monotonic_increasing
        y = curve_yield(c, pd.Series([c.loc["inter", "duration"], 100.0]))
        assert y.iloc[0] == pytest.approx(c.loc["inter", "yield"])
        assert y.iloc[1] == pytest.approx(c.loc["long", "yield"])        # flat beyond the long end

    def test_bad_print_does_not_move_bucket_median(self):
        clean = MarketData.from_frames(*make_raw())
        bad = MarketData.from_frames(*make_raw(bad_print=True))
        i = N_DAYS - 1
        a, b = treasury_curve(ctx_at(clean, i)), treasury_curve(ctx_at(bad, i))
        # one of two funds in the bucket is bad: the median moves, but far less than the print
        assert abs(b.loc["short", "yield"] - a.loc["short", "yield"]) < 0.5 * abs(10.0 - a.loc["short", "yield"])


class TestValueCreditCore:
    def test_universe_filters_and_caps(self, market):
        core = small_core(max_weight=0.15)
        t = core.generate_targets(ctx_at(market, 60))
        held = set(t[t > 0].index)
        assert held <= set(CREDIT) and "EMLC" not in held and "LOWS" not in held
        assert not held & set(TSY) and not held & set(TIPS_T)
        w = core.dollars / core.dollars.sum()
        assert w.max() <= 0.15 + 1e-9
        assert core.dollars.sum() == pytest.approx(5e6)

    def test_value_tilt_overweights_high_spread_per_risk(self, market):
        core = small_core(max_weight=0.5)                             # 12 names: 8% cap would bind on all
        core.generate_targets(ctx_at(market, 60))
        d = core.dollars
        # synthetic credit noise scales with (1 + spread), so spread/vol rises with spread; C11 is cheapest
        assert d["C11"] > d["C00"]

    def test_rebalances_only_monthly(self, market):
        core = small_core()
        months = pd.Series(market.dates.month, index=range(len(market.dates)))
        i0 = int(months[months == months.iloc[60]].index[0])
        first = core.generate_targets(ctx_at(market, i0)).copy()
        same = core.generate_targets(ctx_at(market, i0 + 3))
        pd.testing.assert_series_equal(first, same)
        assert len(core.diagnostics) == 1


class TestDurationDial:
    @pytest.mark.parametrize("f", [0.0, 0.5, 1.0])
    def test_fixed_hedge_fraction(self, market, f):
        core, dial, book = small_book(mode=f)
        ctx = ctx_at(market, 60)
        t = book.generate_targets(ctx)
        core_dv01 = core.dv01_usd(ctx)
        dv = ctx.history("dv01", 5).ffill().iloc[-1] * ctx.config.dv01_scale
        book_dv01 = float((t * dv).sum())
        assert book_dv01 == pytest.approx(f * core_dv01, rel=1e-6)
        if f < 1:
            hedges = t[t < 0]
            assert set(hedges.index) <= {"SHY", "IEI", "IEF", "TLT"} and len(hedges) <= 2

    def test_rising_rates_shorten_duration(self):
        up = MarketData.from_frames(*make_raw(rising=True))
        down = MarketData.from_frames(*make_raw(rising=False))
        _, d_up, b_up = small_book()
        _, d_dn, b_dn = small_book()
        b_up.generate_targets(ctx_at(up, 80))
        b_dn.generate_targets(ctx_at(down, 80))
        assert d_up.diagnostics[-1]["trend"] == -1.0 and d_dn.diagnostics[-1]["trend"] == 1.0
        assert d_up.diagnostics[-1]["f"] < d_dn.diagnostics[-1]["f"]
        assert 0.0 <= d_up.diagnostics[-1]["f"] <= 1.0


class _Const(Strategy):
    def __init__(self, s):
        self.s, self.calls = s, 0

    def generate_targets(self, ctx):
        self.calls += 1
        return self.s if self.calls == 1 else self.s.where(self.s.index != "C01", np.nan)


class TestComposite:
    def test_sum_nan_holds_component_and_omitted_flattens(self, market):
        a = _Const(pd.Series({"C00": 100.0, "C01": 50.0}))
        b = _Const(pd.Series({"C01": -20.0}))
        comp = CompositeStrategy([a, b], min_trade_usd=0.0, rebalance_band=0.0)
        t1 = comp.generate_targets(ctx_at(market, 50))
        assert t1["C00"] == 100 and t1["C01"] == 30 and t1["C02"] == 0
        t2 = comp.generate_targets(ctx_at(market, 51))                 # C01 NaN in both -> previous
        assert t2["C01"] == 30

    def test_band_skips_small_same_side_resizes(self, market):
        comp = CompositeStrategy([_Const(pd.Series({"C00": 1000.0}))], min_trade_usd=50_000.0)
        pos = pd.Series(0.0, index=market.symbols)
        pos["C00"] = 990.0
        t = comp.generate_targets(ctx_at(market, 50, pos))
        assert np.isnan(t["C00"])                                       # 10 shares ~ $1K < $50K


class TestNoLookahead:
    def test_no_private_context_access(self):
        tree = ast.parse(inspect.getsource(credit_core))
        bad = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
               and isinstance(n.value, ast.Name) and n.value.id == "ctx" and n.attr.startswith("_")]
        assert bad == []

    @pytest.mark.parametrize("t", [70, 95, 110])
    def test_core_and_dial_perturbation(self, t):
        raw = make_raw()
        T = DATES[t]
        a, b = run_pair(raw, lambda: small_book()[2], T)
        assert a.daily["traded_shares"].gt(0).any()
        assert_same_through(a, b, T)


@pytest.mark.slow
@pytest.mark.skipif(not (REAL_DATA / "etf_data_eod.parquet").exists(), reason="supplied data not present")
class TestRealData:
    @pytest.fixture(scope="class")
    def raw(self):
        r = DataLoader(REAL_DATA).read_raw()
        return r["eod"], r["snap"], r["corp_actions"], r["symbology"]

    @pytest.mark.parametrize("day", ["2020-06-15", "2021-04-13", "2023-03-13"])
    def test_insample_max_no_lookahead(self, raw, day):
        eod, snap, corp, sym = raw
        dates = pd.DatetimeIndex(sorted(set(eod["date"]) & set(snap["date"])))
        i = dates.get_loc(pd.Timestamp(day))
        lo, hi = dates[max(i - 300, 0)], dates[min(i + 5, len(dates) - 1)]
        window = (eod[(eod.date >= lo) & (eod.date <= hi)], snap[(snap.date >= lo) & (snap.date <= hi)], corp, sym)
        T = dates[i]
        a, b = run_pair(window, InSampleMax, T)
        assert a.daily["traded_shares"].loc[:T].gt(0).any()
        assert_same_through(a, b, T)

    @pytest.mark.parametrize("day", ["2022-03-01", "2022-06-15", "2025-04-07"])
    def test_full_strategy_no_lookahead(self, raw, day):
        eod, snap, corp, sym = raw
        dates = pd.DatetimeIndex(sorted(set(eod["date"]) & set(snap["date"])))
        i = dates.get_loc(pd.Timestamp(day))
        lo, hi = dates[i - 300], dates[min(i + 5, len(dates) - 1)]
        window = (eod[(eod.date >= lo) & (eod.date <= hi)], snap[(snap.date >= lo) & (snap.date <= hi)], corp, sym)
        T = dates[i]
        a, b = run_pair(window, CreditCoreDial, T)
        assert a.daily["traded_shares"].loc[:T].gt(0).any()
        assert_same_through(a, b, T)
