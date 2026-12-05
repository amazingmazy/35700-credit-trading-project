"""Backtest configuration, loading of the supplied files, the trading-universe screen and the 3:45PM decision view."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class BacktestConfig:
    """Project-statement rules; defaults follow the statement."""

    initial_capital: float = 10_000_000.0  # fixed: returns are PnL / initial_capital, no compounding
    gmv_cap: float = 60_000_000.0
    gmv_target: float = 57_000_000.0  # sized to at 3PM; the buffer absorbs the 3PM -> close price move
    worst_case_gmv_check: bool = True  # size as if every gross-increasing order fills and no reducing order does
    participation_rate: float = 0.03  # max fill = 3% of day-T share volume
    cost_per_share: float = 0.0035  # charged on every share actually traded
    whole_shares: bool = True
    clean_universe_only: bool = True  # screened-out ETFs are never held
    periods_per_year: int = 252
    risk_free_rate: float = 0.0  # annualized; the statement fixes it at 0
    dv01_scale: float = 0.01  # the dv01 field is $ per share per 100bp

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if not 0 < self.gmv_target <= self.gmv_cap:
            raise ValueError("require 0 < gmv_target <= gmv_cap")
        if not 0 < self.participation_rate <= 1:
            raise ValueError("participation_rate must be in (0, 1]")
        if self.cost_per_share < 0:
            raise ValueError("cost_per_share must be non-negative")


# --------------------------------------------------------------------------- data quality and universe screen
CASH_GAP_RATIO = 0.90
MIN_SHORTFALL_FRACTION = 0.10
SPLIT_FACTORS = (2, 3, 4, 5, 10)
SPLIT_TOLERANCE = 0.03

YIELD_BOUNDS = (-5.0, 40.0)  # %
DURATION_BOUNDS = (0.0, 40.0)  # years
MAX_ABS_SPREAD_BP = 3000.0
ANALYTIC_FIELDS = ("duration", "dv01", "yield", "spread", "ispread", "gspread", "avgttm", "avgcpn")
SPREAD_FIELDS = ("spread", "ispread", "gspread")

UNIVERSE_RULES = ("screened", "corp_actions", "none")
MIN_DOLLAR_VOLUME = 5e6  # median $ per day; at the 3% cap this is $150k/day tradable
MIN_PRICE_COVERAGE = 0.99
MIN_ANALYTICS_COVERAGE = 0.95
SCREEN_ANALYTICS_FIELDS = ("yield", "duration", "dv01")
END_TOLERANCE_DAYS = 5
SCREEN_CHECKS = ("complete_corp_actions", "data_to_end", "liquid", "price_data_complete", "analytics_complete")


def get_monthly_payers(cash_dividend: pd.DataFrame) -> pd.DataFrame:
    """Boolean (month x symbol): at least one cash distribution went ex in that month."""
    paid = cash_dividend.ne(0.0) & cash_dividend.notna()
    by_month = paid.groupby(cash_dividend.index.to_period("M")).any()
    months = pd.period_range(by_month.index.min(), by_month.index.max(), freq="M")
    return by_month.reindex(months, fill_value=False)


def get_gap_months(
    payers: pd.DataFrame,
    ratio: float = CASH_GAP_RATIO,
    min_shortfall_fraction: float = MIN_SHORTFALL_FRACTION,
) -> pd.PeriodIndex:
    """Months in which the file is short of cash records relative to the same month a year earlier."""
    n = payers.sum(axis=1)
    prev = n.shift(12)
    is_gap = prev.gt(0) & n.lt(ratio * prev) & (prev - n).ge(min_shortfall_fraction * payers.shape[1])
    if len(is_gap):
        is_gap.iloc[-1] = False  # the last month of the sample may be partial
    return payers.index[is_gap.to_numpy()]


def get_missing_dividend_months(payers: pd.DataFrame, gaps: pd.PeriodIndex) -> pd.DataFrame:
    """Boolean (gap month x symbol): paid in the same month a year earlier, no record in the gap month."""
    paid_year_earlier = payers.shift(12, fill_value=False)
    return (paid_year_earlier & ~payers).loc[gaps]


def get_unrecorded_splits(
    close: pd.DataFrame,
    split_ratio: pd.DataFrame,
    factors: tuple[int, ...] = SPLIT_FACTORS,
    tolerance: float = SPLIT_TOLERANCE,
) -> pd.DataFrame:
    """Long frame (date, symbol, price_ratio) of split-sized overnight price jumps with no split record."""
    ratio = close / close.ffill().shift(1)
    hit = pd.DataFrame(False, index=close.index, columns=close.columns)
    for k in factors:
        hit |= (ratio * k - 1.0).abs().lt(tolerance) | (ratio / k - 1.0).abs().lt(tolerance)
    hit &= split_ratio.reindex_like(close).eq(1.0)
    rows, cols = np.nonzero(hit.to_numpy())
    return pd.DataFrame({
        "date": close.index[rows],
        "symbol": close.columns[cols],
        "price_ratio": ratio.to_numpy()[rows, cols],
    })


def screen_universe(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    snap_price: pd.DataFrame,
    analytics: dict[str, pd.DataFrame],
    corp_action_excluded,
) -> pd.DataFrame:
    """One row per symbol: the metric behind each screen check, pass/fail flags and the first failed check."""
    end = close.index[-1] - pd.Timedelta(days=END_TOLERANCE_DAYS)
    bad_ca = set(corp_action_excluded)
    live_all = close.notna().cumsum() > 0
    rows = {}
    for s in close.columns:
        live = live_all[s]
        n = int(live.sum())

        def cov(panel: pd.DataFrame) -> float:
            return float(panel[s][live].notna().mean()) if n else 0.0

        last_close, last_px = close[s].last_valid_index(), snap_price[s].last_valid_index()
        row = {
            "complete_corp_actions": s not in bad_ca,
            "data_to_end": bool(
                last_close is not None and last_px is not None and last_close >= end and last_px >= end
            ),
            "median_dollar_volume": float((close[s] * volume[s]).median()),
            "cov_close": cov(close),
            "cov_volume": float((volume[s][live] > 0).mean()) if n else 0.0,
            "cov_3pm": cov(snap_price),
        }
        present = []
        for f in SCREEN_ANALYTICS_FIELDS:
            row[f"cov_{f}"] = cov(analytics[f]) if f in analytics else np.nan
            if f in analytics:
                present.append(row[f"cov_{f}"])
        row["liquid"] = row["median_dollar_volume"] >= MIN_DOLLAR_VOLUME
        row["price_data_complete"] = min(row["cov_close"], row["cov_volume"], row["cov_3pm"]) >= MIN_PRICE_COVERAGE
        row["analytics_complete"] = (min(present) if present else 1.0) >= MIN_ANALYTICS_COVERAGE
        row["tradable"] = all(row[c] for c in SCREEN_CHECKS)
        row["excluded_by"] = next((c for c in SCREEN_CHECKS if not row[c]), "")
        rows[s] = row
    return pd.DataFrame(rows).T


@dataclass(frozen=True)
class DataQualityReport:
    symbols: pd.Index
    gap_months: pd.PeriodIndex
    missing_dividends: pd.DataFrame  # bool, gap months x symbols
    unrecorded_splits: pd.DataFrame  # long: date, symbol, price_ratio
    excluded: pd.Index = field(default_factory=lambda: pd.Index([]))  # final exclusion list under `rule`
    excluded_corp_actions: pd.Index = field(default_factory=lambda: pd.Index([]))
    screen: pd.DataFrame | None = None  # per-symbol screen table (rule "screened" only)
    rule: str = "corp_actions"


def assess_data_quality(
    cash_dividend: pd.DataFrame,
    close: pd.DataFrame,
    split_ratio: pd.DataFrame,
    *,
    rule: str = "corp_actions",
    volume: pd.DataFrame | None = None,
    snap_price: pd.DataFrame | None = None,
    analytics: dict[str, pd.DataFrame] | None = None,
) -> DataQualityReport:
    """Exclusion list: "corp_actions" = missing dividend or unrecorded split; "screened" adds the screen; "none"."""
    if rule not in UNIVERSE_RULES:
        raise ValueError(f"unknown universe rule {rule!r}; use one of {UNIVERSE_RULES}")
    symbols = close.columns
    payers = get_monthly_payers(cash_dividend)
    gaps = get_gap_months(payers)
    missing = get_missing_dividend_months(payers, gaps)
    splits = get_unrecorded_splits(close, split_ratio)
    bad = missing.any(axis=0).reindex(symbols, fill_value=False).to_numpy() | symbols.isin(splits["symbol"])
    corp = symbols[bad]
    screen = None
    if rule == "screened":
        if volume is None or snap_price is None:
            raise ValueError('rule="screened" needs volume and snap_price')
        screen = screen_universe(close, volume, snap_price, analytics or {}, corp)
        excluded = symbols[~screen["tradable"].reindex(symbols).astype(bool).to_numpy()]
    elif rule == "corp_actions":
        excluded = corp
    else:
        excluded = symbols[:0]
    return DataQualityReport(symbols, gaps, missing, splits, excluded, corp, screen, rule)


def clean_analytics(eod: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Analytics panels with every field set to NaN on rows whose yield, duration or a spread is implausible."""
    present = [f for f in ANALYTIC_FIELDS if f in eod]
    if not present:
        return {}
    ref = eod[present[0]]
    bad = pd.DataFrame(False, index=ref.index, columns=ref.columns)
    if "yield" in eod:
        y = eod["yield"]
        bad |= y.lt(YIELD_BOUNDS[0]) | y.gt(YIELD_BOUNDS[1])
    if "duration" in eod:
        d = eod["duration"]
        bad |= d.lt(DURATION_BOUNDS[0]) | d.gt(DURATION_BOUNDS[1])
    for f in SPREAD_FIELDS:
        if f in eod:
            bad |= eod[f].abs().gt(MAX_ABS_SPREAD_BP)
    return {f: eod[f].mask(bad) for f in present}


def despike(
    panel: pd.DataFrame,
    window: int = 21,
    mad_window: int = 63,
    n_mad: float = 8.0,
    rel: float = 0.35,
    floor: float = 15.0,
) -> pd.DataFrame:
    """Set isolated spikes to NaN, judged against trailing medians that end the day before."""
    med = panel.rolling(window, min_periods=5).median().shift(1)
    dev = (panel - med).abs()
    mad = dev.rolling(mad_window, min_periods=10).median().shift(1)
    threshold = np.maximum(np.maximum(n_mad * mad, rel * med.abs()), floor)
    return panel.mask(dev > threshold)


# --------------------------------------------------------------------------- market data
EOD_FIELDS = ["close", "volume", "duration", "dv01", "yield", "spread", "ispread", "gspread", "avgttm", "avgcpn"]

CASH_TYPES = frozenset({
    "Income", "Regular Cash", "Special Cash", "Long Term Cap Gain", "Short Term Cap Gain",
    "Capital Gains", "Return of Capital", "Partnership Dist", "Interim", "Daily Accrual",
})
SPLIT_TYPES = frozenset({"Stock Split"})

MAX_VALID_DURATION = 50.0


def classify_corp_action(dividend_type: str) -> str:
    if dividend_type in CASH_TYPES:
        return "cash"
    if dividend_type in SPLIT_TYPES:
        return "split"
    return "ignored"


def _create_field_panels(
    df: pd.DataFrame, cols: list[str], dates: pd.DatetimeIndex, symbols: pd.Index
) -> dict[str, pd.DataFrame]:
    """Long rows -> {field: dates x symbols frame}, placed by integer position."""
    ri = dates.get_indexer(df["date"])
    ci = symbols.get_indexer(df["symbol"])
    keep = (ri >= 0) & (ci >= 0)
    ri, ci = ri[keep], ci[keep]
    out = {}
    for col in cols:
        arr = np.full((len(dates), len(symbols)), np.nan)
        arr[ri, ci] = df[col].to_numpy(dtype=float)[keep]
        out[col] = pd.DataFrame(arr, index=dates, columns=symbols)
    return out


def _add_decision_price(snap_panels: dict[str, pd.DataFrame]) -> None:
    """3PM decision price = 3PM last, else the 3PM bid/ask mid."""
    bid, ask = snap_panels.get("bid"), snap_panels.get("ask")
    mid = (bid + ask) / 2 if bid is not None and ask is not None else None
    if mid is not None:
        mid = mid.where((bid > 0) & (ask > 0) & (ask >= bid))
        snap_panels["mid"] = mid
    last = snap_panels.get("last")
    price = last.where(last > 0) if last is not None else mid
    if mid is not None:
        price = price.fillna(mid)
    snap_panels["price"] = price


def _clean_risk_fields(p: dict[str, pd.DataFrame]) -> None:
    if "duration" in p:
        bad = (p["duration"] < 0) | (p["duration"] > MAX_VALID_DURATION)
        p["duration"] = p["duration"].mask(bad)
        if "dv01" in p:
            p["dv01"] = p["dv01"].mask(bad)
    if "dv01" in p:
        p["dv01"] = p["dv01"].mask(p["dv01"] < 0)
        if "close" in p:
            p["dv01"] = p["dv01"].mask(p["dv01"] > p["close"] * MAX_VALID_DURATION / 100)


def _create_corp_action_panels(ca: pd.DataFrame, dates: pd.DatetimeIndex, symbols: pd.Index):
    """(split_ratio, cash per share) panels, each event dated on the first trading date >= ex_date_adj."""
    ca = ca[ca["symbol"].isin(symbols)].copy()
    ca = ca.drop_duplicates(["symbol", "ex_date_adj", "dividend_type", "dividend_amount"])
    ca["kind"] = ca["dividend_type"].map(classify_corp_action)
    ca["dividend_amount"] = ca["dividend_amount"].astype(float)

    ex = pd.to_datetime(ca["ex_date_adj"]).to_numpy()
    pos = dates.searchsorted(ex, side="left")
    in_range = pos < len(dates)
    ca["trade_date"] = pd.NaT
    ca.loc[in_range, "trade_date"] = dates[pos[in_range]]
    ca.loc[pd.to_datetime(ca["ex_date_adj"]) < dates[0], "trade_date"] = pd.NaT
    ca = ca.sort_values(["trade_date", "symbol"]).reset_index(drop=True)

    split_ratio = pd.DataFrame(1.0, index=dates, columns=symbols)
    cash = pd.DataFrame(0.0, index=dates, columns=symbols)
    eff = ca.dropna(subset=["trade_date"])
    for row in eff[eff["kind"] == "split"].itertuples():
        if row.dividend_amount and row.dividend_amount > 0:
            split_ratio.loc[row.trade_date, row.symbol] *= row.dividend_amount
    cash_rows = eff[(eff["kind"] == "cash")].dropna(subset=["dividend_amount"])
    if not cash_rows.empty:
        agg = cash_rows.groupby(["trade_date", "symbol"])["dividend_amount"].sum().unstack()
        cash = cash.add(agg.reindex(index=dates, columns=symbols).fillna(0.0))
    return split_ratio, cash


@dataclass
class MarketData:
    """Aligned date x symbol panels; values dated T are observed at the close of T."""

    dates: pd.DatetimeIndex
    symbols: pd.Index
    eod: dict[str, pd.DataFrame]
    snap: dict[str, pd.DataFrame]  # 3PM snapshot: last, bid, ask, mid, price
    split_ratio: pd.DataFrame  # share multiplier effective at the start of each date (1 = none)
    cash_dividend: pd.DataFrame  # cash per pre-split share paid to holders at the prior close
    total_return: pd.DataFrame  # close-to-close, including splits and dividends
    symbology: pd.DataFrame = field(default_factory=pd.DataFrame)
    quality: DataQualityReport | None = None

    @classmethod
    def from_frames(
        cls,
        eod: pd.DataFrame,
        snap: pd.DataFrame,
        corp_actions: pd.DataFrame,
        symbology: pd.DataFrame,
        universe_rule: str = "corp_actions",
    ) -> "MarketData":
        universe = pd.Index(symbology["symbol"].unique())
        eod = eod[eod["symbol"].isin(universe)].drop_duplicates(["symbol", "date"], keep="last")
        snap = snap[snap["symbol"].isin(universe)].drop_duplicates(["symbol", "date"], keep="last")

        # common trading calendar: dates present in both the EOD and the 3PM file
        eod_dates = pd.DatetimeIndex(eod["date"].unique())
        snap_dates = pd.DatetimeIndex(snap["date"].unique())
        dates = eod_dates.intersection(snap_dates).sort_values()
        dropped = eod_dates.difference(snap_dates).union(snap_dates.difference(eod_dates))
        if len(dropped):
            logger.info("Dropping %d non-common calendar dates: %s", len(dropped), list(dropped.date))
        symbols = pd.Index(sorted(set(eod["symbol"]) & set(universe)), name="symbol")

        eod_panels = _create_field_panels(eod, [f for f in EOD_FIELDS if f in eod.columns], dates, symbols)
        _clean_risk_fields(eod_panels)
        snap_fields = [f for f in ("last", "bid", "ask") if f in snap.columns]
        snap_panels = _create_field_panels(snap, snap_fields, dates, symbols)
        _add_decision_price(snap_panels)

        split_ratio, cash_div = _create_corp_action_panels(corp_actions, dates, symbols)
        close = eod_panels["close"]
        # one share at the prior close becomes split_ratio shares and receives cash_div once
        total_return = (split_ratio * close + cash_div) / close.shift(1) - 1.0

        sym = symbology[symbology["symbol"].isin(symbols)].reset_index(drop=True)
        analytics = {f: eod_panels[f] for f in ("yield", "duration", "dv01") if f in eod_panels}
        quality = assess_data_quality(
            cash_div, close, split_ratio, rule=universe_rule, volume=eod_panels.get("volume"),
            snap_price=snap_panels["price"], analytics=analytics,
        )
        if len(quality.excluded):
            logger.info("Universe rule %r: %d of %d symbols excluded", universe_rule, len(quality.excluded),
                        len(symbols))
        return cls(dates, symbols, eod_panels, snap_panels, split_ratio, cash_div, total_return, sym, quality)

    def get_history_count(self, t_index: int) -> np.ndarray:
        """Number of valid closes per symbol over dates strictly before dates[t_index]."""
        cache = getattr(self, "_hist_count", None)
        if cache is None:
            c = self.eod["close"].notna().to_numpy().cumsum(axis=0)
            cache = np.vstack([np.zeros((1, c.shape[1]), dtype=int), c])
            self._hist_count = cache
        return cache[t_index]

    def get_excluded_mask(self) -> np.ndarray:
        if self.quality is None:
            return np.zeros(len(self.symbols), dtype=bool)
        return self.symbols.isin(self.quality.excluded)

    def get_symbol(self, ticker: str) -> str:
        """Ticker (e.g. 'AGG') -> ISIN symbol."""
        hit = self.symbology.loc[self.symbology["ticker"] == ticker, "symbol"]
        if hit.empty:
            raise KeyError(f"Unknown ticker {ticker!r}")
        return hit.iloc[0]

    def get_tickers(self) -> pd.Series:
        """Series symbol -> ticker for all symbols."""
        m = dict(zip(self.symbology.get("symbol", []), self.symbology.get("ticker", [])))
        return pd.Series([m.get(s, s) for s in self.symbols], index=self.symbols)


class DataLoader:
    """Reads the four supplied parquet files and builds a MarketData object."""

    FILES = {
        "symbology": "etf_symbology.parquet",
        "eod": "etf_data_eod.parquet",
        "snap": "etf_data_3pm.parquet",
        "corp_actions": "etf_dividends_splits.parquet",
    }

    def __init__(self, data_dir: str | Path = "data"):
        self.data_dir = Path(data_dir)

    def read_raw(self) -> dict[str, pd.DataFrame]:
        out = {}
        for key, fname in self.FILES.items():
            path = self.data_dir / fname
            if not path.exists():
                raise FileNotFoundError(path)
            out[key] = pd.read_parquet(path)
        return out

    def load(self, universe_rule: str = "screened") -> MarketData:
        raw = self.read_raw()
        md = MarketData.from_frames(raw["eod"], raw["snap"], raw["corp_actions"], raw["symbology"],
                                    universe_rule=universe_rule)
        logger.info("Loaded %d dates x %d symbols", len(md.dates), len(md.symbols))
        return md


# --------------------------------------------------------------------------- decision view
class DecisionContext:
    """What a strategy may see at 3:45PM on day T: EOD data through T-1 and the day-T 3PM price."""

    def __init__(self, market: MarketData, t_index: int, positions: pd.Series, config: BacktestConfig):
        self._market = market
        self._i = t_index
        self.date: pd.Timestamp = market.dates[t_index]
        self.symbols: pd.Index = market.symbols
        self.positions: pd.Series = positions.copy()  # shares held entering T (after day-T splits)
        self.config = config

    @property
    def n_history(self) -> int:
        """Number of EOD rows available (dates strictly before T)."""
        return self._i

    def get_history(self, field: str, lookback: int | None = None) -> pd.DataFrame:
        """EOD panel for `field` (or "total_return") over dates < T."""
        panel = self._market.total_return if field == "total_return" else self._market.eod[field]
        start = 0 if lookback is None else max(0, self._i - lookback)
        return panel.iloc[start:self._i].copy()

    @property
    def price(self) -> pd.Series:
        """Day-T 3PM decision price."""
        return self._market.snap["price"].iloc[self._i].copy()

    def get_symbol(self, ticker: str) -> str:
        return self._market.get_symbol(ticker)

    def tradable(self) -> pd.Series:
        p = self.price
        return p.notna() & (p > 0)

    def get_universe(self, min_history: int = 20) -> pd.Index:
        """Symbols with >= min_history closes through T-1, a valid 3PM price and (by default) a pass on the screen."""
        counts = self._market.get_history_count(self._i)
        ok = (counts >= min_history) & self.tradable().to_numpy()
        if self.config.clean_universe_only:
            ok &= ~self._market.get_excluded_mask()
        return self.symbols[ok]

    def calc_shares_from_weights(self, weights: pd.Series, gross: float | None = None) -> pd.Series:
        """Weights (fractions of `gross` $, default config.gmv_target) -> share targets at 3PM prices."""
        gross = self.config.gmv_target if gross is None else gross
        w = weights.reindex(self.symbols).fillna(0.0)
        p = self.price
        return (w * gross / p).where(p > 0, 0.0).fillna(0.0)
