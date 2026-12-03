"""Trading-universe rule (instructor guidance, Nov 30: filter rather than impute; state and justify thresholds).

An ETF is tradable if it passes every filter below. The thresholds are fixed constants, reported in
`screen()` per ETF with the reason it failed, so the write-up can cite them.

  1. Universe        : listed in the symbology file (the loader already drops everything else).
  2. Corp. actions   : no missing distribution in the file's gap months and no unrecorded split
                       (src/dividend_gaps.exclusion_list; Michael's rule). Missing records are NOT imputed.
  3. No data stop    : close and 3PM price available through the end of the sample. An ETF whose data stops
                       (delisting, or the 3PM feed ends) is excluded rather than unwound.
  4. Liquidity       : median daily dollar volume (close x volume, over the ETF's life) >= MIN_DOLLAR_VOLUME.
  5. Data coverage   : share of days since listing with a value, for each field the strategies read:
                       close, volume > 0 and 3PM price >= MIN_PRICE_COVERAGE; yield, duration and dv01
                       >= MIN_ANALYTICS_COVERAGE. Short gaps are handled inside the strategies (forward-fill of
                       at most 5 days for dv01/duration, skip the name otherwise).

Filters 2-5 use the whole sample, so the universe is not point-in-time. It is a data-quality filter, not a
performance filter; strategies apply their own point-in-time liquidity filters on top (60-day median $ volume).
"""
from __future__ import annotations

import pandas as pd

from src.data_loader import MarketData
from src.dividend_gaps import exclusion_list

MIN_DOLLAR_VOLUME = 5e6          # $ per day; at the 3% cap = $150K/day tradable
MIN_PRICE_COVERAGE = 0.99        # close, volume > 0, 3PM price
MIN_ANALYTICS_COVERAGE = 0.95    # yield, duration, dv01
END_TOLERANCE_DAYS = 5
ANALYTICS_FIELDS = ("yield", "duration", "dv01")           # calendar days before the last sample date that still count as "to the end"


def screen(market: MarketData) -> pd.DataFrame:
    """One row per ETF: the metrics behind each filter, pass/fail flags and the first failing reason."""
    ca = market.corp_actions
    split_syms = ca.loc[ca.get("inferred", False).astype(bool) & (ca["kind"] == "split"), "symbol"] \
        if "inferred" in ca else pd.Series(dtype=object)
    bad_ca = set(exclusion_list(market.cash_dividend, split_syms))
    end = market.dates[-1] - pd.Timedelta(days=END_TOLERANCE_DAYS)
    close, vol, px = market.eod["close"], market.eod["volume"], market.snap["price"]
    rows = {}
    for s in market.symbols:
        live = close[s].notna().cumsum() > 0
        cov = lambda x: float(x[live].notna().mean()) if live.any() else 0.0  # noqa: E731
        last_close, last_px = close[s].last_valid_index(), px[s].last_valid_index()
        row = {
            "complete_corp_actions": s not in bad_ca,
            "data_to_end": bool(last_close is not None and last_px is not None and last_close >= end and last_px >= end),
            "median_dollar_volume": float((close[s] * vol[s]).median()),
            "cov_close": cov(close[s]), "cov_volume": float((vol[s][live] > 0).mean()) if live.any() else 0.0,
            "cov_3pm": cov(px[s]),
        }
        for f in ANALYTICS_FIELDS:                      # a field absent from the data altogether is not checked
            row[f"cov_{f}"] = cov(market.eod[f][s]) if f in market.eod else float("nan")
        row["liquid"] = row["median_dollar_volume"] >= MIN_DOLLAR_VOLUME
        row["price_data_complete"] = min(row["cov_close"], row["cov_volume"], row["cov_3pm"]) >= MIN_PRICE_COVERAGE
        present = [row[f"cov_{f}"] for f in ANALYTICS_FIELDS if f in market.eod]
        row["analytics_complete"] = (min(present) if present else 1.0) >= MIN_ANALYTICS_COVERAGE
        checks = ["complete_corp_actions", "data_to_end", "liquid", "price_data_complete", "analytics_complete"]
        row["tradable"] = all(row[c] for c in checks)
        row["excluded_by"] = next((c for c in checks if not row[c]), "")
        rows[s] = row
    out = pd.DataFrame(rows).T
    out.insert(0, "ticker", market.tickers().reindex(out.index))
    return out


def trading_universe(market: MarketData) -> pd.Index:
    s = screen(market)
    return pd.Index(s.index[s["tradable"].astype(bool)])


def blocked_symbols(market: MarketData) -> frozenset:
    """Everything outside the trading universe, for BacktestConfig(blocked_symbols=...)."""
    return frozenset(market.symbols.difference(trading_universe(market)))
