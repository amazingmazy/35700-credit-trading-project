"""Gaps in the supplied distribution file: detection, the clean-universe exclusion list, and imputation.

The supplied `etf_dividends_splits` file is missing most cash distributions from Dec 2024 to Jul 2025
(about 42 funds have a record in each of Feb-Jul 2025 against about 205 in a normal month). Prices still drop
on the ex-dates, so a held fund books a false loss of about one month's income each month.

Two treatments are offered:
  * exclusion_list(): Michael's rule (port_strats branch, src/data_quality.py). A month is a gap month when
    fewer than 90% as many funds have a cash record as in the same month a year earlier and the shortfall is
    at least 10% of the universe. A fund is excluded if it paid in that month a year earlier and has no record
    in the gap month, or if it has an unrecorded split. On the supplied data: 167 excluded, 46 clean.
  * impute_distributions(): repairs the gap instead. Every regular-income record a fund had in the matching
    month one year earlier is carried forward 12 months (snapped to the next trading date) unless the fund
    already has a record within +/-10 days of that date. The amount is the median of the fund's last three
    recorded regular-income distributions before the imputed date. Rows are flagged inferred=True.
    validate_imputation() measures the method on a year whose records are complete.

Both are data repairs/filters built from the whole file, not trading signals. They are not point-in-time:
the gap is identified with hindsight, the same way a corrected vendor file would be.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CASH_GAP_RATIO = 0.90
MIN_SHORTFALL_FRACTION = 0.10
MATCH_DAYS = 10            # an existing record within this many calendar days means "not missing"
AMOUNT_LOOKBACK = 3        # median of this many prior regular distributions
INCOME_TYPES = frozenset({"Income", "Regular Cash", "Interim", "Daily Accrual"})
RAW_COLUMNS = ["symbol", "declared_date", "ex_date", "record_date", "payable_date",
               "dividend_amount", "dividend_frequency", "dividend_type", "ex_date_adj", "inferred"]


# ------------------------------------------------------------------ detection (Michael's rule)
def monthly_payers(cash_dividend: pd.DataFrame) -> pd.DataFrame:
    paid = cash_dividend.ne(0.0) & cash_dividend.notna()
    by_month = paid.groupby(cash_dividend.index.to_period("M")).any()
    months = pd.period_range(by_month.index.min(), by_month.index.max(), freq="M")
    return by_month.reindex(months, fill_value=False)


def gap_months(payers: pd.DataFrame, ratio: float = CASH_GAP_RATIO,
               min_shortfall_fraction: float = MIN_SHORTFALL_FRACTION) -> pd.PeriodIndex:
    n = payers.sum(axis=1)
    prev = n.shift(12)
    is_gap = prev.gt(0) & n.lt(ratio * prev) & (prev - n).ge(min_shortfall_fraction * payers.shape[1])
    if len(is_gap):
        is_gap.iloc[-1] = False            # last month may be partial
    return payers.index[is_gap.to_numpy()]


def exclusion_list(cash_dividend: pd.DataFrame, split_symbols=()) -> pd.Index:
    """Symbols with a missing record in a gap month (paid a year earlier, none now) or an unrecorded split."""
    payers = monthly_payers(cash_dividend)
    gaps = gap_months(payers)
    missing = (payers.shift(12, fill_value=False) & ~payers).loc[gaps]
    bad = missing.any(axis=0)
    out = set(bad[bad].index) | set(split_symbols)
    return pd.Index(sorted(out))


# ------------------------------------------------------------------ imputation
def _regular(ca: pd.DataFrame) -> pd.DataFrame:
    """Recorded (not inferred) regular-income cash rows with an effective trading date."""
    ok = (ca["kind"] == "cash") & ca["dividend_type"].isin(INCOME_TYPES) & ca["trade_date"].notna()
    if "inferred" in ca:
        ok &= ~ca["inferred"].astype(bool)
    return ca[ok & ca["dividend_amount"].gt(0)]


def impute_distributions(ca: pd.DataFrame, dates: pd.DatetimeIndex, target_months: pd.PeriodIndex) -> pd.DataFrame:
    """Raw-schema rows for regular distributions missing in `target_months`.

    ca: built corp-action table (needs symbol, kind, dividend_type, dividend_amount, ex_date_adj, trade_date).
    """
    reg = _regular(ca)
    all_cash = ca[(ca["kind"] == "cash") & ca["trade_date"].notna()]
    targets = set(target_months)
    src_months = {m - 12 for m in targets}
    rows = []
    for sym, src in reg[reg["trade_date"].dt.to_period("M").isin(src_months)].groupby("symbol"):
        own_all = all_cash.loc[all_cash["symbol"] == sym, "ex_date_adj"]
        own_reg = reg[reg["symbol"] == sym].sort_values("trade_date")
        for r in src.itertuples():
            target = pd.Timestamp(r.ex_date_adj) + pd.DateOffset(years=1)
            k = dates.searchsorted(target)
            if k >= len(dates):
                continue
            d = dates[k]
            if d.to_period("M") not in targets:
                continue
            if (own_all.sub(d).abs() <= pd.Timedelta(days=MATCH_DAYS)).any():
                continue                                        # already recorded
            prior = own_reg.loc[own_reg["trade_date"] < d, "dividend_amount"].tail(AMOUNT_LOOKBACK)
            if prior.empty:
                continue
            rows.append({"symbol": sym, "declared_date": d - pd.Timedelta(days=7), "ex_date": d, "record_date": d,
                         "payable_date": d + pd.Timedelta(days=5), "dividend_amount": float(prior.median()),
                         "dividend_frequency": "Imputed", "dividend_type": "Income", "ex_date_adj": d,
                         "inferred": True})
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def validate_imputation(ca: pd.DataFrame, dates: pd.DatetimeIndex, months: pd.PeriodIndex,
                        tol_days: int = 5) -> dict:
    """Pretend `months` are missing (complete in reality), impute them, and score against the real records."""
    reg = _regular(ca)
    actual = reg[reg["trade_date"].dt.to_period("M").isin(set(months))]
    held_out = ca.drop(index=actual.index)
    imp = impute_distributions(held_out, dates, months)
    matched, date_err, amt_err = 0, [], []
    used = set()
    for a in actual.itertuples():
        cand = imp[(imp["symbol"] == a.symbol)]
        if cand.empty:
            continue
        gap = (cand["ex_date_adj"] - a.trade_date).abs()
        j = gap.idxmin()
        if gap[j] <= pd.Timedelta(days=tol_days) and j not in used:
            used.add(j)
            matched += 1
            date_err.append(abs(int(dates.get_indexer([cand.loc[j, "ex_date_adj"]])[0] - dates.get_loc(a.trade_date))))
            amt_err.append(abs(cand.loc[j, "dividend_amount"] / a.dividend_amount - 1))
    return {
        "months": f"{months[0]}..{months[-1]}", "actual_records": len(actual), "imputed_records": len(imp),
        "recall": matched / max(len(actual), 1), "precision": len(used) / max(len(imp), 1),
        "median_date_error_days": float(np.median(date_err)) if date_err else np.nan,
        "share_exact_date": float(np.mean(np.array(date_err) == 0)) if date_err else np.nan,
        "median_abs_amount_error": float(np.median(amt_err)) if amt_err else np.nan,
        "p90_abs_amount_error": float(np.quantile(amt_err, 0.9)) if amt_err else np.nan,
    }
