"""Audit of the combined book (docs/combined_portfolio.md, run A), required because its Sharpe is above 1.

    python scripts/audit_combined_book.py

Checks
  1. PnL identity and attribution: pnl = price PnL + distributions - costs; PnL by fund recomputed independently
     from positions x total returns; PnL by bucket (credit funds, Treasury hedges).
  2. Returns against yields: ex-ante carry of the held book from the funds' yield fields, and distributions
     received or paid per fund against its yield field.
  3. Return distribution: moments, autocorrelation, and Sharpe at daily, weekly and monthly frequency plus the
     Lo (2002) autocorrelation-adjusted annual Sharpe. Stale ETF prices would make daily returns autocorrelated
     and the daily Sharpe too high.
  4. Worst and best days: which funds drove them, and whether a data event (distribution, split, missing or stale
     close, large one-day fund return) falls on that fund and day.
  5. Concentration: share of PnL from the best days, Sharpe without the best/worst days, Sharpe by year.
  6. Data behind the holdings: position-days on missing or stale closes, large one-day returns of held funds.
  7. Execution: commission against filled shares, unfilled share of target gross.
Writes results/combined/audit/*.csv and prints a summary.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "audit"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from combined_portfolio import hy_raw_edge, ig_carry_rolldown, loans_vs_hyg, lookup, market  # noqa: E402
from src.backtester import Backtester  # noqa: E402
from src.config import BacktestConfig  # noqa: E402
from src.data_quality import clean_analytics  # noqa: E402
from src.performance import bill_rate_from_market, financing_charge, sharpe_ratio  # noqa: E402
from src.research.universe import bucket_of  # noqa: E402
from src.strategies.combined import CombinedBook  # noqa: E402
from src.strategies.vol_managed import VolManagedCredit  # noqa: E402

OUT = ROOT / "results" / "combined" / "audit"
CAP = 1e7
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", "{:,.3f}".format)


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def lo_adjusted_sharpe(r: pd.Series, q: int = 252, lags: int = 10) -> tuple[float, list[float]]:
    """Lo (2002): SR_annual = SR_daily x q / sqrt(q + 2 sum_{k<q} (q-k) rho_k), rho_k taken as 0 beyond `lags`."""
    r = r.dropna()
    rho = [float(r.autocorr(k)) for k in range(1, lags + 1)]
    denom = q + 2 * sum((q - k) * rk for k, rk in enumerate(rho, start=1))
    return float(r.mean() / r.std(ddof=1) * q / np.sqrt(denom)), rho


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    config = BacktestConfig()
    sleeves = {
        "vol_managed": (VolManagedCredit(), 0.25), "loans": (lookup("loans20", loans_vs_hyg(20)), 0.25),
        "hy_edge": (lookup("hy60", hy_raw_edge(60)), 0.25), "ig_carry": (lookup("ig20", ig_carry_rolldown(20)), 0.25),
    }
    res = Backtester(market, CombinedBook(sleeves), config, record_orders=True, record_targets=True).run()
    d, pos = res.daily, res.positions
    tick = market.tickers()
    close = market.eod["close"]
    tr = market.total_return
    held = pos.shift(1).fillna(0.0)  # shares held over day t (after the close of t-1)
    held_val = held * close.ffill().shift(1)  # $ held over day t
    sharpe = sharpe_ratio(d["pnl"] / CAP)
    print(f"Combined book: {len(d)} days, Sharpe {sharpe:.3f}, total PnL ${d['pnl'].sum():,.0f}")

    # ------------------------------------------------------------------ 1. identity and attribution
    section("1. PnL identity and attribution")
    ident = (d["pnl"] - (d["price_pnl"] + d["dividends"] - d["costs"])).abs().max()
    fund_pnl = (held_val * tr).where(held_val != 0, 0.0)
    recomputed = fund_pnl.sum(axis=1) - d["costs"]
    print(f"max |pnl - (price PnL + distributions - costs)|: ${ident:.2e}")
    print(f"max |pnl - (positions x total return - costs)|: ${(d['pnl'] - recomputed).abs().max():.2e}"
          f"  (independent recomputation by fund)")
    print(f"totals: price PnL ${d['price_pnl'].sum():,.0f}, distributions ${d['dividends'].sum():,.0f}, "
          f"costs ${d['costs'].sum():,.0f}")
    by_fund = fund_pnl.sum().rename(index=tick)
    by_fund = by_fund[by_fund != 0]
    bucket = bucket_of(by_fund.index)
    print("PnL by bucket ($k):", (by_fund.groupby(bucket).sum() / 1e3).round(0).to_dict())
    top = by_fund.reindex(by_fund.abs().sort_values(ascending=False).index)
    print("largest fund contributions ($k):", (top.head(12) / 1e3).round(0).to_dict())
    top.rename("pnl_usd").to_csv(OUT / "pnl_by_fund.csv")

    # ------------------------------------------------------------------ 2. yields
    section("2. Returns against yields")
    y = clean_analytics(market.eod)["yield"].ffill(limit=5) / 100.0
    carry = (held_val * y.shift(1)).sum(axis=1) / 252  # ex-ante carry from yields known at the decision
    long_carry = (held_val.clip(lower=0) * y.shift(1)).sum(axis=1) / 252
    short_carry = (held_val.clip(upper=0) * y.shift(1)).sum(axis=1) / 252
    ann = lambda s: 252 * s.mean() / 1e3  # noqa: E731
    print(f"ex-ante carry from yield fields, $k a year: net {ann(carry):,.0f} "
          f"(long legs {ann(long_carry):,.0f}, short legs {ann(short_carry):,.0f})")
    print(f"realised, $k a year: net PnL {ann(d['pnl']):,.0f}, distributions {ann(d['dividends']):,.0f}, "
          f"price PnL {ann(d['price_pnl']):,.0f}")
    bill = bill_rate_from_market(market)
    fin = financing_charge(d["long_mv"] + d["short_mv"], bill, 252)
    print(f"average net $ exposure ${(d['long_mv'] + d['short_mv']).mean() / 1e6:,.2f}MM; financing charge "
          f"${ann(fin):,.0f}k a year; Sharpe net of financing {sharpe_ratio((d['pnl'] - fin) / CAP):.3f}")
    divs = (held * market.cash_dividend).rename(columns=tick)
    avg_abs = held_val.abs().mean().rename(index=tick)
    inc = pd.DataFrame({
        "avg_abs_position_mm": avg_abs / 1e6,
        "distributions_k_per_year": divs.sum() / (len(d) / 252) / 1e3,
        "income_yield_on_position_pct": 100 * (divs.sum() / (len(d) / 252)) / (held_val.mean().rename(index=tick)),
        "median_yield_field_pct": 100 * y.where(held_val != 0).median().rename(index=tick),
    })
    inc = inc[inc["avg_abs_position_mm"] > 0.5].sort_values("avg_abs_position_mm", ascending=False)
    print("distributions per fund against its yield field (funds with > $0.5MM average position):")
    print(inc.round(2).to_string())
    inc.to_csv(OUT / "income_vs_yield.csv")

    # ------------------------------------------------------------------ 3. distribution
    section("3. Return distribution")
    active = d.index >= d.index[(d["pnl"] != 0).argmax()]
    r = (d["pnl"] / CAP)[active]
    lo, rho = lo_adjusted_sharpe(r)
    wk, mo = d["pnl"].resample("W-FRI").sum(), d["pnl"].resample("ME").sum()
    dist = {
        "daily mean (bp)": 1e4 * r.mean(), "daily sd (bp)": 1e4 * r.std(), "skew": r.skew(),
        "excess kurtosis": r.kurt(), "share of positive days": (r > 0).mean(),
        "Sharpe, daily x sqrt(252), active days": sharpe_ratio(r),
        "Sharpe, weekly x sqrt(52)": np.sqrt(52) * wk.mean() / wk.std(),
        "Sharpe, monthly x sqrt(12)": np.sqrt(12) * mo.mean() / mo.std(),
        "Sharpe, Lo-adjusted (10 lags)": lo,
    }
    for k, v in dist.items():
        print(f"  {k:42s} {v:8.3f}")
    print("  autocorrelation of daily returns, lags 1-5:", [round(x, 3) for x in rho[:5]],
          f" (2 standard errors: {2 / np.sqrt(len(r)):.3f})")
    pd.Series(dist).to_csv(OUT / "distribution.csv")

    # ------------------------------------------------------------------ 4. worst and best days
    section("4. Worst and best days")
    split = market.split_ratio
    big_move = tr.abs() > 0.03
    stale = (market.eod["volume"].fillna(0) <= 0) | close.isna()
    rows = []
    for kind, dates in (("worst", d["pnl"].nsmallest(10).index), ("best", d["pnl"].nlargest(10).index)):
        for t in dates:
            contrib = fund_pnl.loc[t]
            contrib = contrib[contrib != 0]
            lead = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(3)
            flags = []
            for s in lead.index:
                if market.cash_dividend.at[t, s] != 0:
                    flags.append(f"{tick[s]} distribution")
                if split.at[t, s] != 1:
                    flags.append(f"{tick[s]} split")
                if stale.at[t, s]:
                    flags.append(f"{tick[s]} no close/volume")
                if big_move.at[t, s]:
                    flags.append(f"{tick[s]} {100 * tr.at[t, s]:+.1f}%")
            rows.append({
                "kind": kind, "date": t.date(), "pnl_k": d.at[t, "pnl"] / 1e3,
                "top_funds_k": ", ".join(f"{tick[s]} {v / 1e3:+.0f}" for s, v in lead.items()),
                "flags": "; ".join(flags) or "-",
            })
    days = pd.DataFrame(rows)
    print(days.to_string(index=False))
    days.to_csv(OUT / "worst_best_days.csv", index=False)

    # ------------------------------------------------------------------ 5. concentration
    section("5. Concentration")
    pnl = d["pnl"]
    n = len(pnl)
    k1 = max(1, int(0.01 * n))
    trim = pnl.drop(pnl.nlargest(k1).index.union(pnl.nsmallest(k1).index))
    print(f"share of total PnL from the 10 best days: {pnl.nlargest(10).sum() / pnl.sum():.1%}; "
          f"from the 10 worst: {pnl.nsmallest(10).sum() / pnl.sum():.1%}")
    print(f"Sharpe without the best and worst 1% of days ({k1} each): {sharpe_ratio(trim / CAP):.3f}")
    print(f"Sharpe without the 10 best days: {sharpe_ratio(pnl.drop(pnl.nlargest(10).index) / CAP):.3f}")
    yr = pnl.groupby(pnl.index.year)
    by_year = pd.DataFrame({"pnl_k": yr.sum() / 1e3, "sharpe": yr.apply(lambda s: sharpe_ratio(s / CAP))})
    print("by year:\n", by_year.round(2).T.to_string())
    print("Sharpe leaving out one year at a time:",
          {int(y_): round(sharpe_ratio(pnl[pnl.index.year != y_] / CAP), 2) for y_ in yr.groups})
    by_year.to_csv(OUT / "by_year.csv")

    # ------------------------------------------------------------------ 6. data behind the holdings
    section("6. Data behind the holdings")
    held_mask = held != 0
    stale_days = (held_mask & stale).sum().rename(index=tick)
    print(f"position-days held: {int(held_mask.sum().sum())}; on a missing close or zero volume: "
          f"{int(stale_days.sum())}", stale_days[stale_days > 0].to_dict())
    unchanged = held_mask & (close.diff() == 0) & (market.eod["volume"].fillna(0) < 1000)
    print(f"position-days on an unchanged close with volume < 1,000 shares: {int(unchanged.sum().sum())}")
    moves = (held_mask & big_move).stack()
    moves = moves[moves]
    mv = pd.DataFrame([{"date": t.date(), "fund": tick[s], "total_return_pct": 100 * tr.at[t, s],
                        "pnl_k": fund_pnl.at[t, s] / 1e3, "distribution": market.cash_dividend.at[t, s]}
                       for t, s in moves.index])
    if len(mv):
        out2020 = mv[pd.to_datetime(mv["date"]).dt.year != 2020]
        print(f"held fund-days with |total return| > 3%: {len(mv)} ({len(out2020)} outside 2020)")
        print(mv.sort_values("pnl_k", key=abs, ascending=False).head(12).to_string(index=False))
        mv.to_csv(OUT / "large_moves.csv", index=False)

    # ------------------------------------------------------------------ 7. execution
    section("7. Execution")
    o = res.orders
    filled = o["filled_quantity"].abs().sum()
    print(f"commission ${d['costs'].sum():,.2f} against 0.0035 x filled shares ${0.0035 * filled:,.2f}")
    tgt = res.targets.reindex(columns=market.symbols).fillna(0.0)
    miss = ((pos - tgt).abs() * close).sum(axis=1) / (tgt.abs() * close).sum(axis=1).replace(0, np.nan)
    print(f"unfilled share of target gross: median {miss.median():.2%}, 90th percentile {miss.quantile(0.9):.2%}, "
          f"max {miss.max():.2%}")
    print(f"days above the $60MM cap: {int(d['gmv_breach'].sum())}; max gross ${d['gmv'].max() / 1e6:,.1f}MM")


if __name__ == "__main__":
    main()
