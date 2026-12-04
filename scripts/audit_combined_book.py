"""Audit of the chosen portfolio, required because its Sharpe is above 1.

    python scripts/audit_combined_book.py

Portfolio C from scripts/strategy_selection.py (volatility-managed credit + value core with duration dial +
residual reversion + HY hazard edge + IG hazard edge), one-fifth each, traded as one book on the 40-ETF universe.
Components are built with strategy_selection.candidate_factories, so this is exactly the book that was selected.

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
  8. Rates against credit: PnL explained by the book's interest-rate exposure (DV01 x the day's Treasury yield
     change, taken from IEF), and the Sharpe with that part removed. The duration dial keeps rate risk on purpose.
  9. PnL by component: each component's share of the book on every trading decision x the funds' total returns.
Writes results/portfolio_c/audit/*.csv and prints a summary.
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

from strategy_selection import CHOSEN, PORTFOLIOS, candidate_factories  # noqa: E402

market, FACTORIES = candidate_factories(as_sleeves=True)  # loads the market (40-ETF universe)

from src.backtester import Backtester  # noqa: E402
from src.config import BacktestConfig  # noqa: E402
from src.data_quality import clean_analytics  # noqa: E402
from src.performance import bill_rate_from_market, financing_charge, sharpe_ratio  # noqa: E402
from src.research.universe import bucket_of  # noqa: E402
from src.strategies.combined import CombinedBook  # noqa: E402

OUT = ROOT / "results" / "portfolio_c" / "audit"
CAP = 1e7


class RecordingBook(CombinedBook):
    """CombinedBook that keeps each component's weights as of the last trade (the book holds between trades)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.held_sleeves: dict[pd.Timestamp, pd.DataFrame] = {}
        self._current = None

    def generate_targets(self, ctx):
        out = super().generate_targets(ctx)
        if out.notna().any():  # a trade: the book moves to this day's sleeve weights
            self._current = self.last_sleeve_weights.copy()
        if self._current is not None:
            self.held_sleeves[ctx.date] = self._current
        return out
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
    names = PORTFOLIOS[CHOSEN]
    book = RecordingBook({n: (FACTORIES[n](), 1.0 / len(names)) for n in names})
    print(f"{CHOSEN}, {1 / len(names):.0%} each")
    res = Backtester(market, book, config, record_orders=True, record_targets=True).run()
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

    # ------------------------------------------------------------------ 8. rates against credit
    section("8. Rates against credit")
    ief = market.symbol_for("IEF")
    dur_ief = market.eod["duration"][ief].ffill().shift(1)
    dy_bp = -tr[ief] / dur_ief * 1e4  # Treasury yield change implied by IEF's return, bp
    dv01 = d["dv01"].shift(1).fillna(0.0)  # $ per -1bp, long positive, held over day t
    rates_pnl = (-dv01 * dy_bp).fillna(0.0)  # yields up -> a long-duration book loses
    credit_pnl = d["pnl"] - rates_pnl
    print(f"book DV01: average {d['dv01'].mean():,.0f} $/bp, average absolute {d['dv01'].abs().mean():,.0f}, "
          f"range {d['dv01'].min():,.0f} to {d['dv01'].max():,.0f}")
    print(f"PnL explained by rates (DV01 x IEF-implied yield change): ${ann(rates_pnl):,.0f}k a year "
          f"of ${ann(d['pnl']):,.0f}k ({rates_pnl.sum() / d['pnl'].sum():.0%})")
    print(f"Sharpe of the book {sharpe:.3f}; with the rates part removed {sharpe_ratio(credit_pnl / CAP):.3f}; "
          f"of the rates part alone {sharpe_ratio(rates_pnl / CAP):.3f}")
    print(f"correlation of daily PnL with IEF's return: {d['pnl'].corr(tr[ief]):.3f}")
    print("rates PnL by year ($k):", (rates_pnl.groupby(rates_pnl.index.year).sum() / 1e3).round(0).to_dict())
    print("  (The DV01 field values the loan funds at the data's ~3.6-year duration; component 1 hedges them as "
          "0.25 years, so the book's DV01, and this estimate, overstate its rate exposure slightly.)")

    # ------------------------------------------------------------------ 9. PnL by component
    section("9. PnL by component")
    G = config.gmv_target
    dates = market.dates
    comp = {}
    for k in names:
        w = pd.DataFrame({t: sw[k] for t, sw in book.held_sleeves.items()}).T.reindex(dates).ffill().fillna(0.0)
        dollars = w * G  # $ target per symbol, held from the close of the decision day
        comp[k] = (dollars.shift(1) * tr).sum(axis=1)  # earns the next day's total return
    comp = pd.DataFrame(comp)
    explained = comp.sum(axis=1)
    actual = fund_pnl.sum(axis=1)  # PnL before costs
    print(f"sum of components ${explained.sum():,.0f} against the book's PnL before costs ${actual.sum():,.0f} "
          f"(difference from fills, whole shares and price moves between 3PM and the close)")
    rows = {}
    for k in names:
        s = comp[k]
        rows[k] = {"total_pnl_k": s.sum() / 1e3, "share_of_total": s.sum() / explained.sum(),
                   "sharpe_inside_book": sharpe_ratio(s / CAP),
                   "pnl_2020_22_k": s[s.index.year <= 2022].sum() / 1e3, "pnl_2023_26_k": s[s.index.year >= 2023].sum() / 1e3}
    by_comp = pd.DataFrame(rows).T
    print(by_comp.round(2).to_string())
    print("component PnL by year ($k):\n", (comp.groupby(comp.index.year).sum() / 1e3).round(0).T.to_string())
    print("correlation of component PnL, excluding 2020:\n", comp[comp.index.year != 2020].corr().round(2).to_string())
    by_comp.to_csv(OUT / "pnl_by_component.csv")
    pd.DataFrame({"rates_pnl": rates_pnl, "credit_pnl": credit_pnl, "pnl": d["pnl"]}).to_csv(OUT / "rates_vs_credit.csv")


if __name__ == "__main__":
    main()
