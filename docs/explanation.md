# Assumptions and implementation choices

This document explains how the backtest of the credit portfolio (`docs/combined_portfolio.md`) treats the data,
applies the trading rules and measures performance, and why. Where the project statement leaves a choice open,
the choice and its reason are stated; where a choice affects results, its effect and the test that checks it are
given.

## 1. Data and calendar

| Topic | Treatment | Reason |
|---|---|---|
| Instruments | Only ETFs in the symbology file; other instruments are dropped from every file. | Project statement, section 2. |
| Calendar | Dates present in both the EOD and 3PM files. Six EOD-only dates (Columbus Day and Veterans Day, bond-market holidays) are dropped. 1,699 trading days from 2020-01-02 to 2026-10-23. | Statement, section 2: remove extra holidays and align the files. |
| Missing 3PM price | The position is held: it cannot be bought or sold that day. The decision price is the 3PM `last`, or the bid/ask mid when `last` is missing (0.9% of rows). | No price means no order can be decided. The median gap between `last` and the close is about 4bp. |
| Missing close | The position is marked at the last valid close, and no fill can occur. | No execution price exists. |
| Missing analytics | Yield, duration and DV01 values outside plausible ranges are set to missing (durations above 50 or below 0, negative DV01s); strategies bridge short gaps by forward-filling a few days or skip the fund that day. | The supplied fields contain bad prints (e.g. a Treasury ETF yield of 10.1%). |
| Imputation | None. No price, distribution, split or analytics value is filled in. | Instructor guidance: filter the universe rather than impute. |

## 2. Corporate actions

- **Timing.** Events take effect on `ex_date_adj`; an ex-date on a dropped holiday rolls to the next trading day.
  Decisions see only events with `declared_date` on or before the decision date.
- **Cash distributions** (income, capital gains, special cash, return of capital) are paid per share held at the
  previous close; short positions pay them. Omitted, cancelled and discontinued records are ignored; exact
  duplicate rows are dropped.
- **Splits** multiply the share count by the split ratio and are never booked as cash.
- **Total return** used for signals is `(split ratio x close + cash) / previous close - 1`, which pays cash once per
  pre-split share, exactly as the portfolio ledger does. An independent recomputation of PnL from positions x total
  returns matches the ledger to within $1e-8 on every day.
  Test: `tests/test_backtester.py::TestCorporateActionsInPnL`.

## 3. Universe: 40 ETFs

**Step 1: complete corporate-action records (213 -> 46).** The supplied dividend file has almost no cash records
for most ETFs between December 2024 and July 2025, and two reverse splits (BBAG, USFR) are not recorded. Because PnL
is booked from recorded events, a held fund would book a false loss of about a month of income for each missing
distribution, or a false doubling for an unrecorded split. For example, holding $10MM of USFR would book +$10.0MM on
2022-03-24, and $10MM of BIL would book -$32,806 on each of three days in 2025. ETFs with a missing record in the gap
months, or an unrecorded split, are excluded for the whole sample (167 ETFs). Within each bucket, funds with complete
and incomplete records earned similar returns before the gap, so the rule does not select on performance.
Details: `docs/data_gap.md`. Tests: `tests/test_data_quality.py`.

**Step 2: tradability screen (46 -> 40).** An ETF must have:

| Check | Threshold | Excluded |
|---|---|---|
| Liquidity | Median daily dollar volume of at least $5MM | EUHY, ISHG, SCHJ, EMHY |
| Price data | Close, positive volume and 3PM price on at least 99% of days since listing | none beyond the above |
| Analytics | Yield, duration and DV01 on at least 95% of days since listing | FLOT, BND |
| Recent data | Data to within 5 days of the sample end | none beyond step 1 |

- **Why $5MM:** it sits in a clear gap. The excluded funds are all below $2.6MM; the next funds up trade $5.6MM and
  $9.9MM. A $10MM cutoff would remove two more (38 ETFs).
- **Why 95% for analytics:** the strategies hedge with duration and DV01 and rank on yield-based spreads. BND trades
  heavily but has a 17% gap in those fields.
- **Delistings:** no ETF in the file actually delists; two lose their 3PM data (PHB, GBF) and both already fail step 1.
  Excluding them avoids positions that could not be closed.
- **Point in time:** both steps use the whole sample. They filter on the integrity and tradability of the supplied
  data, not on returns. Every hedge ETF (SHY, IEI, IEF, TLH, TLT) and every fund the strategies name remains.

Details and sensitivity: `docs/universe.md`. Tests: `tests/test_universe_screen.py`.

## 4. Information at decision time

- Orders for day T are decided at 3:45PM from EOD data through T-1, the day-T 3PM snapshot, and corporate actions
  declared by T. The day-T close and volume reach only the execution and portfolio code.
- **Components 1-3** (volatility-managed credit, value core with duration dial, residual reversion) decide inside the
  backtester's decision context, which exposes only that information. Tests corrupt every value from day T onward and
  check that no decision through T changes; a control strategy that reads the day-T close fails the same test.
  Tests: `tests/test_hedged_credit.py::TestNoLookahead`, `tests/test_combined.py::test_no_lookahead`,
  `tests/test_lookahead.py`, `tests/test_credit_core.py`.
- **Components 4-5** (HY and IG hazard curves) compute their weights for each date from data through T-1: signals
  are lagged one day and hedge ratios use durations through T-1. The weights are passed to the same backtester, which
  supplies fills, costs, corporate actions and the gross checks. The decision-context guard does not cover this step;
  the lags are explicit in the code and each signal has a corruption test in `tests/test_research.py`.

## 5. Execution and capital

| Rule | Implementation |
|---|---|
| Fill | Market-on-close at the day-T official close |
| Volume cap | Filled quantity = sign x min(\|order\|, floor(3% x day-T volume)); zero or missing volume means no fill |
| Unfilled quantity | Cancelled; the strategy re-targets the next day |
| Shares | Whole shares, truncated toward zero |
| Cost | $0.0035 per share actually traded, on buys and sells and on every leg including hedges |
| Capital | $10MM, fixed; daily return = PnL / $10MM, no compounding |
| Gross exposure | Sized to $57MM at 3PM prices, a $3MM buffer below the $60MM cap for moves between 3PM and the close (it covers a 5.3% move of the whole book). Sizing assumes the worst case: orders that increase gross fill fully and orders that reduce it do not. |
| Gross cap | Gross above $60MM after the close is flagged. It never happens for the portfolio (maximum $37.2MM). |

Commission reconciles exactly to $0.0035 x filled shares ($92,743.17 over the sample).

## 6. Risk and performance measures

- **DV01** = sum over positions of shares x the `dv01` field / 100, in dollars per 1bp fall in yields, longs
  positive. A fund whose field is never populated would count as zero; every fund in the universe has it throughout.
  The field values the floating-rate loan funds (BKLN, SRLN) at about 3.6 years of duration, so the reported DV01
  slightly overstates the book's rate exposure where component 1 hedges them at 0.25 years.
- **Required metrics** follow section 5 of the statement: annualized PnL = 252 x mean daily PnL; Sharpe =
  sqrt(252) x mean / standard deviation of daily returns with ddof = 1 and r_f = 0; maximum dollar and percentage
  drawdown from the running maximum including the starting $10MM. Every trading day is included, also days before a
  component starts trading.
- **Sharpe net of financing (supplementary).** With r_f = 0 and no financing cost, the whole yield of a net-long book
  counts as excess return: a T-bill ETF, which earns only the risk-free rate, scores a project-formula Sharpe far above
  1. The backtest therefore also reports a Sharpe that charges the T-bill rate (SHV's yield, lagged one day) on the
  book's net dollar exposure. The portfolio's net exposure averages $2.2MM, so the two are 1.40 and 1.14. Any Sharpe
  above 1 was audited before being reported (`docs/combined_portfolio.md`, section 6).
  Test: `tests/test_performance.py::TestNetOfFinancing`.

## 7. Portfolio construction choices

| Choice | Value | Reason | Effect / check |
|---|---|---|---|
| Combination | Five components, one-fifth each, weights added and traded as one book | No estimated weights; shared positions (HYG, Treasury hedges) net before trading | Engine Sharpe 1.40 against 1.33 from averaging the components' separate PnLs |
| Size | One-fifth each (shares sum to 1) | Simplest; Sharpe does not change with scale | Average gross $26MM; at 1.5x the Sharpe is 1.39 with $55.4MM peak gross |
| Rebalance band | One 10% band on the whole book (L1 change relative to its gross); the components' own bands are switched off inside the book | Cuts turnover; a component's own band would read the whole book's positions | 467 trading days; costs $93k over the sample |
| Loan-fund duration in component 1 | 0.25 years, not the data's ~3.6 | Floating-rate loans reset about quarterly, so they carry little rate risk | Hedge for $1MM of BKLN is about $130k of SHY instead of about $1.2MM of SHY and IEI |
| Volatility reference in component 1 | Median of past volatility, including the 40 days before the first trade | Trading starts a week before the March 2020 crash; without that history the timing switches on after the trough | Without it: component Sharpe 0.62, drawdown 39.2%; with it: 0.93, 9.9% |
| Value core size | $10MM notional before its Treasury hedge | One unit of capital, as designed for that strategy | Hedge roughly doubles its gross |
| Residual reversion | One factor (126-day PCA), 60-day residual window, entry at an s-score of 1.25, exit at 0 | The settings chosen for this strategy by walk-forward selection | The three-factor default loses money on this universe (Sharpe -0.32) |
| Hazard-curve holds | 60 days (HY), 20 days (IG) | The holding periods under which these books were first measured | |
| Settings fixed in advance | Each component's settings were fixed before combinations were compared | Limits fitting to the sample | Robustness of component 1 across 9 settings: Sharpe 0.83-1.01 |

## 8. Limitations to note

1. **The supplied dividend file is incomplete** for December 2024 to July 2025, and two reverse splits are missing;
   the affected ETFs are excluded rather than repaired (`docs/data_gap.md`).
2. **The universe filters use the full sample.** The statement asks that universe filters use only data available
   when applied; these filters are on data integrity and tradability, not on performance, and are stated as such.
3. **The project Sharpe rewards net-long carry.** Under r_f = 0 a levered T-bill position would score very highly
   while earning only the risk-free rate; the net-of-financing figure is reported alongside for that reason.
4. **Components 4-5 are not run through the decision-context guard** (section 4); their lags are explicit and
   tested at the signal level.
5. **All results are in-sample.** No out-of-sample period is defined by the statement.
