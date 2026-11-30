# Credit ETF strategy: a diversified book of four credit components

**Summary.** The strategy combines four credit trades in one book: a volatility-managed, rates-hedged long credit
position, and three relative-value trades (loans against high yield, high-yield funds against a fitted hazard
curve, and investment-grade carry and roll-down). Each component on its own earns a Sharpe ratio of 0.2 to 0.9.
Their returns are close to uncorrelated outside the 2020 crash, so together, a quarter each and traded as a single
book, they earn a **Sharpe ratio of 1.11 after transaction costs** (1.03 after adjusting for the autocorrelation
of daily returns), with a **maximum drawdown of 5.1%**. The return reconciles to the carry implied by the yields of
the funds held (section 5).

**Conventions.** Full sample 2020-01-02 to 2026-10-23 (1,699 trading days); every result is in-sample. Sharpe is
the project formula, after transaction costs: sqrt(252) x mean(r_T) / sd(r_T), r_T = PnL_T / $10MM, r_f = 0,
ddof = 1, every trading day included, also days before a component starts trading. "Net of financing" additionally
charges the T-bill rate (SHV yield, lagged one day) on the book's net dollar exposure. Sub-period figures are
slices of the full-sample run. The standard error of a Sharpe ratio over this sample is about 0.39.

**Universe.** 46 ETFs with complete dividend and split records. The remaining 167 ETFs in the supplied file have
missing distribution records (December 2024 to July 2025) or unrecorded reverse splits, which would book false
losses or gains, and are excluded for the whole sample.

## 1. The four components

| # | Component | Credit idea | Position | Holding period |
|---|---|---|---|---|
| 1 | Volatility-managed credit | Credit spread premium; credit volatility clusters and large losses follow high volatility | Long 8 liquid credit ETFs (HYG, JNK, USHY, BKLN, SRLN, LQD, VCIT, EMB), rates-hedged with Treasury ETFs, sized by volatility | Rebalanced when the book moves more than 10% |
| 2 | Loans vs high yield | Seniority: loans recover more in default (assumed 80% against 40%), so their implied hazard rate h = s / (1 - R) should track high yield's | BKLN and SRLN against HYG, position = clip(z, -3, 3) / 3 of the trailing 120-day z-score of log(h_loan / h_HYG), rates-hedged | 20 days |
| 3 | High-yield hazard curve | Funds whose spread sits above a fitted curve are cheap | Six HY funds ranked on g-spread minus a two-term Nelson-Siegel curve fitted across them; long above, short below, rates-hedged | 60 days |
| 4 | IG carry and roll-down | Spread carry plus roll-down along the spread curve, per year of duration | Long short-maturity IG (SPSB, IGSB, SCHJ, VCSH), short long-maturity IG (VCLT, SPLB, LQD, IGLB), Treasury hedge | 20 days |

**Rates hedge (all components).** Each fund position is hedged with the two Treasury ETFs (SHY, IEI, IEF, TLH,
TLT) whose durations bracket the fund's, sized so the hedge DV01 equals the fund's DV01. In component 1 the loan
funds are hedged at a duration of 0.25 years, because their coupons float; component 2 uses the duration field.

## 2. Component 1: volatility-managed credit

**Base book.** Long the 8 credit ETFs, each sized by 1 / its 40-day volatility of rates-hedged returns, so each
contributes about the same risk. Gross exposure is 60% of the $57MM sizing target, leaving room to scale up.

**Volatility management** (Moreira and Muir, 2017). At each decision date T, from data through T-1:

    m_T = clip( median of earlier sigma / sigma_T , 0, 1 / 0.6 )        gross_T = 0.6 x m_T x $57MM

sigma_T is the exponentially weighted volatility (20-day half-life) of the basket's hedged daily return. The
reference median uses every earlier date, including the 40 days of history before the first trade, so it exists
from the first decision.

| | Base book | Volatility-managed |
|---|---|---|
| Sharpe | 0.48 | **0.93** |
| Sharpe net of financing | 0.39 | 0.75 |
| Sharpe excluding 2020 | 0.71 | 0.71 |
| Maximum drawdown | 39.2% (trough 2020-03-23) | 9.9% (trough 2022-09-30) |
| March 2020 PnL | -$2.07MM | -$0.74MM |
| Annual PnL / volatility | $590k / 12.3% | $769k / 8.2% |
| Average gross exposure | $33.4MM | $41.4MM |
| Total costs / days with trades | $18k / 76 | $34k / 146 |

Almost all of the improvement comes from March 2020: excluding 2020 the two books score the same. Volatility
management cuts risk in a crash and costs little otherwise; it does not add return in calm markets.

The reference matters. Trading starts on 2020-03-02, a week before the crash. If the reference is built only from
the strategy's own trading history, it needs 20 further days and the timing switches on after the trough: Sharpe
0.62, drawdown 39.2%, March 2020 -$2.05MM. Using the earlier history (point in time) lets it cut in early March.

**Robustness.** Full-sample Sharpe, excluding 2020 in brackets:

| Volatility half-life | Rebalance band 5% | 10% | 20% |
|---|---|---|---|
| Base book, no timing | 0.48 (0.72) | 0.48 (0.71) | 0.50 (0.71) |
| 10 days | 1.00 (0.75) | 1.01 (0.78) | 0.99 (0.75) |
| **20 days (used)** | 0.96 (0.73) | **0.93 (0.71)** | 0.95 (0.73) |
| 40 days | 0.89 (0.68) | 0.85 (0.64) | 0.83 (0.62) |

Every setting roughly doubles the base book's Sharpe and cuts the drawdown to 9-12%. The 20-day half-life was set
before the grid was run; the gap to 10 days (about 0.07) is far below one standard error. Total costs stay below
$70k over the sample at every setting.

## 3. Combining the components

**Construction.** At each decision date every component returns target weights (fractions of the $57MM sizing
target). The book is the sum of the four, a quarter each:

    w_T = 1/4 x (w_1,T + w_2,T + w_3,T + w_4,T)

Positions that several components hold (HYG, the Treasury hedges) net out before trading. The combined book is
rebalanced when its weights move more than 10% (L1 distance relative to its gross), then traded as one book.

**Why it works.** Daily PnL correlations, excluding 2020:

| | 1. Vol-managed | 2. Loans vs HY | 3. HY hazard curve | 4. IG carry |
|---|---|---|---|---|
| 1. Vol-managed | 1 | 0.05 | 0.02 | 0.00 |
| 2. Loans vs HY | | 1 | -0.01 | -0.07 |
| 3. HY hazard curve | | | 1 | -0.02 |

In 2020 the picture changes: on the worst 5% of days for an unmanaged long credit book, component 3 has a
correlation of -0.86 with it (it gained about $650k in March 2020) and component 4 +0.65 (it lost with it). Weekly
correlations are stronger than daily ones in stress, because ETF prices update unevenly from day to day.

**Equal dollar shares, not equal risk.** Weighting each component by 1 / its trailing volatility scored much worse
(0.36 against 1.17 in a paper calculation on the same components). That weighting applies volatility timing to
every component, and volatility timing lowers the Sharpe of components 2 (0.32 to about 0.22) and 4 (0.22 to about
-0.18); it helps only component 3 (0.21 to about 0.35).

## 4. Results

| | **Combined (1 + 2 + 3 + 4)** | Combined, component 2 held 60 days | Components 2 + 3 + 4 only | Component 1 alone |
|---|---|---|---|---|
| **Sharpe** | **1.11** | 1.14 | 0.63 | 0.93 |
| Sharpe net of financing | 1.02 | 1.05 | 0.71 | 0.75 |
| Sharpe excluding 2020 | 0.85 | 0.91 | 0.63 | 0.71 |
| Sharpe 2020-22 | 1.13 | 1.07 | 0.67 | 0.89 |
| Sharpe 2023-26 | 1.15 | 1.27 | 0.77 | 1.00 |
| Annual net PnL | $292k | $288k | $137k | $769k |
| Annual volatility | 2.6% | 2.5% | 2.2% | 8.2% |
| Maximum drawdown | 5.1% ($508k) | 5.3% ($528k) | 3.6% ($366k) | 9.9% ($1.18MM) |
| March 2020 PnL | -$276k | -$255k | -$104k | -$736k |
| Average / maximum gross exposure | $33.9MM / $42.3MM | $33.5MM / $41.6MM | $36.9MM / $44.9MM | $41.4MM / $56.8MM |
| Total transaction costs | $40k | $28k | $50k | $34k |
| Days with trades | 182 | 139 | 199 | 146 |
| Average absolute DV01 | $650 per bp | $636 per bp | $122 per bp | n/a |
| Days above the $60MM gross cap | 0 | 0 | 0 | 0 |

Components 2-4 alone are combined a third each. The holding period of component 2 makes little difference (+0.03).

**Combined book, PnL by year ($k):** 2020: 905, 2021: 322, 2022: -170, 2023: 520, 2024: 310, 2025: 35,
2026 (to October): 49. **Five worst days ($k):** 2020-03-19: -115, 2020-06-11: -114, 2023-03-13: -99,
2021-11-26: -92, 2025-04-04: -77.

**Gross exposure.** The combined book averages $34MM against the $57MM target. The Sharpe ratio does not depend on
scale; scaling all four shares up by about 1.3x would raise annual PnL to roughly $380k at the same Sharpe, with
the 3% volume cap binding slightly more often.

## 5. Checks on the result

A Sharpe ratio above 1 on credit ETFs needs explaining, so the combined book was checked for calculation errors,
data artefacts and concentration.

**PnL identity.** Daily PnL equals price PnL plus distributions minus costs to within $1e-8 on every day, and an
independent recomputation (positions held x each fund's total return, minus costs) matches to the same precision.
Over the sample: price PnL $341k, distributions $1,670k, costs $40k, net $1,972k. By bucket: high yield +$1.00MM,
investment grade +$1.09MM, loans +$0.62MM, other +$0.12MM, Treasury hedges -$0.82MM.

**Returns against yields.** The yields of the funds held imply carry of **$263k a year** (long legs $1,004k, short
legs -$741k). The book earned **$292k a year**: $248k of distributions and $51k of price PnL, less costs. The return
is almost entirely carry, the credit spread earned on the long legs over what the Treasury hedges and short legs
pay, not unexplained price gains. Net dollar exposure averages $0.71MM, so charging the T-bill rate on it costs
$24k a year (Sharpe net of financing 1.02); the r_f = 0 convention does not drive the result. For every fund held,
distributions run 1-2 percentage points below the yield field, on long and short positions alike, as expected
when the field is a yield to maturity and distributions reflect coupons; no fund shows a gap that would point to
missing records.

**Return distribution.**

| Measure | Value |
|---|---|
| Sharpe, daily x sqrt(252) | 1.12 (active days) |
| Sharpe, weekly x sqrt(52) | 1.03 |
| Sharpe, monthly x sqrt(12) | 1.03 |
| Sharpe, Lo (2002) autocorrelation-adjusted, 10 lags | 1.03 |
| Daily mean / standard deviation | 1.2bp / 16.6bp |
| Skew / excess kurtosis | +0.37 / 20.8 |
| Share of positive days | 56% |
| Autocorrelation, lags 1-5 | +0.075, -0.007, -0.041, +0.026, +0.075 (2 standard errors: 0.049) |

Daily returns have a small positive first-order autocorrelation, consistent with ETF prices updating with a lag,
which raises the daily Sharpe by about 8%. Weekly, monthly and autocorrelation-adjusted figures agree on about
1.03. Returns are fat-tailed, mostly because of 2020.

**Extreme days.** The worst and best days fall mostly in March-June 2020, and the rest on known market events
(the SVB failure on 2023-03-13, the Omicron sell-off on 2021-11-26, the April 2025 tariff announcements). The best
day, 2020-03-23, is the Federal Reserve's announcement of corporate bond purchases. On none of the 20 most extreme
days does a distribution, a split, or a missing or stale close fall on the funds that drove it. Most extreme days
are driven by the SHYG, SJNK and SPHY legs of component 3.

| Worst days | PnL | Largest contributions | Best days | PnL | Largest contributions |
|---|---|---|---|---|---|
| 2020-03-19 | -$115k | SHYG +78, SPSB -75, SPHY -50 | 2020-03-23 | +$209k | SPSB +72, SHYG +55, VCSH +48 |
| 2020-06-11 | -$114k | SHYG +72, SPHY -71, HYG +53 | 2025-04-09 | +$80k | SHYG -94, SJNK +87, SPHY +60 |
| 2023-03-13 | -$99k | SHY -47, IEI -43, SJNK -21 | 2020-05-18 | +$78k | SPHY +45, SHYG -41, SJNK +27 |
| 2021-11-26 | -$92k | IEI -32, JNK -30, SPHY -22 | 2020-06-12 | +$64k | SPHY +29, SJNK +24, HYG -24 |
| 2025-04-04 | -$77k | SJNK -55, SHYG +52, SPHY -39 | 2020-03-20 | +$63k | SHYG +78, SJNK -45, SPSB +39 |

Contributions in $k.

**Concentration.**
- The 10 best days account for +40.5% of total PnL and the 10 worst for -42.6%; the tails roughly cancel.
  Removing the best and worst 1% of days (16 each) raises the Sharpe to 1.53; removing only the 10 best lowers it
  to 0.73.
- Sharpe by year: 2020 2.09, 2021 1.70, 2022 -0.65, 2023 1.94, 2024 1.84, 2025 0.17, 2026 0.34.
- Leaving out one year at a time gives 0.85 (without 2020) to 1.42 (without 2022).

**Data behind the holdings.** Of 44,346 position-days, none is on a missing close, zero volume, or an unchanged
close with volume below 1,000 shares. 185 fund-days have a total return above 3% in absolute value; 164 are in
2020 and the rest on event days such as the 2022-11-10 CPI release.

**Execution.** Commission equals $0.0035 x filled shares exactly ($39,706.91). The target is fully filled on the
median and the 90th-percentile day; the largest unfilled share on any day is 34% of target gross. Gross exposure
peaks at $42.3MM; no day is above the $60MM cap.

## 6. Implementation and trading rules

- Orders are decided at 3:45PM on day T from EOD data through T-1 and the day-T 3PM prices, and filled at the
  day-T official close, at most 3% of day-T volume per ETF, in whole shares, at $0.0035 per share on every leg
  including hedges. Unfilled quantity is cancelled and re-targeted the next day.
- Gross exposure is sized to $57MM at 3PM prices, a $3MM buffer below the $60MM cap for 3PM-to-close moves, and
  checked after the fill every day.
- Dividends are paid on the ex-date to holders (short positions pay them); splits rescale the share count.
- Component 1 decides inside the backtester's decision context, which only exposes data available at 3:45PM on T;
  a test corrupts all data from day T onward and checks that no decision changes. Components 2-4 compute their
  weights for each date from data through T-1 (signals lagged one day, durations through T-1) and pass them to the
  same backtester, which supplies fills, the volume cap, costs, corporate actions and the gross checks.

## 7. Risks and limitations

- **In-sample only.** The supplied sample is the evaluation period; there is no out-of-sample test. Many variants
  were examined in reaching this design (signal research on about 25 signals at 3 horizons, volatility settings,
  weightings and combinations); with that many tests some apparent edge is expected by chance.
- **One crash drives much of it.** The volatility management earns its gain in March 2020; outside 2020 its Sharpe
  equals the unmanaged book's. A crash that develops more slowly, or one that starts before enough history exists,
  would not be cut the same way.
- **Uneven years.** 2022 lost $170k, and 2025 and 2026 earned $35k and $49k.
- **Daily Sharpe is slightly overstated.** Autocorrelation of daily returns lifts it from about 1.03 to 1.11.
- **Concentration in one trade.** The three largest single-fund contributions (SHYG -$1.16MM, SPHY +$1.07MM,
  SJNK +$0.95MM) are the legs of component 3, which also drives most extreme days.
- **Correlations rise in stress.** The components are close to uncorrelated in normal markets, but in 2020 the
  long credit and IG carry components lost together; only the hazard-curve component offset them.
- **Rates hedge.** Matching duration with five Treasury ETFs leaves curve and basis risk; loan fund duration is
  uncertain (0.25 years in component 1, the data's ~3.6 in component 2).
- **Liquidity.** The 3% volume cap limits the smaller funds; the book uses about 60% of the allowed gross.
- **Universe.** 167 of 213 ETFs are excluded for incomplete corporate-action records, which reduces breadth.

## 8. Code and reproduction

| File | Content |
|---|---|
| `src/strategies/hedged_credit.py` | Rates-hedged credit base book |
| `src/strategies/vol_managed.py` | Component 1 |
| `src/strategies/combined.py` | Combines components into one book |
| `scripts/combined_portfolio.py` | Builds components 2-4 and runs the combined book (section 4) |
| `scripts/robustness_vol_managed.py` | Section 2: base book against component 1, the run without seeding, the robustness grid |
| `scripts/component_analysis.py` | Section 3: correlations between components, equal-dollar against equal-risk weighting, volatility timing on components 2-4 |
| `scripts/audit_combined_book.py` | Section 5 checks |
| `tests/test_hedged_credit.py`, `tests/test_vol_managed.py`, `tests/test_combined.py` | Hedge, sizing, gross limits, no-look-ahead tests |

    python scripts/combined_portfolio.py
    python scripts/robustness_vol_managed.py
    python scripts/component_analysis.py
    python scripts/audit_combined_book.py
    python main.py --strategy credit_vol_managed

The four supplied parquet files must be in `data/`.
