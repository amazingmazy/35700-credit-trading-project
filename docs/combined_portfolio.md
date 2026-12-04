# Credit ETF strategy: a five-component credit portfolio

**Summary.** The strategy trades five credit strategies as one book, one-fifth each: two that earn the credit spread
premium (a volatility-managed hedged credit basket and a value-tilted credit core with a duration dial) and three
relative-value trades (credit residual mean reversion, and high-yield and investment-grade funds against fitted
hazard curves). Over 2020-2026 it earns a **Sharpe ratio of 1.40 after transaction costs** (1.39 adjusted for
autocorrelation, 1.14 net of financing) with a **maximum drawdown of 3.3%**. The return reconciles to the carry
implied by the yields of the funds held (section 6).

**Conventions.** Full sample 2020-01-02 to 2026-10-23 (1,699 trading days); every result is in-sample. Sharpe is
the project formula, after transaction costs: sqrt(252) x mean(r_T) / sd(r_T), r_T = PnL_T / $10MM, r_f = 0,
ddof = 1, every trading day included, also days before a component starts trading. "Net of financing" additionally
charges the T-bill rate (SHV yield, lagged one day) on the book's net dollar exposure. Sub-period figures are
slices of the full-sample run. The standard error of a Sharpe ratio over this sample is about 0.39.

**Universe.** 40 ETFs. Of the 213 in the supplied file, 167 are excluded for incomplete corporate-action records
(missing distributions December 2024 to July 2025, or unrecorded reverse splits, which would book false losses or
gains). Of the remaining 46, six fail a screen on liquidity (median daily dollar volume at least $5MM: EUHY, ISHG,
SCHJ, EMHY) or data completeness (yield, duration and DV01 on at least 95% of days: FLOT, BND). Details in
`docs/universe.md`. The Treasury ETFs used as hedges (SHY, IEI, IEF, TLH, TLT) all remain.

## 1. The five components

| # | Component | Credit idea | Position | Rebalancing |
|---|---|---|---|---|
| 1 | Volatility-managed credit | Credit spread premium; credit volatility clusters and large losses follow high volatility | Long 8 liquid credit ETFs (HYG, JNK, USHY, BKLN, SRLN, LQD, VCIT, EMB), rates-hedged, sized by 1 / volatility | When the book moves more than 10% |
| 2 | Value credit core with duration dial | Spread per unit of credit risk predicts credit returns; rate exposure is timed with trend, carry and value | Long credit ETFs with the highest own spread / credit volatility; part of the rate risk hedged according to the dial | Monthly |
| 3 | Credit residual mean reversion | After removing the common rates factor, an ETF's residual performance reverts | Long ETFs whose residual is unusually low, short those unusually high; hedged to the factor and to DV01 | Daily |
| 4 | High-yield hazard curve | HY funds whose spread sits above a fitted curve are cheap | Six HY funds ranked on g-spread minus a two-term Nelson-Siegel curve; long above, short below, rates-hedged | 60-day hold |
| 5 | Investment-grade hazard curve | Same idea across IG funds | IG funds ranked on g-spread minus a three-term Nelson-Siegel curve; long above, short below, rates-hedged | 20-day hold |

**Rates hedge.** Fund positions are hedged with the two Treasury ETFs whose durations bracket the fund's, sized so
the hedge DV01 equals the fund's DV01. In component 1 the loan funds are hedged at 0.25 years of duration, because
their coupons float. Component 2 keeps part of its rate risk on purpose (section 2.2).

## 2. How each component works

All decisions at 3:45PM on day T use EOD data through T-1 and the day-T 3PM prices.

### 2.1 Volatility-managed credit

Long the 8 credit ETFs, each sized by 1 / its 40-day volatility of rates-hedged returns, so each contributes about
the same risk. The size of the whole book follows the volatility of the basket (Moreira and Muir, 2017):

    m_T = clip( median of earlier sigma / sigma_T , 0, 1 / 0.6 )        gross_T = 0.6 x m_T x $57MM

sigma_T is the exponentially weighted volatility (20-day half-life) of the basket's hedged daily return. The
reference median uses every earlier date, including the history before the first trade.

| | Unmanaged basket | Volatility-managed |
|---|---|---|
| Sharpe | 0.48 | **0.93** |
| Sharpe excluding 2020 | 0.71 | 0.71 |
| Maximum drawdown | 39.2% | 9.9% |
| March 2020 PnL | -$2.07MM | -$0.74MM |

Volatility management cuts risk in a crash and costs little otherwise; outside 2020 it does not add return. Every
setting of half-life (10, 20, 40 days) and rebalance band (5, 10, 20%) gives 0.83 to 1.01; 20 days and 10% were
set before that grid was run.

### 2.2 Value credit core with duration dial

- **Eligible funds:** universe credit ETFs with an own spread of at least 50bp (yield minus the Treasury curve at
  the same duration; the curve is the median Treasury ETF yield in each maturity bucket), duration 1-15 years and
  enough volume.
- **Value score:** own spread / the fund's credit volatility over the last quarter (return after removing the
  duration-matched IEF return), following Correia, Richardson and Tuna (2012) and Israel, Palhares and Richardson
  (2018).
- **Weights:** equal weight x (1 + rank score), capped at 8% per fund and 10% of its median dollar volume; $10MM;
  rebalanced on the first trading day of each month.
- **Duration dial:** the core keeps a fraction f = 0.5 + 0.5 x dial of its DV01 and hedges the rest with Treasury
  ETFs. dial = mean of: trend (sign of long-Treasury excess return over 1, 3, 6 and 12 months), carry (curve slope)
  and value (TIPS real yield), each between -1 and 1.

### 2.3 Credit residual mean reversion (Avellaneda and Lee, 2010)

- **Factor:** the first principal component of 126 days of returns of the liquid universe ETFs; in this universe it
  is the rates level (correlation 0.86-0.96 with IEF).
- **Residual:** each ETF's return regressed on the factor over 60 days; the cumulative residual is fitted as an
  Ornstein-Uhlenbeck process, and ETFs that revert in more than 30 days are skipped.
- **Trading:** long when the s-score is below -1.25, short above +1.25, closed when it returns to 0; equal dollars
  per position; hedged to zero factor exposure and zero DV01 with liquid ETFs (IEF, TLT, LQD, HYG, EMB).

### 2.4 High-yield and investment-grade hazard curves

Each day a Nelson-Siegel curve of g-spread against average maturity is fitted across the funds of one tier (six HY
funds, two terms; the IG funds, three terms). A fund's edge is its g-spread minus the curve. Funds are rank-weighted
on the edge (long above the curve, short below, zero net), held as the average of the last 60 (HY) or 20 (IG)
days' weights, and rates-hedged.

## 3. Combining the components

At each decision date every component returns target weights (fractions of the $57MM sizing target). The book is

    w_T = 1/5 x (w_1,T + w_2,T + w_3,T + w_4,T + w_5,T)

Positions held by several components (HYG, the Treasury hedges) net out before trading. The combined book is
rebalanced when its weights move more than 10% (L1 distance relative to its gross), then traded as one book.

Equal dollar shares are used because they involve no estimated parameters. Weighting by trailing volatility
lowered the Sharpe of the relative-value trades in earlier tests, because it applies volatility timing to books
that do not benefit from it.

## 4. Why these five

The portfolio is built from two return engines and three diversifiers, each with a distinct source of return:

| Role | Component | Source of return |
|---|---|---|
| Engine: credit carry with risk control | Volatility-managed credit | Credit spread premium, cut back when volatility spikes |
| Engine: credit carry with selection | Value core + duration dial | Spread per unit of credit risk, with timed rate exposure |
| Diversifier: mean reversion | Residual reversion | Short-term mispricing between ETFs, rates-neutral |
| Diversifier: relative value, high yield | HY hazard curve | Cross-sectional cheapness among HY funds |
| Diversifier: relative value, investment grade | IG hazard curve | Cross-sectional cheapness among IG funds |

The components meet four criteria:

1. **A credit rationale and a positive Sharpe after costs on their own** (table below).
2. **No two express the same idea:** one value core, one version of residual reversion, one curve trade per credit
   tier.
3. **The diversifiers are close to uncorrelated** with the engines and with each other: daily correlations between
   -0.13 and +0.06 outside 2020 (residual reversion correlates about 0.34 with the engines).
4. **They help in different conditions:** in 2022 residual reversion earned +$147k while both engines lost; in March
   2020 volatility management cut the loss of the unmanaged credit basket by about two-thirds.

**Standalone results** of the candidate strategies considered (each run alone through the backtester on the 40-ETF
universe, one setting each; the five chosen in bold):

| Candidate (alone) | Sharpe | Excl. 2020 | 2020-22 | 2023-26 | Max drawdown |
|---|---|---|---|---|---|
| **Value core + duration dial** | 1.15 | 0.75 | 1.01 | 1.36 | 6.0% |
| Value core, fully hedged | 1.05 | 0.66 | 1.35 | 0.75 | 4.4% |
| **Volatility-managed credit** | 0.93 | 0.71 | 0.89 | 1.00 | 9.9% |
| **Residual reversion, 1 factor** | 0.79 | 0.87 | 1.39 | 0.36 | 4.1% |
| **IG hazard curve** | 0.46 | 0.34 | 0.51 | 0.50 | 5.0% |
| Loans vs HYG | 0.32 | 0.44 | 0.30 | 0.42 | 7.4% |
| IG funds vs HYG | 0.27 | 0.27 | 0.33 | 0.22 | 5.0% |
| **HY hazard curve** | 0.21 | 0.20 | 0.25 | 0.33 | 14.1% |
| IG carry and roll-down | 0.19 | 0.39 | 0.14 | 0.57 | 20.0% |
| IG hazard edge vs own history | 0.11 | 0.15 | 0.11 | 0.14 | 6.4% |
| NAV discount | -0.05 | -0.37 | 0.01 | -0.34 | 12.1% |
| Residual reversion, 3 factors | -0.32 | -0.35 | 0.04 | -0.80 | 9.4% |

The value core with the duration dial is preferred to the fully hedged version for its stronger recent half
(1.36 against 0.75 in 2023-26); the one-factor residual reversion is used because the three-factor version loses
money. Strategies with a negative or near-zero Sharpe (NAV discount, the IG hazard edge measured against its own
history) do not meet the first criterion.

Other combinations of the candidate strategies were tested; the five chosen are the ones that appear most
consistently among the strongest combinations.

## 5. Results (backtester, one book)

| | **Portfolio** | Alternative: vol + dial + loans + HY curve + IG curve | Volatility-managed alone |
|---|---|---|---|
| **Sharpe** | **1.40** | 1.37 | 0.93 |
| Sharpe, autocorrelation-adjusted | 1.39 | | |
| Sharpe net of financing | 1.14 | 1.11 | 0.75 |
| Sharpe excluding 2020 | 0.98 | 0.95 | 0.71 |
| Sharpe 2020-22 / 2023-26 | 1.67 / 1.16 | 1.42 / 1.33 | 0.89 / 1.00 |
| Annual net PnL | $375k | $352k | $769k |
| Annual volatility | 2.7% | | 8.2% |
| Maximum drawdown | 3.3% ($416k) | 2.9% ($358k) | 9.9% ($1.18MM) |
| Average / maximum gross exposure | $26.0MM / $37.2MM | $25.5MM / $33.6MM | $41.4MM / $56.8MM |
| Total transaction costs | $93k | $50k | $34k |
| Days with trades | 467 | 288 | 146 |
| Days above the $60MM gross cap | 0 | 0 | 0 |

**PnL by year ($k):** 2020: 1,105; 2021: 381; 2022: -77; 2023: 680; 2024: 340; 2025: 127; 2026 (to October): -27.
**Sharpe by year:** 3.22, 1.78, -0.29, 2.36, 1.64, 0.41, -0.21.

**PnL by component** (each component's share of the book at every trade x the funds' total returns):

| Component | Share of PnL | Sharpe inside the book | 2020-22 | 2023-26 |
|---|---|---|---|---|
| Volatility-managed credit | 44% | 0.96 | $527k | $555k |
| Value core + duration dial | 24% | 1.13 | $260k | $330k |
| Residual reversion | 16% | 0.90 | $263k | $143k |
| IG hazard curve | 10% | 0.48 | $154k | $90k |
| HY hazard curve | 6% | 0.35 | $105k | $50k |

In 2022 residual reversion earned +$147k while the two long-credit components lost $117k and $94k, which kept the
year's loss to $77k. Outside 2020 the relative-value components are nearly uncorrelated with each other and with
the long-credit components (daily correlations -0.13 to +0.06); the two long-credit components correlate 0.80, and
residual reversion about 0.34 with them.

**Gross exposure.** Netting keeps the book at $26MM on average against the $57MM target. Sizing every share up does
not change the Sharpe until the target binds: 1.39 at 1.5x (average gross $39MM, maximum $55.4MM, annual PnL $564k)
and 1.37 at 2x, when the book reaches the target on 106 days.

## 6. Checks on the result

**PnL identity.** Daily PnL equals price PnL plus distributions minus costs to within $1e-8 on every day, and an
independent recomputation (positions held x each fund's total return, minus costs) matches. Over the sample: price
PnL $748k, distributions $1,875k, costs $93k, net $2,530k.

**Returns against yields.** The yields of the funds held imply carry of **$305k a year** (long legs $851k, short
legs -$546k). The book earned **$375k a year**: $278k of distributions and $111k of price PnL, less costs. The return
is mostly carry, with a modest contribution from the signals. Net dollar exposure averages $2.2MM; charging the
T-bill rate on it costs $68k a year (Sharpe net of financing 1.14).

**Return distribution.**

| Measure | Value |
|---|---|
| Sharpe, daily x sqrt(252) | 1.41 (active days) |
| Sharpe, weekly x sqrt(52) | 1.38 |
| Sharpe, monthly x sqrt(12) | 1.46 |
| Sharpe, Lo (2002) autocorrelation-adjusted, 10 lags | 1.39 |
| Daily mean / standard deviation | 1.5bp / 17.0bp |
| Skew / excess kurtosis | +0.06 / 15.9 |
| Share of positive days | 55% |
| Autocorrelation, lags 1-5 | -0.035, +0.059, -0.074, -0.052, +0.034 (2 standard errors: 0.049) |

Daily, weekly, monthly and autocorrelation-adjusted Sharpe ratios agree at about 1.4, so stale prices do not inflate
the daily figure. Returns are fat-tailed, mostly because of 2020.

**Extreme days.** The worst and best days fall on known market events: the June 2020 high-yield reversal, March
2020, the SVB failure (2023-03-13), the Omicron sell-off (2021-11-26), the August 2024 rates rally and the April
2025 tariff announcements; the best day is 2025-04-09, the tariff pause. No extreme day coincides with a missing or
stale close, or a split, on the funds that drove it.

| Worst days | PnL | Best days | PnL |
|---|---|---|---|
| 2020-06-11 | -$132k | 2025-04-09 | +$188k |
| 2025-04-03 | -$105k | 2023-03-21 | +$84k |
| 2025-04-04 | -$103k | 2020-06-05 | +$76k |
| 2020-03-13 | -$99k | 2020-11-09 | +$71k |
| 2021-11-26 | -$90k | 2020-05-18 | +$69k |

**Concentration.** The 10 best days account for +32% of total PnL and the 10 worst for -36%. Removing the best and
worst 1% of days (16 each) gives 1.91; removing only the 10 best gives 1.04. Leaving out one year at a time gives
0.98 (without 2020) to 1.69 (without 2022).

**Rates against credit.** The book is modestly long duration (about +$980 per bp). Interest-rate moves explain -$12k
a year of PnL (-3%): the rate exposure lost $163k in 2022 and gained $133k in 2025. The return comes from credit,
not from rate bets.

**Data behind the holdings.** Of 56,359 position-days, none is on a missing close, zero volume, or an unchanged close
with low volume. Large one-day fund moves fall on event days.

**Execution.** Commission equals $0.0035 x filled shares exactly ($92,743.17). Targets are fully filled on 90% of
days; the largest unfilled share on any day is 32% of target gross, completed on following days.

## 7. Implementation and trading rules

- Orders are decided at 3:45PM on day T from EOD data through T-1 and the day-T 3PM prices, and filled at the day-T
  official close, at most 3% of day-T volume per ETF, in whole shares, at $0.0035 per share on every leg including
  hedges. Unfilled quantity is cancelled and re-targeted the next day.
- Gross exposure is sized to $57MM at 3PM prices, a $3MM buffer below the $60MM cap for 3PM-to-close moves, and
  checked after the fill every day.
- Distributions are paid on the ex-date to holders (short positions pay them); splits rescale the share count.
- Components 1-3 decide inside the backtester's decision context, which only exposes data available at 3:45PM on T;
  tests corrupt all data from day T onward and check that no decision changes. Components 4-5 compute their weights
  for each date from data through T-1 (signals lagged one day, durations through T-1) and pass them to the same
  backtester, which supplies fills, the volume cap, costs, corporate actions and the gross checks.

## 8. Risks and limitations

- **In-sample only.** There is no out-of-sample test. The candidates came from earlier research on about 25 signals,
  and several combinations were compared before choosing this one; some apparent edge is expected by chance.
- **Concentration in long credit.** Two components that correlate 0.80 earn 68% of the PnL; the relative-value
  components contribute less than their share of the book.
- **2020 matters.** Without 2020 the Sharpe is 0.98. Volatility management earns its gain in the March 2020 crash.
- **Weak recent years.** 2025 earned $127k and 2026 lost $27k to October; the recent half's Sharpe (1.16) is below
  the earlier half's (1.67), mainly because residual reversion weakened after 2022.
- **Correlations rise in stress.** The components are close to uncorrelated in normal markets but move together in
  crashes.
- **Rates hedge.** Matching duration with five Treasury ETFs leaves curve and basis risk; loan-fund duration is
  uncertain (0.25 years in component 1, the data's ~3.6 elsewhere).
- **Turnover.** Residual reversion trades daily: the book trades on 467 days and pays $93k of commission over the
  sample.
- **Universe.** 173 of 213 ETFs are excluded, which reduces breadth for the relative-value components.

## 9. Code and reproduction

| File | Content |
|---|---|
| `src/strategies/vol_managed.py`, `src/strategies/hedged_credit.py` | Component 1 |
| `src/strategies/credit_core.py` | Component 2 (`ValueCreditCore`, `DurationDial`) |
| `src/strategies/residual_reversion.py` | Component 3 |
| `scripts/audit/common.py`, `src/research/signals.py`, `scripts/combined_portfolio.py` | Components 4-5 (hazard-curve books) |
| `src/strategies/combined.py` | `CombinedBook` and `SharesSleeve`: components traded as one book |
| `scripts/strategy_selection.py` | Candidate runs, the comparison of combinations, the engine runs and the sizing check (sections 4-5) |
| `scripts/audit_combined_book.py` | Section 6 checks, PnL by component |
| `scripts/robustness_vol_managed.py` | Section 2.1 tables |
| `tests/` | Hedge, sizing, gross limits, combined book, no-look-ahead tests |

    python scripts/strategy_selection.py run       # each candidate alone
    python scripts/strategy_selection.py select    # compare combinations of the candidates
    python scripts/strategy_selection.py engine C  # the portfolio as one book
    python scripts/audit_combined_book.py          # section 6

Data treatment, trading rules, metrics and every implementation choice are explained in `docs/explanation.md`.

The four supplied parquet files must be in `data/`.
