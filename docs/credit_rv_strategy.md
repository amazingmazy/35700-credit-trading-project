# `credit_rv`: Hedged Value Credit with a Credit Mean-Reversion Overlay

**Run:** `python main.py --strategy credit_rv`. It uses the 40-ETF trading universe from [`universe.md`](universe.md).
**Reproduce every table here:** `python scripts/credit_rv_report.py`.
**Code:** `src/strategies/credit_core.py` (`CreditRV`, `EqualRiskBook`, `ValueCreditCore`, `DurationDial`) and `src/strategies/residual_reversion.py`. Changes are listed in [`DEVIATIONS_CREDIT_RV.md`](../DEVIATIONS_CREDIT_RV.md).

## 1. Summary

| Metric (all 1,699 days) | Value |
|---|---:|
| **Sharpe (project formula)** | **1.16** |
| Sharpe net of financing (T-bill rate on net exposure) | 1.15 |
| Sharpe excluding 2020 | 0.96 |
| Sharpe 2020–22 / 2023–26 | 1.71 / 0.70 |
| Net PnL | $4.76MM ($706K a year) |
| Annual volatility | 6.1% |
| Maximum drawdown | 5.3% |
| 2022 PnL (rate shock) | +$915K |
| Transaction costs | $66K a year |
| Average / maximum gross | $38.0MM / $57.0MM (no breach of $60MM) |
| Deflated Sharpe Ratio (after selection) | 0.86, counting all 70 configurations searched; 0.97 for the ~10 choices in this design |

The strategy has two sleeves, sized to equal risk:
- **A value credit core:** long the credit ETFs that pay the most spread per unit of credit risk, with interest-rate risk fully hedged.
- **A credit mean-reversion overlay:** relative-value trades on ETFs whose credit performance has moved unusually far from the common rates factor.

It made money in every calendar year, including +$915K in 2022, when long-only bond funds lost 15–20%.

## 2. How it works

**Each day at 3:45PM**, using EOD data through the previous day and the 3PM snapshot:

**1. Value credit core** (`ValueCreditCore`, rebalanced on the first trading day of each month).
- **Eligible:** universe ETFs with an own spread of at least 50bp and duration between 1 and 15 years. *Own spread* is the ETF's yield minus the Treasury curve yield at the same duration. The curve is built from the median yield across Treasury ETFs in each maturity bucket, because single ETFs have bad yield prints.
- **Value score:** own spread divided by the ETF's credit volatility, i.e. the volatility over the last quarter of its return after removing the duration-matched IEF return.
- **Weights:** equal weight × (1 + rank score), so the best-ranked ETF gets about 2× equal weight and the worst about 0×.
- **Limits:** capped at 8% per name and at 10% of the name's one-quarter median dollar volume.
- **Size:** $10MM, i.e. 1× capital.

**2. Rate hedge** (`DurationDial`, fixed at a full hedge).
- The core's entire DV01 is offset monthly with short positions in the two Treasury ETFs (from SHY, IEI, IEF, TLT) whose durations bracket the core's.

**3. Credit mean-reversion overlay** (`ResidualReversion`, daily).
- **The factor:** the first principal component of the last 126 days of returns of the liquid universe ETFs. In this universe it is the **rates level**: it correlates 0.86–0.96 with IEF.
- **The residual:** each ETF's return is regressed on that factor over 60 days, and the cumulative residual is fitted as an Ornstein–Uhlenbeck process. Names that revert in more than 30 days are skipped.
- **The s-score:** how far the residual is from its fitted mean, in units of its equilibrium standard deviation.
- **Trading:** enter long below s = −1.25 or short above +1.25, the Avellaneda–Lee (2010) threshold; exit when s returns to 0.
- **Hedge:** the overlay book is hedged to zero exposure to the factor and zero DV01, using IEF, TLT, LQD, HYG and EMB.

**4. Equal-risk weighting** (`EqualRiskBook`).
- **The rule:** the overlay is scaled each day so that its trailing one-quarter volatility equals the core's. Each sleeve's volatility comes from its own simulated PnL at weight 1, using only data through the previous day.
- **The resulting overlay weight:** median 1.20 (10th to 90th percentile: 0.77–1.82).
- **Capacity:** if the book would exceed the $57MM gross target, the overlay is scaled down; the core is never scaled. This happened on 15% of days.

## 3. Parameters and why

Every parameter is fixed by convention, the literature or the project rules, except three that were chosen in-sample (marked ◆). For those three the in-sample alternatives are within noise.

| Parameter | Value | Justification |
|---|---|---|
| Rate hedge | 100% of DV01 | The core is a credit-spread strategy, and rate risk is unrewarded in our design. It is the standard way to isolate the credit premium (Asvanunt & Richardson 2017), and it removed the 2022 losses: an unhedged core lost $2.2MM that year. Costs about 0.08 of in-sample Sharpe compared with keeping 25%. |
| Estimation window | One quarter (63 trading days), used for credit volatility, liquidity, the minimum history and the equal-risk weighting | See below. |
| ◆ Value tilt | 1 (weights about 0–2× equal weight) | Spread per unit of risk is the credit-value measure (Correia, Richardson & Tuna 2012; Israel, Palhares & Richardson 2018). A tilt of 1 adds about 0.06 of Sharpe with and without 2020. Tilt 2 ties, and 1 keeps every fund in the book. |
| ◆ Spread floor | 50bp | Separates credit funds from Treasuries (about 0bp), TIPS (−227bp) and international government funds (−146bp). A 150bp floor would leave only high yield and loans. 50 and 150 are within noise. |
| ◆ Overlay factors | 1 (the rates level) | With 40 ETFs, further factors are estimated from too few names. On average, 1, 2 and 3 factors scored 0.66, 0.30 and 0.00. Using 2 factors removes the credit factor too (see section 5). |
| Overlay PCA / residual windows | 126 / 60 days | 60 days is the Avellaneda–Lee residual window. 126 days gives the PCA three times as many observations as names. 252 days was within noise. |
| Entry / exit | \|s\| > 1.25 / s = 0 | Avellaneda–Lee entry threshold. The in-sample best (1.75) scores 0.10 higher, which is within noise. |
| Overlay weight | Equal risk with the core over the trailing quarter | A rule rather than a fitted number. It uses the same quarterly window. |
| Core size | $10MM (1× capital) | Invests the capital once in credit. The hedge and the overlay use the remaining gross. |

**The quarterly window, in detail.**
1. **Convention.** Three-month realized volatility and three-month average volume are standard market measures (e.g. Bloomberg's `VOLUME_AVG_3M`). The supplied data carries option-implied volatility at standard tenors, including three months (`vol3M`). Avellaneda & Lee estimate residuals over 60 days.
2. **Noise against lag.** The relative standard error of a volatility estimate from n days is about 1/√(2n): 15% at 21 days, **9% at 63**, 4% at 252. One month is too noisy to rank funds; one year reacts a year late to a regime change such as 2022.
3. **One horizon throughout.** The same quarter drives the value score, the liquidity filter and the risk weighting.
4. **Performance-neutral outside 2020.** Across 48 core configurations, every window scored 0.66–0.67 excluding 2020.
5. **Disclosure.** With the sample starting on 2020-01-02, the one-quarter warm-up makes Q1 2020 the estimation period, and trading starts on **2020-04-03**, just after the March 2020 low. That is why we report the Sharpe excluding 2020 (0.96) alongside the headline.

## 4. Results

**The final strategy against its parts and alternatives** (all on the 40-ETF universe):

| Configuration | Sharpe | Net of financing | Ex-2020 | 2020–22 | 2023–26 | Max DD | 2022 PnL | Costs/yr | Avg gross |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Final (equal-risk weight)** | **1.16** | **1.15** | **0.96** | 1.71 | 0.70 | 5.3% | +$915K | $66K | $38.0MM |
| Core only (fully hedged, $10MM) | 1.05 | 1.07 | 0.66 | 1.35 | 0.75 | 4.4% | +$16K | $2K | $19.4MM |
| Overlay only (weight 1) | 0.79 | 0.74 | 0.87 | 1.39 | 0.36 | 4.1% | +$736K | $53K | $19.6MM |
| *Sensitivity: overlay at fixed weight 1* | 1.19 | 1.18 | 0.96 | 1.79 | 0.69 | 5.5% | +$739K | $53K | $34.6MM |
| *Sensitivity: overlay at fixed weight 3* | 1.23 | 1.23 | 1.06 | 1.92 | 0.54 | 5.8% | +$1.57MM | $121K | $48.2MM |
| *Sensitivity: entry 1.75 (in-sample best)* | 1.26 | 1.24 | 0.93 | 1.74 | 0.84 | 5.5% | +$649K | $56K | $35.7MM |
| *Alternative: 2-factor (credit-neutral) overlay* | 1.06 | 1.07 | 0.80 | 1.32 | 0.80 | 4.1% | +$300K | $92K | $43.9MM |
| *Reference: Tanvi's vol-managed credit* | 0.93 | 0.75 | 0.71 | 0.89 | 1.00 | 9.9% | −$640K | $5K | $41.4MM |

**What this shows:**
- **The two sleeves diversify each other.** The core earns in normal markets, and the overlay earns in the 2022 rate shock and stress rebounds. Together they beat either alone (1.16 vs 1.05 and 0.79), and the 2022 result improves from +$16K to +$915K.
- **The weighting rule does not beat fixed weights in the engine.** The equal-risk rule scores within noise of a fixed weight of 1 (1.16 vs 1.19). Heavier fixed weights or the tuned entry score up to 1.26, which is also within noise (the Sharpe standard error is about 0.4). We keep the rule because it is a stated mechanism rather than a number chosen on the results. A paper calculation had suggested the rule would add more (1.32). It does not survive the volume and gross limits, which bind on 15% of days.
- **The 2-factor overlay is the market-neutral alternative.** It is credit-neutral (beta about 0 to HYG's credit-only return) but scores lower (1.06).

**Net PnL by year ($K):**

| Year | Final | Core only | Overlay only |
|---|---:|---:|---:|
| 2020 (from Apr 3) | 1,491 | 1,461 | 12 |
| 2021 | 799 | 383 | 546 |
| 2022 | 915 | 16 | 736 |
| 2023 | 924 | 497 | 375 |
| 2024 | 434 | 328 | −22 |
| 2025 | 184 | 58 | 113 |
| 2026 (to Oct) | 10 | 72 | 0 |

The strategy weakens from 2024 on (2023–26 Sharpe 0.70). Spreads were tight and stable, which leaves less to earn from both the value tilt and mean reversion.

## 5. What the overlay is, and its exposure

The single PCA factor is the rates level. A second factor would be the credit-spread level: it correlates 0.78–0.95 in absolute value with HYG's credit-only return at six dates from 2021 to 2026. Removing only the first factor leaves **credit-spread moves plus fund-specific dislocations** in the residuals. So the overlay is best described as **rates-neutral credit mean reversion**: it buys ETFs whose credit performance has fallen unusually far and shorts those that have run ahead. Its exposure to the credit market is modest (beta 0.11 to HYG's credit-only return, correlation 0.28), against 0.98 for the core.

## 6. Checks against luck and look-ahead

- **Deflated Sharpe Ratio** (Bailey & López de Prado 2014): the probability that the true Sharpe is positive after accounting for the number of configurations tried.

  | Configurations tried | Hurdle from selection alone | DSR |
  |---|---:|---:|
  | 10 (the choices in this design) | 0.50 | 0.97 |
  | 70 (the full 40-ETF search) | 0.77 | 0.86 |
  | 200 (every search over the whole project) | 0.88 | 0.78 |

- **Sub-periods:** positive in both halves (1.71 in 2020–22, 0.70 in 2023–26), and 0.96 excluding 2020.
- **Look-ahead:** the strategy uses only public `DecisionContext` methods (AST-checked). The perturbation tests rebuild the data from the raw files with the day-T close and all later data scrambled, and confirm that no target or signal through T changes:
  - on synthetic data;
  - on real data on 2020-06-15, 2021-04-13 and 2023-03-13;
  - for the overlay alone, on six real dates including the 2025 tariff shock.

  A control strategy that reads the day-T close is caught.

## 7. Limitations

- **In-sample.** The universe and three parameters are full-sample choices. Expect a lower Sharpe going forward. Re-running the earlier selection procedure on 2020–22 alone and testing it on 2023–26 gave about 0.6.
- **Start date.** Trading begins after the March 2020 low (section 3); April–December 2020 contributes $1.5MM.
- **Recent weakness.** 2025 and 2026 earned $184K and $10K.
- **Not modeled:** short-borrow fees on Treasury ETFs and overlay shorts. Roughly $50–100K a year would cost about 0.1 of Sharpe.
- **Simulated sleeve PnL.** The equal-risk weight assumes full fills of the overlay's targets; under the 3% volume cap the realized overlay can be smaller.
- **Credit exposure.** The core is long credit by design (beta 0.98). In a credit sell-off (e.g. March 2023 or April 2025) the core loses, and the overlay offsets only part of it.
