# Residual Mean Reversion on Credit ETFs: Backtest Report

**Strategy:** `residual_reversion` ([src/strategies/residual_reversion.py](../src/strategies/residual_reversion.py))
**Sample:** 2020-01-02 → 2026-10-23 (1,699 days). The first 253 days are warm-up, so trading runs from 2021-01-05.
**Rules:** project defaults. $10MM capital, $60MM gross cap (sized to $57MM), market-on-close fills capped at 3% of day-T volume, $0.0035/share.
**Reproduce:** `python reports/run_residual_reversion.py && python reports/analyze_residual_reversion.py`. Full tables are in [residual_reversion_tables.md](residual_reversion_tables.md), with charts in [residual_reversion.png](residual_reversion.png) and [residual_reversion_vs_buyhold.png](residual_reversion_vs_buyhold.png).

## 1. Bottom line

- **The signal is real but weak.** Before costs, the as-designed strategy has a Sharpe of 0.66–0.75. Daily rank IC is +0.013, though no horizon is significant once overlapping windows are accounted for (t ≈ 1.5 at best).
- **As designed, it does not survive costs.** v1 (the final design with the default Avellaneda–Lee settings) earns a net Sharpe of −0.07 and loses $136K over 5.8 years. Costs of $217K a year (all days) eat the whole gross edge, because the book turns over about 1.5–1.7× capital per day.
- **Slower variants keep the edge after costs.** A walk-forward test picks the configuration on 2021–22 only and evaluates it untouched on 2023–26. It picks wider entry (|s| > 2.25), exit at the mean, and no 3PM update. That variant earns a **net Sharpe of 0.45 out of sample** ($216K), at small scale (≈$14MM average gross) and with no measurable market beta.
- **The most promising lead is a single factor (k = 1),** with net Sharpe 0.59 on 2021–22 and 1.16 on 2023–26. About a quarter of that comes from residual credit beta (beta to HYG is 0.20). Net of market betas, its Sharpe is 0.71. Its gains are also concentrated: 70% of its PnL comes from 10 days, mostly rebounds after stress (Mar 2023, Apr 2025, Jun 2022), and without those days its Sharpe is 0.33. It sat outside the pre-specified selection set, so treat it as a hypothesis to confirm, not a result.
- **A higher entry threshold doesn't fix turnover** (Section 4b). Above |s| = 2.25 the strategy barely trades: 63 trades in about 6 years at 2.75, 6 at 3.25, none at 4.0. Turnover per $ invested stays near 25% a day at every threshold, because 75–88% of it is the hedge being re-solved daily. Stabilizing the hedge is the real cost lever.
- **Against buy-and-hold** (Section 6), the 10 most liquid credit ETFs held long at $10MM *lost* $175K over 2021–26 (rate shock in 2022, max drawdown 20%). Their excess return over T-bills was −2.5% a year. Levered to $57MM, the same basket would have wiped out the capital in 2022 (max drawdown 106%). All strategy variants have near-zero correlation with the basket (−0.01 to 0.01). The walk-forward pick and k = 1 beat it on both return and drawdown.
- **Data issue:** the dividends file is missing about 80% of monthly distributions for Jan–Jul 2025 and Jan 2026. That understates PnL for every long holder, by an estimated $34K–$384K depending on the run (Section 6).
- **No look-ahead.** The audit (Section 5) found one real leak in the data loader, in the split inference I added earlier this session. It is fixed. Perturbation tests on the full pipeline, run on synthetic data and on 6 real dates, confirm that no decision depends on information unavailable at 3:45PM.

## 2. Strategy design

This follows Avellaneda & Lee (2010), "Statistical arbitrage in the US equities market", adapted to credit ETFs. Every day T at 3:45PM:

1. **Universe:** ETFs with 252 days of history, median $ volume of at least $10MM over 60 days, a valid DV01, and at least 2% annualized volatility. On average 67 names qualify.
2. **Factors:** the top k = 3 principal components of the 252-day return correlation matrix, used as eigenportfolios. They explain about 87% of the variance. Economically they correspond roughly to rates level, credit spread, and a curve/munis factor.
3. **Residuals:** each ETF's returns are regressed on the factors over 60 days, and the cumulative residual is fitted as an AR(1) (discrete OU) process. Names whose mean-reversion time exceeds 30 days are skipped.
4. **s-score:** (X − m) / σ_eq. v1 also adds today's partial residual, measured from the T−1 close to the T 3PM price.
5. **Trading:** open a long below −1.25 and a short above +1.25. Close the long above −0.50 and the short below +0.75.
6. **Sizing:** equal $ per name, at most 2% of gross and at most 10% of 60-day median $ volume, so each position can be built in about 3 days at the 3% participation cap.
7. **Hedge:** IEF, TLT, LQD, HYG, EMB and MUB neutralize the book's exposure to every factor and its DV01 (minimum-norm solve). These ETFs are never used as alpha names.
8. **No-trade band:** an existing position is resized only if the change exceeds both $250K and 20% of its value.

**v0 → v1, disclosed as a post-hoc change.** v0 used the literature's settings plus my initial choices: the hedge was the 10 most liquid ETFs re-picked daily, 5% max per name, and no rebalance band. After seeing v0, I changed only the execution mechanics, based on turnover diagnostics. The v0 hedge book was re-picked daily, and gross was rescaled daily, which traded about $1MM per hedge name every day. The signal is identical in both versions. The change lowered costs from $280K to $217K a year, but not enough.

## 3. Results: v1 (final design, default parameters)

Framework metrics, all 1,699 days (as the project specifies):

| Metric | v1 | v0 (pre-registered) |
|---|---:|---:|
| Total net PnL | −$135,730 | −$446,354 |
| Annualized net PnL | −$20,132 | −$66,204 |
| Annualized return / vol | −0.20% / 2.97% | −0.66% / 3.09% |
| **Sharpe (net)** | **−0.07** | **−0.21** |
| Sharpe (gross, before costs) | 0.66 | 0.69 |
| Max drawdown | $644,690 (6.29%) | $860,693 (8.33%) |
| Costs (total / per year) | $1.47MM / $217K | $1.89MM / $280K |
| Dividends paid on shorts, net | −$110,506 | −$146,794 |
| Avg daily turnover (× capital) | 1.48 | 1.78 |
| Avg / max GMV | $34.3MM / $56.6MM | $39.7MM / $56.7MM |
| GMV breach days | 0 | 0 |
| Information ratio vs AGG | −0.14 | −0.21 |

By year (v1, trading days only):

| Year | Net PnL ($K) | Net Sharpe | Gross Sharpe | Costs ($K/yr) |
|---|---:|---:|---:|---:|
| 2021 | −83 | −0.28 | 0.43 | 214 |
| 2022 | +127 | 0.24 | 0.64 | 213 |
| 2023 | −208 | −0.71 | 0.11 | 242 |
| 2024 | −72 | −0.33 | 0.85 | 263 |
| 2025 | +129 | 0.51 | 1.63 | 289 |
| 2026 YTD | −28 | −0.18 | 1.48 | 324 |

**Neutrality works as intended.** v1's daily returns have betas of −0.007 to AGG, −0.004 to HYG and −0.003 to TLT, with all correlations below 0.02 in absolute value. Average |DV01| is $969/bp, against roughly $20K/bp for a $34MM outright position in a 6-year-duration fund like AGG. The long and short books average $20.0MM and $20.3MM. Out of an average $50MM gross target, $28MM is alpha positions and $22MM is hedges.

**Signal quality** (signal = −s, scored on forward total return from close T):

| Horizon | Mean IC | Rank IC | Naive t | t, non-overlapping |
|---|---:|---:|---:|---:|
| 1 day | 0.011 | 0.013 | 1.46 | 1.46 |
| 5 days | 0.021 | 0.017 | 2.80 | 1.00 |
| 20 days | 0.034 | 0.030 | 4.29 | 0.81 |

The naive t-stats for multi-day horizons count overlapping windows as independent observations. Correcting for that removes the apparent significance. The IC is positive at every horizon, but no single horizon is significant at 5%.

## 4. Robustness and walk-forward selection

I ran 12 combinations of entry threshold {1.25, 1.75, 2.25} × exit rule {A&L, at the mean} × 3PM update {on, off}, plus k = 1 and k = 5. **The selection rule was written before any of these results were seen:** pick the `grid_*` configuration with the best **2021–22 net Sharpe**, then report its **2023–26** result unchanged.

| Configuration | Train 2021–22 net SR | **Test 2023–26 net SR** | Test net PnL ($K) | Turnover (×cap/day) | Costs ($K/yr) |
|---|---:|---:|---:|---:|---:|
| **Walk-forward pick:** entry 2.25, exit at mean, no 3PM | 0.39 | **0.45** | +216 | 0.35 | 39 |
| v1 default (entry 1.25, A&L exit, 3PM) | 0.05 | −0.19 | −180 | 1.74 | 255 |
| v0 pre-registered | −0.23 | −0.24 | −260 | 2.09 | 329 |
| k = 1 factor (otherwise v1) | 0.59 | 1.16 | +1,912 | 1.29 | 206 |
| k = 5 factors (otherwise v1) | −0.78 | −1.72 | −2,302 | 2.44 | 318 |

The full 16-row table is in [residual_reversion_tables.md](residual_reversion_tables.md).

What the grid shows:
- **Trading less is what matters.** Every configuration has a positive gross Sharpe except k = 5. Net results improve roughly in proportion to lower turnover: wider entry, exit at the mean, and no 3PM update.
- **The 3PM update does not pay for itself.** It makes the signal more current but adds turnover, and the variants with it off generally hold up better net.
- **More factors hurt.** With k = 5 the residuals are mostly noise. With k = 1 the residual also contains curve and credit-vs-rates moves, which apparently mean-revert. It also leaves a 0.20 beta to HYG; the DV01 hedge covers rates but nothing hedges the credit factor. With HYG, TLT and LQD betas regressed out, k = 1 has an alpha of about 3.3% a year and a Sharpe of 0.71. Its 10 best days, all rebounds after stress such as 2025-04-09 (+$320K) and 2023-03-21 (+$270K), account for 70% of its PnL. Excluding them, its Sharpe falls to 0.33. It behaves like a short-volatility bet that pays off when spreads snap back after a shock.
- **The walk-forward pick is small.** It averages only $14MM gross, which is ¼ of the allowed capacity, because it is in the market less often. Its 2023–26 net Sharpe of 0.45 is positive but below the period's standard error (about 0.5).

### 4b. Raising the entry threshold

To test whether a much higher z-score threshold would compress turnover, I swept entry ∈ {2.25, 2.75, 3.25, 4.0} on the slow settings (exit at the mean, no 3PM update), at 2% and 5% maximum per name:

| Entry \|s\| | Max/name | Avg GMV $MM | Days with alpha position | Positions opened | Avg hold (days) | Turnover, % of GMV/day | Gross SR | Net SR | Net PnL $K | Costs % of gross PnL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.25 | 2% | 13.8 | 90% | 473 | 16 | 25.6% | 0.63 | **0.40** | +401 | 36% |
| 2.25 | 5% | 26.3 | 90% | 473 | 16 | 24.4% | 0.38 | 0.14 | +253 | 63% |
| 2.75 | 2% | 2.8 | 39% | 63 | 16 | 29.3% | 0.30 | 0.22 | +114 | 28% |
| 2.75 | 5% | 5.7 | 39% | 63 | 17 | 28.2% | 0.30 | 0.20 | +187 | 33% |
| 3.25 | 2% | 0.2 | 5% | 6 | 17 | 17.0% | −0.01 | −0.07 | −2 | n/a |
| 3.25 | 5% | 0.3 | 5% | 6 | 17 | 16.9% | 0.10 | 0.07 | +9 | 28% |
| 4.0 | either | 0 | 0% | 0 | — | — | — | — | 0 | — |

What this shows:
- **A higher threshold shrinks the book, not the turnover rate.** Turnover per $ of GMV stays at 25–29% a day from 2.25 to 2.75. Total costs fall only because less money is invested.
- **Signals above 3 almost never happen.** The OU fit requires a 30-day reversion time, which caps how far a residual gets from its mean. |s| above 3 occurs on about 5% of days, and above 4 never.
- **The hedge is the turnover.** In the 2.25/2% run, alpha positions turn over 5.3% of GMV a day and the hedge 20.3%; at 2.75 the hedge share is 88%. The hedge is re-solved daily against 60-day betas to PCA factors that rotate day to day, so the hedge book churns even when no alpha trade happens.
- **Bigger positions hurt.** Going from 2% to 5% per name roughly doubles GMV, but the net Sharpe at 2.25 falls from 0.40 to 0.14 and costs rise to 63% of gross PnL. Larger positions concentrate in the names with the biggest volume caps and take longer to fill under the 3% cap.
- **Best setting:** entry 2.25 is the best threshold tested. To compress turnover further, stabilize the hedge rather than raise the threshold: re-hedge only when net factor exposure drifts past a tolerance, or hedge with stable economic factors (DV01 plus a credit-spread beta) instead of daily PCA betas.

**Statistical caveat.** The standard error of a Sharpe ratio over 5.8 years is about 0.42, and about 0.51 over the 3.8-year test period. Twenty-four strategy configurations were tried in total. The 2023–26 test period has now been looked at more than once, so it no longer counts as a clean holdout for any further choices. None of the results, including k = 1, clears a multiple-testing-adjusted bar. They are evidence of direction, not proof of profitability.

## 5. Look-ahead audit

The information rule is that a decision at 3:45PM on T may use EOD data through T−1, the 3PM snapshot of T, and corporate actions declared by T.

### 5.1 Data layer ([src/data_loader.py](../src/data_loader.py))

| Item | Finding | Status |
|---|---|---|
| **Split inference** (added this session) | **Leak found.** It originally confirmed a split by checking that the new price level held on the *next* day's close. The total return for split day s, visible at s+1, therefore depended on close(s+1), which is the close of the decision day itself. | **Fixed.** The check now uses only closes s−2…s and the 3PM price of s. Same result on the real data (BBAG and USFR only). Covered by `test_inference_is_causal` and by the real-data perturbation tests on 2021-04-13 and 2022-03-25. |
| Inferred split visible at T | An inferred row has declared_date = ex date and is derived from close T. | The strategy filters out `inferred` rows when computing the day-T partial return (an AST test pins this). The ledger still applies the split at the open of T. This is economically valid: the 9 recorded splits were all announced 16–37 days ahead. |
| Calendar | The intersection of EOD and 3PM dates. Whether a date has a 3PM snapshot is known on that date. | OK |
| Risk-field cleaning | Per-observation thresholds; no full-sample statistics. | OK |
| Total return, row t | Uses close t and the split/dividend going ex on t. It is first visible at t+1. | OK |
| Dividends | Paid on the ex date to holders at the T−1 close; declared ≤ ex always holds. | OK |
| **Universe (survivorship)** | The 213 ETFs come from a symbology file built in 2026. Funds that closed during 2020–26 are absent, and none of the included funds delist. | **Not fixable with the supplied data.** It mildly flatters any long-biased strategy and matters less for a hedged one. Late listers enter only after 252 days of history. |

### 5.2 Engine ([src/context.py](../src/context.py), [src/backtester.py](../src/backtester.py))
- `DecisionContext` exposes only `history()` (rows < T), `eod_row(lag ≥ 1)` (lag 0 raises an error), the day-T 3PM snapshot, and corp actions declared by T.
- Fills use day-T close and volume, as the rules require. Neither is visible to the strategy.
- Risk sizing uses 3PM prices.
- The existing `test_poisoning_day_T_and_future_does_not_change_decisions` still passes.

### 5.3 Strategy
- **Inputs:** every input comes through the public context. An AST test fails on any `ctx._…` access.
- **Estimation windows:** PCA, betas, the OU fit, ADV and the volatility filter all use trailing windows ending at T−1. There is no full-sample normalization.
- **Partial-day return:** the 3PM price of T over the T−1 close, using only supplied, already-declared corp actions.
- **Position state:** the long/short hysteresis state depends only on past s-scores.
- **Hedge basket:** fixed by market segment. It does use 2026 knowledge that these are the benchmark funds, but they were the largest in each segment throughout the sample.

### 5.4 End-to-end perturbation tests ([tests/test_lookahead.py](../tests/test_lookahead.py))
For a decision date T, the test rebuilds `MarketData` **from the raw files** with the day-T EOD row scrambled (all fields × U(0.3, 3)), every later EOD and 3PM row deleted, and every corp action declared after T deleted. It then requires every target and signal dated ≤ T, and every daily PnL dated < T, to equal the clean run **exactly**.
- **Synthetic data:** 30 ETFs with a factor-plus-OU structure, T at 3 dates. Passes.
- **Control:** a strategy that reads the day-T close **fails** the check, so the test has the power to catch a leak.
- **Real data:** default strategy, T ∈ {2021-04-12, 2021-04-13, 2022-03-24, 2022-03-25, 2023-03-13, 2025-04-07}, covering both inferred splits, the SVB week and the April 2025 tariff shock. All 6 pass, with the strategy trading in every window.

### 5.5 Research process (data snooping)
- v0 parameters were taken from the literature before running anything.
- The v0 → v1 changes were made after seeing v0's PnL. They were justified by turnover diagnostics and leave the signal untouched, and they are disclosed above.
- The grid result is reported with a selection rule fixed before seeing the grid, plus the full table, so the cost of selection is visible.
- The IC t-stats are corrected for overlapping windows.

## 6. Versus long-only buy-and-hold of liquid ETFs

**Benchmarks:** each benchmark buys on the strategy's first trading day (2021-01-05) through the same engine, with the same 3% volume cap and $0.0035/share cost.
- **Liquid-10:** equal $ in the 10 ETFs with the highest trailing 60-day median $ volume on the buy date (HYG, LQD, TLT, JNK, AGG, IEF, BND, EMB, VCIT, TIP), bought once and held.
- **Sizes:** $10MM (1×, unlevered), and $57MM, the gross the strategy is allowed (5.7×, with zero financing cost under the project rules).
- **AGG:** $10MM on its own.

**Excess return over T-bills:** the project rules set financing to zero. To be realistic, I use BIL's daily total return as the T-bill rate. Capital earns it and the net market value is financed at it, so excess return = (PnL − rf × net MV) / $10MM. Short borrow fees are ignored. They would cost the strategy roughly $50–100K a year at 0.25–0.5% on its ~$20MM short book, and a few $K a year for the slow variant.

Trading period 2021-01-05 → 2026-10-23:

| | Net PnL $K | Ann. return | Ann. vol | Sharpe (rules, rf = 0) | Max DD $K (%) | Corr. with Liquid-10 | Excess return over T-bills | Sharpe, excess |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Liquid-10 buy & hold, $10MM (1×) | −175 | −0.30% | 5.65% | −0.05 | 2,022 (19.9%) | 1.00 | −2.51% | −0.45 |
| Liquid-10 buy & hold, $57MM (5.7×) | −996 | −1.74% | 32.2% | −0.05 | **11,524 (106%)** | 1.00 | −14.3% | −0.45 |
| AGG buy & hold, $10MM | −294 | −0.51% | 5.01% | −0.10 | 1,747 (17.4%) | 0.96 | −2.79% | −0.56 |
| Strategy v1 (default) | −136 | −0.24% | 3.22% | −0.07 | 645 (6.3%) | −0.01 | −0.15% | −0.05 |
| **Strategy, walk-forward pick** (entry 2.25, exit at mean, no 3PM) | **+401** | 0.70% | 1.74% | **0.40** | **254 (2.5%)** | −0.01 | +0.62% | 0.35 |
| Strategy k = 1 (lead, not selected) | +2,577 | 4.49% | 4.87% | 0.92 | 557 (5.1%) | 0.01 | +4.38% | 0.90 |

Net PnL by calendar year ($K):

| Year | Liquid-10 1× | Liquid-10 5.7× | AGG 1× | Strategy v1 | Walk-forward pick | k = 1 |
|---|---:|---:|---:|---:|---:|---:|
| 2021 | 51 | 290 | −106 | −83 | 28 | 636 |
| 2022 | −1,533 | −8,740 | −1,259 | 127 | 158 | 28 |
| 2023 | 580 | 3,304 | 457 | −208 | 152 | 821 |
| 2024 | 188 | 1,072 | 109 | −72 | −44 | 703 |
| 2025 | 636 | 3,623 | 585 | 129 | 97 | 613 |
| 2026 YTD | −96 | −545 | −80 | −28 | 11 | −225 |

Chart: [residual_reversion_vs_buyhold.png](residual_reversion_vs_buyhold.png).

**Takeaways:**
- **Being long credit ETFs did not pay over this window.** The 2022 rate shock (−$1.5MM on $10MM) was not earned back by October 2026. Against T-bills, holding the liquid basket lost about 2.5% a year.
- **Leverage is not a free substitute for alpha.** The 5.7× version has the same Sharpe as 1× under the rules, but a 106% peak-to-trough loss in 2022. It would have been margin-called. With realistic financing it loses 14% a year over cash.
- **The relative-value strategies are a different kind of return.** Correlation with the basket is about zero, and they made money in 2022 when the basket lost 15%. Even v1, slightly negative overall, had a much smaller and shorter drawdown. The walk-forward pick had 1/8 of the basket's drawdown for a better total result.
- **Diversification:** because the correlation is near zero, a strategy with even a modest positive Sharpe would improve a long credit allocation. Note that under the project's capital rules both can't run at full size at once.

**Data issue that affects this comparison.** The supplied `etf_dividends_splits` file has about 205 cash distributions a month in most months but only about 42 a month for Jan–Jul 2025, and 37 in Jan 2026. 79% of monthly payers have fewer than 10 payments recorded in 2025. Missing distributions are simply not paid in the backtest. I estimated the income each run would have received from those months, using each ETF's median 2024 payment:

| Run | Estimated missing income ($K) |
|---|---:|
| Liquid-10 1× | 67 |
| Liquid-10 5.7× | 384 |
| AGG 1× | 52 |
| Strategy v1 | 134 |
| Walk-forward pick | 34 |
| k = 1 | 161 |

All runs are understated by similar amounts relative to their size, so the comparison's conclusions hold. The loader should still impute or flag these gaps, and BIL's 2025 total return, used here as the T-bill rate, is understated for the same reason.

## 7. Suggested next steps

1. **Stabilize the hedge (biggest cost lever, Section 4b).** Re-hedge only when net factor or DV01 exposure drifts past a tolerance, or hedge on stable economic factors (DV01 plus a credit beta) instead of daily PCA betas.
2. **Confirm k = 1 properly.** Cross it with the slow trading rule (entry 2.25, exit at the mean, no 3PM), add the HYG/credit factor as an explicit hedge constraint, and judge it only on a period not yet used for selection, or by cross-validation by year.
3. **Scale the slow variant carefully.** It uses ¼ of the allowed gross, and simply raising the per-name cap hurt (Section 4b). Add more names rather than bigger positions, with volume-aware sizing.
4. **Cost-aware trading.** Trade only when the expected reversion (|s| × σ_eq) exceeds the round-trip cost. This targets the main failure directly rather than through thresholds.
5. **Second signal: NAV premium/discount** (the `fnav` field). It is a separate mean-reverting source for bond ETFs and may combine well with this one.
6. **Fix the dividend gap** (Section 6). Impute the missing 2025/Jan-2026 distributions in the loader, or at least flag them, so total returns and benchmark comparisons aren't understated.
