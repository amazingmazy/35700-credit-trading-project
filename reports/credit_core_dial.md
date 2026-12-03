# Value Credit Core + Duration Dial + Stat-Arb Overlay: Backtest Report

**Code:** [src/strategies/credit_core.py](../src/strategies/credit_core.py) (`ValueCreditCore`, `DurationDial`, `CompositeStrategy`, registered as `credit_core_dial`); overlay [src/strategies/residual_reversion.py](../src/strategies/residual_reversion.py).
**Design rationale:** [lit_review_duration_timing.md](lit_review_duration_timing.md).
**Reproduce:** `python reports/run_credit_core.py && python reports/analyze_credit_core.py`. Full tables are in [credit_core_dial_tables.md](credit_core_dial_tables.md) and charts in [credit_core_dial.png](credit_core_dial.png).
**Sample:** trading runs 2021-01-05 → 2026-10-23 after a 253-day warm-up. Project rules apply ($10MM capital, $60MM gross cap, 3% of volume, $0.0035/share). The core is $20MM (2× capital).

## 1. Bottom line

| | Net PnL | Sharpe (rules) | Sharpe vs T-bills, real financing | Max DD | 2022 PnL |
|---|---:|---:|---:|---:|---:|
| Liquid-10 buy & hold, $20MM | −$350K | −0.05 | −0.45 | 39.2% | −$3.07MM |
| Value core, unhedged | +$1.91MM | 0.35 | −0.22 | 30.9% | −$2.15MM |
| **Proposed: core + dial + overlay** | **+$2.36MM** | **0.62** | 0.19 | 13.7% | −$793K |
| Core + full hedge + overlay (*post hoc*) | +$2.47MM | 0.67 | **0.70** | **8.6%** | **+$121K** |

1. **The value-tilted credit core works.** Same notional, same engine: +$1.9MM against −$350K for buy-and-hold of the most liquid credit ETFs. Its tilt toward spread per unit of credit risk earns about 3.3% a year more than the liquid benchmark.
2. **Hedging duration fixes the rising-rate problem; timing it does not.** Fully hedging the core's DV01 keeps the same PnL (+$2.0MM) and cuts the max drawdown from 31% to 9%. The 2022 loss drops from −$2.15MM to −$65K.
3. **The duration dial adds almost nothing.** Compared with simply holding the dial's neutral point (a fixed 50% hedge), it added $92K over 5.8 years, with a Sharpe of the difference of 0.11. Its monthly correlation with the next month's duration return is 0.008. This matches the literature's warning that duration timing is weak out of sample.
4. **The stat-arb overlay diversifies.** Inside the full book it added $348K with −0.22 correlation to the core, lifting the Sharpe from 0.51 to 0.62.
5. **Recommendation: a fully hedged core plus the overlay.** It is the best configuration on every risk measure. It was added *after* seeing the results (Section 6), but it is exactly the "hedge first" architecture the literature review recommended (Asvanunt & Richardson 2017). One trade-off: a hedged credit book loses in flight-to-quality episodes (SVB in March 2023, the April 2025 tariff shock), when Treasuries rally and spreads widen at the same time.

## 2. What was built (parameters fixed before any backtest)

**Core (`ValueCreditCore`).** Rebalanced on the first trading day of each month.
- **Universe:** credit ETFs whose *own spread* is at least 50bp, with duration 1–15y, 60-day median $ volume of at least $10MM, and 252 days of history. Local-currency EM funds are excluded by name. On average 43 names qualify (range 26–58), with a weighted spread of about 212bp and duration of about 5.0y.
  - *Own spread* = the ETF's yield minus the Treasury curve at the same duration. The curve is built from Treasury ETF yields, with each bucket the **median across fund families**. The vendor `spread` field has prints like SCHO at 499bp and FLOT at −3,782bp, so it is not used.
- **Value score:** own spread divided by the volatility of the rate-hedged return (return − duration/duration_IEF × IEF return, over 252 days). In other words, spread per unit of credit risk.
- **Weights:** equal weight × (1 + 0.5 × value rank score), capped at 8% per name and at 10% of the name's 60-day median $ volume. $20MM notional.

**Duration dial (`DurationDial`).** Same monthly schedule.
- **trend** = mean of sign(excess return of long Treasuries over BIL) across 1-, 3-, 6- and 12-month windows (Moskowitz et al. 2012; Durham 2015).
- **carry** = clip((long Treasury yield − T-bill yield) / 1%, ±1) (Koijen et al. 2018).
- **value** = clip((TIPS real yield − 1%) / 1%, ±1) (Cieslak & Povala 2015; Brooks & Moskowitz 2017).
- The core keeps a fraction **f = 0.5 + 0.5 × mean(trend, carry, value)** of its DV01. The rest is shorted in the two Treasury ETFs (from SHY, IEI, IEF, TLT) that bracket the core's duration. Fixed-f versions (1, 0.5, 0) are the controls.

**Overlay.** The residual-reversion book, using the earlier walk-forward-selected settings (entry 2.25, exit at the mean, no 3PM update). It also has a new "stable hedge" option, which re-hedges only when alpha positions change or exposures drift more than 25%.

**Composite.** Sums component share targets. A component's NaN means "keep its last target". A no-trade band at the book level skips same-side resizes smaller than max($100K, 10% of the position).

## 3. Building up the strategy

Trading days only:

| Configuration | Net PnL $K | Ann. return | Ann. vol | Sharpe | Sharpe vs T-bills | Max DD | Costs $K/yr | Avg GMV $MM | Avg DV01 $K/bp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Liquid-10 buy & hold ($20MM) | −350 | −0.61% | 11.3% | −0.05 | −0.45 | 39.2% | 0.1 | 17.0 | 12.2 |
| Core, unhedged | 1,910 | 3.33% | 9.6% | 0.35 | −0.22 | 30.9% | 3.9 | 20.1 | 9.9 |
| Core, fixed 50% hedge | 1,923 | 3.35% | 6.6% | 0.50 | 0.11 | 17.4% | 4.2 | 30.4 | 5.0 |
| Core + dial | 2,015 | 3.51% | 6.8% | 0.51 | 0.08 | 15.8% | 4.6 | 29.6 | 5.4 |
| Core, fully hedged | 2,001 | 3.49% | 6.8% | 0.51 | 0.54 | 9.2% | 4.5 | 40.9 | 0.05 |
| Core + 50% hedge + overlay | 2,336 | 4.07% | 6.5% | 0.63 | 0.23 | 14.9% | 41.6 | 39.9 | 4.6 |
| **Core + dial + overlay (proposed)** | **2,363** | **4.12%** | **6.7%** | **0.62** | **0.19** | **13.7%** | **42.0** | **39.2** | **5.1** |
| Core + full hedge + overlay (post hoc) | 2,466 | 4.30% | 6.4% | 0.67 | 0.70 | 8.6% | 43.4 | 47.5 | −0.25 |
| Overlay alone (stable hedge) | 262 | 0.46% | 1.8% | 0.26 | 0.20 | 3.1% | 35.3 | 13.8 | 0.02 |

*"Sharpe vs T-bills"* charges T-bill interest (BIL total return) on each book's net market value, with capital earning the same rate. The project rules set financing to zero. A book that is long $20MM of credit pays real financing on it, which is why hedged books look much better on this measure.

**Net PnL by year ($K):**

| Year | Liquid-10 | Core unhedged | Core hedged | Core 50% | Core + dial | **Proposed** | Hedged + overlay |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 102 | 290 | 716 | 489 | 520 | **634** | 716 |
| 2022 | −3,067 | −2,145 | −65 | −1,124 | −937 | **−793** | 121 |
| 2023 | 1,159 | 1,709 | 817 | 1,263 | 1,199 | **1,203** | 834 |
| 2024 | 376 | 903 | 538 | 719 | 566 | **575** | 657 |
| 2025 | 1,271 | 1,304 | −151 | 576 | 797 | **837** | −90 |
| 2026 YTD | −191 | −150 | 146 | −2 | −129 | **−93** | 227 |

**Stress windows ($K):**

| Window | Liquid-10 | Core unhedged | Core hedged | **Proposed** | Hedged + overlay |
|---|---:|---:|---:|---:|---:|
| 2021 Q1 (reflation) | −660 | −225 | 233 | **81** | 245 |
| 2022 Jan–Oct (hiking) | −3,566 | −2,809 | −383 | **−1,257** | −180 |
| 2023 Aug–Oct (long-end selloff) | −877 | −569 | −95 | **−249** | −53 |
| 2023 March (SVB) | 465 | 255 | −383 | **1** | −230 |
| 2025 April (tariffs) | 5 | −23 | −304 | **−91** | −263 |

The last two rows show the trade-off. In inflation-driven sell-offs (2021–23), duration is the main loss and hedging it removes most of the damage. In flight-to-quality shocks (SVB, tariffs), Treasuries rally while spreads widen, so the short-Treasury hedge loses money alongside the credit. This is the stock–bond correlation regime point from Campbell, Pflueger & Viceira (2020). The dial's partial hedge sits between the two outcomes.

## 4. Did the duration dial predict anything?

Monthly signal compared with the next month's excess return of long Treasuries (median of TLT, VGLT, SPTL and SCHQ, minus BIL), 70 months:

| Signal | Correlation | t (approx) | Sign hit rate |
|---|---:|---:|---:|
| trend | −0.20 | −1.71 | 58% |
| carry | −0.01 | −0.05 | 43% |
| value | +0.15 | +1.22 | 47% |
| **dial (average)** | **+0.01** | **+0.07** | 55% |

- **Trend** was right where it mattered most: −1 through most of 2022, so the dial kept only 33–42% of DV01. But it whipsawed in 2023–26, which made its overall correlation *negative*.
- **Carry and value disagreed for most of the sample.** In 2021–22, a steep curve (carry +1) offset deeply negative real yields (value −1). In 2023–24 the inverted curve (carry −1) offset high real yields (value +1). Averaging them kept the dial near neutral, and f stayed between 0.32 and 0.97 with a mean of about 0.55.
- **Net effect:** +$92K over a fixed 50% hedge, saving $180K in 2022. That is economically small and statistically zero.

This is consistent with the literature (Thornton & Valente 2012; Bauer & Hamilton 2018): duration-timing evidence is weak out of sample, and 70 months is far too few to separate a 0.3–0.5 IR signal from noise. **I did not tune the dial**, because any re-tuning would be fitted to the one rate cycle we can see.

## 5. Overlay and the stable-hedge fix

| Overlay alone | Net PnL $K | Sharpe | Turnover (× capital/day) | Costs $K/yr |
|---|---:|---:|---:|---:|
| Daily re-hedge (earlier walk-forward pick) | 401 | 0.40 | 0.35 | 38.9 |
| Stable hedge (25% tolerance) | 262 | 0.26 | 0.31 | 35.3 |

**The stable-hedge fix did not work.** It cut turnover only about 12%, because every alpha entry or exit still forces a re-hedge, and the slightly stale hedge cost more in PnL than it saved in costs. It is kept as an option (`hedge_tolerance`), but the evidence says to drop it. Inside the composite, the overlay still contributes +$348K with −0.22 correlation to the core. It made money in 2022 (+$51K standalone) and in March 2023 (+$154K), exactly when the core suffered, so it works as a diversifier even though it is weak on its own.

## 6. Recommended configuration and how much to trust it

**Recommended: value credit core, fully DV01-hedged, plus the overlay.** It has the best Sharpe (0.67 under the rules, 0.70 against T-bills), the smallest drawdown (8.6%), was positive in 2022, and is essentially DV01-neutral (−$212/bp on average).

**Caveats:**
- **Post hoc.** I added this run after seeing the others. It wasn't optimized (there's only one free choice, f = 0, and it's a corner the literature recommends), but it is still a choice made after looking.
- **One rate cycle.** All of 2021–26 is one hiking cycle plus its aftermath. The hedged core's advantage is mostly 2022. In a falling-rate decade the unhedged core would have done better, before financing costs.
- **Flight-to-quality risk.** The hedged book lost $230–263K in the SVB and tariff shocks. A partial hedge (f ≈ 0.25) is a reasonable compromise if those scenarios worry you more than inflation shocks. I'd treat that as a risk preference, not something to optimize on this sample.
- **Things the backtest leaves out:**
  - **Borrow fees.** Shorting about $20MM of SHY/IEI-type ETFs at roughly 0.25% would cost about $50K a year. Treasury ETF borrow is cheap and plentiful.
  - **Leverage.** The book runs at an average GMV of $47.5MM on $10MM of capital, within the rules.
  - **Missing dividends.** The 2025 dividend gap in the supplied data understates both the core's income and the dividends the hedge shorts would have paid, so the two partly offset.
- **Statistical precision.** The standard error of a 5.8-year Sharpe is about 0.42. The differences *between* hedged configurations are not statistically meaningful, but the drawdown reduction from hedging is large and mechanical.

## 7. Look-ahead audit (new code)

- **Inputs:** `credit_core.py` uses only `DecisionContext` public methods: `history()` (rows < T), the 3PM `price`, `universe()`, and the new `symbology()`, which returns static reference data with no prices. An AST test rejects any `ctx._…` access.
- **Schedule:** monthly rebalances are triggered by the first call in a new calendar month, which is known on the day.
- **Estimates:** Treasury-curve medians, own spreads, hedged volatility and dial signals all use trailing windows ending at T−1.
- **Perturbation tests** (rebuild from raw files with the day-T close and all later data scrambled, then require identical decisions through T):
  - Synthetic universe at 3 dates: passes.
  - Real data, full `CreditCoreDial` (core + dial + overlay) on 2022-03-01, 2022-06-15 and 2025-04-07: passes.
  - The control strategy that peeks at the day-T close still fails, so the test can detect a leak.
- **Research process:** core, dial and overlay parameters were fixed before the first backtest and not changed afterwards. The one post-hoc configuration is labeled as such everywhere.

## 8. Next steps

1. **Choose the hedge ratio as a risk preference** (f = 0 for inflation-shock protection, ~0.25 for some flight-to-quality cushion), not by backtest.
2. **Validate the core's value tilt over more history**, with outside data if the rules allow; ETF history before 2020 exists for most of these funds. The core is the main source of return, so it deserves the most scrutiny.
3. **Drop the dial or rebuild it on long history.** As built, it is untestable in-sample. If outside data is allowed, test trend/carry/value duration timing on 1990–2019 Treasury data before using it here.
4. **Overlay:** keep the daily re-hedge, and move the cost work to cost-aware entry (trade only when expected reversion beats the round-trip cost).
5. **Fix the dividend gap in the loader.**
