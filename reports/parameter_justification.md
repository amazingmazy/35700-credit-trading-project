# Parameter Choices and Their Justification (working draft)

**Status:** the decisions below are agreed. Two items still need engine confirmation:
- the **equal-risk overlay weight**, which has only been tested on paper (no engine run yet);
- the **fully hedged core within the blend**, whose standalone run is already confirmed.

**Evidence:** [optimization_defense.md](optimization_defense.md) (full search) and `reports/defend_optimization.py`. Universe: the 40 screened ETFs.

| Parameter | Decision | One-line justification |
|---|---|---|
| Core rate hedge | **Fully DV01-hedged** (f = 0) | The core is a credit-spread strategy; rate exposure is unrewarded risk we can hedge cheaply. Costs about 0.08 of in-sample Sharpe. |
| Estimation window | **One quarter (63 trading days)** | Standard horizon for volatility and liquidity estimates; the window choice has no effect on performance outside 2020. |
| Value tilt | 1 (weights from about 0× to 2× equal weight by value rank) | Overweight funds paying the most spread per unit of credit risk (credit-value literature). |
| Spread floor | 50bp over Treasuries | Separates funds that carry credit risk from government, TIPS and international-government funds. |
| Overlay factors | 1 PCA factor (rates level) | Removes rates; trades mean reversion in credit spreads plus fund-specific moves. 2 and 3 were tested and were weaker. |
| Overlay entry | \|s\| threshold: 1.25 (Avellaneda–Lee) or 1.75 | Standard stat-arb entry; the two are within noise. |
| Overlay weight | **Equal risk:** scale the overlay so its trailing-quarter volatility matches the core's | A rule, not a fitted number; uses the same quarterly window. |

---

## 1. Core: fully hedged

- **What it does:** every month the core's DV01 (its sensitivity to Treasury yields) is fully offset with short positions in the two Treasury ETFs that bracket its duration (from SHY, IEI, IEF, TLT).
- **Why:**
  - The strategy is a credit-spread strategy. Rate exposure is a different risk with no expected reward in our design, and it caused the 2022 losses: the unhedged core lost $2.19MM in 2022, the hedged core made $107K.
  - Full hedging is the standard way to measure the credit premium (Asvanunt & Richardson 2017), and it needs no rate forecast.
- **Cost in-sample:** the core's Sharpe goes from 1.12 (25% of DV01 kept) to 1.04 (fully hedged). The difference depends on the period: full hedging is better in 2020–22, and 25% kept is better in 2023–26.
- **What it does not remove:** credit-spread risk. The fully hedged core has a beta of 0.98 to HYG's credit-only return, by design.

## 2. Estimation window: one quarter (63 trading days)

**What it controls in the core:**
- the volatility of each fund's rates-hedged return, which is the denominator of the value score;
- the minimum history a fund needs before it can be held.

Liquidity uses a 60-day median dollar volume, which is the same horizon.

**Justification:**

1. **It is the standard horizon.**
   - Three-month realized volatility and three-month average daily volume are standard market measures. For example, Bloomberg's three-month average volume field (`VOLUME_AVG_3M`) is a common liquidity input.
   - The supplied data itself carries option-implied volatility at standard tenors (`vol1M`, `vol3M`, `vol6M`, `vol12M`), with three months among them.
   - Avellaneda & Lee (2010) estimate their residual model on a 60-day window, and our overlay uses the same 60-day residual window.
2. **It balances noise against lag.**
   - A daily volatility estimate from n observations has a relative standard error of about 1/√(2n). That is roughly 15% at 21 days, **9% at 63 days**, and 4% at 252 days.
   - One month is too noisy to rank funds on spread per unit of risk.
   - One year adapts too slowly: it would still reflect pre-2022 calm volatility well into the 2022 rate shock.
3. **One horizon throughout.**
   - The same quarter drives the value score, the liquidity filter, the overlay's residual model and the equal-risk weighting (section 7).
   - Choosing one horizon once leaves fewer free choices to defend.
4. **It does not drive performance outside 2020.**

   | Window | Sharpe, full sample (mean across configurations) | Sharpe excluding 2020 |
   |---|---:|---:|
   | 21 days | 0.39 | 0.66 |
   | **63 days** | 1.05 | 0.66 |
   | 126 days | 0.82 | 0.67 |
   | 252 days | 0.62 | 0.67 |

   Outside 2020 every window performs the same, so the window can be set by convention without claiming it as a source of performance.
5. **What we must disclose.**
   - The window also sets the first trading date. With the sample starting on 2020-01-02, a one-quarter warm-up uses **Q1 2020 as the estimation period**, and trading starts on 2020-04-03.
   - That is just after the March 2020 low, so the full-sample Sharpe benefits from the rebound. A one-month window would have started before the crash; one year would have missed the rebound.
   - We report the Sharpe excluding 2020 alongside the headline, which neutralizes this.

## 3. Value tilt: what it means

**The signal:** for each credit ETF,

> value = own spread ÷ credit volatility

- **Own spread** is the fund's yield minus the Treasury curve yield at the same duration.
- **Credit volatility** is the volatility of the fund's return after removing the duration-matched Treasury return, i.e. how volatile its credit component is.

The result is how many basis points of spread a fund pays per unit of credit risk. It is the "value" idea from the credit-factor literature (Correia, Richardson & Tuna 2012; Israel, Palhares & Richardson 2018): compensation relative to risk.

**The weights:** funds are ranked on value, and the rank is mapped to a score from −1 (worst) to +1 (best).

> weight ∝ equal weight × (1 + tilt × score)

| Tilt | Top-ranked fund | Bottom-ranked fund | Meaning |
|---|---|---|---|
| 0 | 1× equal weight | 1× | Plain equal weight |
| **1** | about 2× | about 0× | Moderate tilt; every fund keeps a weight |
| 2 | about 3× | 0 (the bottom quarter are dropped) | Strong tilt |

**Example, June 2024** (25 eligible funds; equal weight is 4.0% each):

| Highest value | Spread | Credit vol | Weight at tilt 1 | Lowest value | Spread | Credit vol | Weight at tilt 1 |
|---|---:|---:|---:|---|---:|---:|---:|
| SJNK | 379bp | 2.6% | 7.7% | HYMB | 84bp | 5.6% | 0.3% |
| SHYG | 310bp | 2.5% | 7.4% | VCLT | 100bp | 4.1% | 0.6% |
| SRLN | 375bp | 3.2% | 7.1% | SPLB | 103bp | 4.1% | 0.9% |
| SPHY | 331bp | 2.9% | 6.8% | IGLB | 106bp | 3.9% | 1.2% |

- **In practice the tilt is mostly short-duration high yield and loans against long-duration investment grade.** Long IG funds have high credit volatility because their long spread duration amplifies spread moves, while short HY pays a large spread for modest credit volatility.
- **Evidence:** tilt 1 beats tilt 0 by about 0.06 of Sharpe, both on the full sample and excluding 2020. Tilt 2 ties with 1, so the moderate tilt is chosen because it keeps every fund in the book.

## 4. Spread floor: what it does

- **The rule:** only funds whose own spread (yield minus the Treasury curve at the same duration) is at least **50bp** are eligible for the core.
- **Its purpose:** to separate funds that carry credit risk from funds that are essentially government risk.

| Fails the 50bp floor (June 2024) | Own spread | Why |
|---|---:|---|
| SCHP (TIPS) | −227bp | Real yield, below nominal Treasuries |
| IAGG, IGOV (international aggregate and government) | −146bp | Non-US government yields |
| IEI, SHY, SCHO, SCHR, IEF, TLT, SHV, TLH, GOVT | −13 to +6bp | Treasuries |
| VCSH, SPSB (short IG), AGG (aggregate) | 48–50bp | Borderline: short, high-grade IG and Treasury-heavy aggregates |

- **Why 50bp:** it sits between government risk (about 0bp) and the lowest-spread genuine credit funds (short IG, about 50–60bp). The borderline short-IG funds move in and out of the core over time.
- **Why not 150bp:** a 150bp floor would drop all 16 investment-grade and aggregate funds and leave a pure high-yield/loan/EM book. That is no longer the diversified credit core we set out to build. It also scored slightly lower (1.05 vs 1.12), which is within noise.

## 5. The PCA overlay: what it is

**What it does each day:**
- Take the last 126 days of returns for the liquid ETFs in the universe.
- Extract the first principal component: the single portfolio that explains the most common variation.
- Regress each ETF on it over the last 60 days.
- The leftover (the residual) is the part of each ETF's return not explained by that common factor.
- When an ETF's accumulated residual is unusually far from its typical level, bet that it reverts (section 6).
- Hedge the resulting book so it has no exposure to the factor and no DV01.

**What the factor actually is.** Checked at six dates from 2021 to 2026:

| | Share of variance | Correlation with IEF (rates) | Correlation with HYG credit-only return |
|---|---:|---:|---:|
| Factor 1 | 61–76% | **0.86–0.96** | −0.08 to 0.52 |
| Factor 2 | 8–21% | −0.37 to 0.48 | **0.78–0.95** (in absolute value) |

- **Factor 1 is the rates level.** In a bond-ETF universe the dominant common move is Treasury yields.
- **Factor 2 is the credit-spread level.**

**So with one factor, the overlay removes rates and trades the rest:** mean reversion in credit spreads plus fund-specific dislocations. It buys funds whose credit component has sold off more than usual and shorts those that have rallied. That is why:
- **It carries a modest credit beta:** 0.11 to HYG's credit-only return (correlation 0.28), and it earned a good share of its PnL in post-stress rebounds.
- **The 2-factor version is weaker.** Removing the credit factor too leaves only fund-specific dislocations. It is truly credit-neutral (beta 0.001), but its Sharpe is 0.45 against 0.87.

**Why not 2? It was tested.** On average across configurations, 1, 2 and 3 factors scored 0.66, 0.30 and 0.00. Two honest ways to present it:
- **Keep 1 factor (recommended),** and describe it accurately as *rates-neutral credit mean reversion*. Its credit beta is small next to the core's (0.98).
- **Switch to 2 factors** if the defense needs a market-neutral stat-arb story. The Sharpe is lower, but it is uncorrelated with credit.

## 6. Entry threshold |s|

- **What s is:** the s-score is how far an ETF's accumulated residual is from its estimated equilibrium level, in units of that residual's typical deviation. It comes from an Ornstein–Uhlenbeck fit (Avellaneda & Lee 2010).
- **The rule:** enter when |s| exceeds the threshold (long if s is very negative, short if very positive), and exit when s returns to 0.
- **Settings:** Avellaneda & Lee use 1.25 as the standard entry.

| Entry | Sharpe, 1-factor overlay |
|---|---:|
| 1.25 (literature standard) | 0.84 |
| 1.75 (in-sample best) | 0.87 |
| 2.25 | 0.44 (trades too rarely) |

- **Recommendation:** use **1.25**. It is the published standard, and 0.03 of Sharpe is noise, so it removes one tuned parameter from the defense.

## 7. Overlay weight: equal risk instead of a fitted number

- **The previous approach:** the overlay was weighted at the max-Sharpe ("tangency") solution, which is fitted to the sample.
- **The rule instead:** each day, size the overlay so that its **trailing one-quarter volatility equals the core's**, using only past data. The same quarterly window as everywhere else.

**Paper results** (fully hedged core, 1-factor overlay at entry 1.75):

| Weighting | Overlay weight | Sharpe | Excluding 2020 |
|---|---|---:|---:|
| Core alone | 0 | 1.04 | |
| Fixed 1× | 1 | 1.16 | |
| Fixed 2× | 2 | 1.20 | |
| Tangency (fitted to the sample) | 2.37 | 1.20 | |
| **Equal risk, trailing 63 days** | **median 3.4× (middle half 2.2–4.8×)** | **1.32** | **1.09** |
| Equal risk, trailing 126 days | median 3.3× | 1.28 | 1.06 |
| Equal risk, trailing 252 days | median 3.4× | 1.17 | 0.94 |

**Why it works:**
- The weight adapts to how much each sleeve is moving, so neither sleeve dominates when its volatility spikes.
- Each sleeve contributes about the same risk. The overlay is roughly a third as volatile as the core, so it needs about 3× the weight.
- It has no fitted parameter beyond the shared quarterly window, and it beats the fitted weight.

**Before relying on it:**
- **The engine run will be lower.** At 3–5× weight the overlay hits the 3% volume cap and the $57MM gross target more often. The paper calculation also applied a cap of 5× on the multiplier, which needs a stated reason.
- **It needs proper implementation:** inside the strategy, using each sleeve's own trailing simulated PnL, causally, and covered by the look-ahead tests.

## 8. Next steps

1. Implement the equal-risk weighting in the combiner (causal, tested).
2. Re-run the fully hedged core + 1-factor overlay (entry 1.25) + equal-risk weighting in the engine on the 40 ETFs.
3. Update `optimization_defense.md` with the confirmed numbers. The selection now uses fewer tuned parameters: the hedge, window, entry and weight are all set by rule or convention. The remaining in-sample choices are the value tilt (1 vs 2), the spread floor and the number of PCA factors.
