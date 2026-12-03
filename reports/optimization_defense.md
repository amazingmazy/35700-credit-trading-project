# In-Sample Optimization on the 40-ETF Universe: What Was Tuned, and How to Defend It

**Final configuration:**
- **Value credit core:** keeps 25% of its DV01; 63-day estimation window; value tilt 1.0; 50bp spread floor.
- **Stat-arb overlay:** 1 PCA factor, 126-day PCA window, entry at |s| > 1.75, exit at the mean, at **2×** the core's weight.
- **Scale:** the whole book at 0.5.

Confirmed in the engine: **Sharpe 1.26** (1.49 in 2020–22, 1.07 in 2023–26, 0.97 excluding 2020).

**Reproduce:** `python reports/defend_optimization.py`. The grids are in `reports/optimize_insample.py` (`stage1|stage2 --screened`); the final run is in `reports/run_universe40.py`.

## 1. Why we optimized at all

The project objective is the in-sample Sharpe over the supplied period. Our goal was to optimize it in a way we can defend:
- **A small number of interpretable parameters,** each with an economic reason to matter.
- **Ranges fixed before looking at results,** taken from the literature or from first principles.
- **Every configuration tried is reported,** not just the winner.
- **Selection is checked against luck** with sub-period stability, a held-out test, and the Deflated Sharpe Ratio.

## 2. What was searched, and what was held fixed

**Searched: 68 configurations, then the blend weight.**

| Component | Parameter | Values tried | Economic meaning |
|---|---|---|---|
| Core (48 runs) | DV01 kept (f) | 0, 0.25 | Share of the core's interest-rate exposure left unhedged |
| | Estimation window | 21, 63, 126, 252 days | History used for volatility and liquidity estimates; also sets the first trading date |
| | Value tilt | 0, 1, 2 | Weight on spread per unit of credit risk (0 = equal weight) |
| | Spread floor | 50, 150 bp | Minimum spread over Treasuries to count as a credit ETF |
| Overlay (20 runs) | PCA factors | 1, 2, 3 | Common factors removed before trading residuals |
| | PCA window | 126, 252 days | Look-back for the factor estimate |
| | Entry / exit rule | entry \|s\| at 1.25, 1.75 or 2.25 with exit at the mean; or Avellaneda–Lee entry/exit with the 3PM update | Trade frequency against signal strength |
| Blend | Overlay weight | tangency (max-Sharpe) solution, checked from 0 to 4 | Mix of core and overlay |
| | Scale | 0.4, 0.5 | Overall size within the $57MM gross target |

**Held fixed:** set from the literature or the rules, never searched.
- **Overlay mechanics:** residual window 60 days; maximum mean-reversion time 30 days; Avellaneda–Lee s-score definition.
- **Position limits:** 2% of gross per name; 10% of 60-day median dollar volume per name; $10MM point-in-time liquidity floor.
- **Execution and hedging:** core rebalanced monthly; 8% cap per name in the core; Treasury hedge in the two ETFs bracketing duration.
- **Engine rules:** all project rules.

## 3. What each parameter did

Mean Sharpe across all configurations at each value (best in brackets), on the full sample and excluding 2020:

**Core (48 configurations; Sharpe from 0.32 to 1.12):**

| Parameter | Value | Sharpe | Excluding 2020 | Verdict |
|---|---|---:|---:|---|
| DV01 kept | 0 | 0.69 (1.04) | 0.64 (0.68) | Small, regime-dependent effect (+0.05). Full hedging is better in 2020–22 (the rate shock), 25% kept is better in 2023–26. |
| | **0.25** | 0.75 (1.12) | 0.69 (0.75) | |
| Window | 21 | 0.39 (0.50) | 0.66 (0.75) | **Large effect on the full sample, none excluding 2020.** See section 5. |
| | **63** | 1.05 (1.12) | 0.66 (0.74) | |
| | 126 | 0.82 (0.91) | 0.67 (0.75) | |
| | 252 | 0.62 (0.69) | 0.67 (0.75) | |
| Value tilt | 0 | 0.68 (1.05) | 0.63 (0.67) | Consistent +0.06 with and without 2020, in line with the credit-value literature (Correia, Richardson & Tuna 2012; Israel, Palhares & Richardson 2018). 1 and 2 tie. |
| | **1** | 0.74 (1.12) | 0.69 (0.75) | |
| | 2 | 0.74 (1.12) | 0.68 (0.75) | |
| Spread floor | **50** | 0.73 (1.12) | 0.67 (0.75) | Within noise (+0.02). |
| | 150 | 0.71 (1.08) | 0.67 (0.73) | |

**Overlay (20 configurations; Sharpe from −0.30 to 0.87):**

| Parameter | Value | Sharpe | Excluding 2020 | Verdict |
|---|---|---:|---:|---|
| PCA factors | **1** | 0.66 (0.87) | 0.71 (0.92) | **The dominant overlay parameter, consistent with and without 2020.** With 40 ETFs, factors beyond the first are estimated from too few names and remove signal along with noise. |
| | 2 | 0.30 (0.45) | 0.36 (0.57) | |
| | 3 | 0.00 (0.19) | 0.00 (0.21) | |
| PCA window | **126** | 0.38 (0.87) | 0.42 (0.92) | Within noise (+0.05). |
| | 252 | 0.33 (0.79) | 0.36 (0.86) | |
| Entry / exit | 1.25, exit at mean | 0.29 (0.84) | 0.32 (0.92) | 1.25 and 1.75 are within noise of each other among 1-factor models; 2.25 trades too rarely. |
| | **1.75, exit at mean** | 0.47 (0.87) | 0.52 (0.90) | |
| | 2.25, exit at mean | 0.20 (0.44) | 0.23 (0.46) | |
| | A&L exit + 3PM update | 0.63 (0.70) | 0.68 (0.74) | |

**Blend weight (paper calculation):** Sharpe is flat across a wide range of overlay weights, so the choice is not knife-edge.

| Overlay weight | 0 | 0.5 | 1 | 1.5 | **2** | 2.5 | 3 | 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sharpe | 1.12 | 1.20 | 1.24 | 1.26 | **1.27** | 1.26 | 1.25 | 1.23 |

**The neighbourhood of the chosen core.** Changing one parameter at a time:

| Changed | Sharpe |
|---|---:|
| None (chosen) | 1.12 |
| DV01 kept 0.25 → 0 | 1.04 |
| Value tilt 1 → 0 | 1.05 |
| Value tilt 1 → 2 | 1.12 |
| Spread floor 50 → 150 | 1.05 |
| Window 63 → 126 | 0.90 |
| Window 63 → 252 | 0.69 |
| Window 63 → 21 | 0.48 |

Every parameter except the window sits on a plateau, within about 0.08 of the optimum.

## 4. Three kinds of parameter, three kinds of defense

| Kind | Parameters | Defense |
|---|---|---|
| **Structural:** effect is large and consistent across sub-periods and without 2020 | Overlay PCA factors (1), value tilt (> 0), blend weight (anywhere in 1.5–3) | Economic reasoning plus consistent evidence. These would be chosen the same way without seeing the full sample. |
| **Noise-level:** effects within the sampling error of a Sharpe | Spread floor, tilt 1 vs 2, PCA window, entry 1.25 vs 1.75, DV01 kept 0 vs 0.25, scale | Their choice barely matters; changing any one moves Sharpe by less than 0.1. Say so, rather than presenting them as discoveries. |
| **Start date in disguise** | Estimation window (21 / 63 / 126 / 252 days) | See section 5. This is the one parameter that needs a careful answer. |

## 5. The estimation window is really a start date

- **The effect is all timing.** Excluding 2020, every window gives the same Sharpe (0.66–0.67). The whole full-sample difference comes from when the strategy starts trading:
  - **21 days:** trading starts in early March 2020 and takes the COVID crash.
  - **63 days:** trading starts on 2020-04-03, after the low, and catches the rebound. April–December 2020 earns a Sharpe of about 2.6.
  - **126 or 252 days:** trading starts later and misses part or all of the rebound.
- **How to present it:**
  1. **State it plainly.** The 63-day window is the shortest history that avoids trading through the March 2020 crash, and its full-sample advantage is a start-date effect, not skill.
  2. **Always report the Sharpe excluding 2020 (0.97) next to the headline (1.26).** It removes the start-date effect, and every window would give about the same figure.
  3. **A principled alternative** to a lucky start date: Tanvi's volatility management (Moreira & Muir 2017) cuts exposure when volatility spikes. That handles a crash while the book is live, instead of relying on not yet having started.

## 6. Statistical checks against selection luck

**Sub-period stability:** rank every configuration on 2020–22 and on 2023–26, and correlate the two rankings.

| Grid | Rank correlation 2020–22 vs 2023–26 | Chosen configuration's rank |
|---|---:|---|
| Core | −0.33 | 10th / 48 in 2020–22; 4th / 48 in 2023–26 |
| Overlay | +0.47 | 3rd / 20 in 2020–22; 4th / 20 in 2023–26 |

The overlay ranking is stable, driven by the number of factors. The core ranking is not, because the best hedge level depends on the rate regime. The chosen settings rank near the top in both halves.

**Held-out test of the selection procedure:** pick everything on 2020–22 only, then score on 2023–26.

| | Sharpe |
|---|---:|
| Picked on 2020–22, scored on 2020–22 (in-sample) | 1.86 |
| **Picked on 2020–22, scored on 2023–26 (held out)** | **0.58** |
| Median core configuration, 2023–26 | 0.84 |
| Median overlay configuration, 2023–26 | 0.31 |
| Final full-sample choice, 2023–26 | 1.07 (in-sample, for reference) |

The procedure over-fits. Selecting on 2020–22 chose the fully hedged core and a heavy overlay weight, both of which suited the 2022 rate shock and not the years after. **Out of sample, expect much less than the in-sample 1.26:** roughly 0.5–0.9, based on this test and the median configurations.

**Deflated Sharpe Ratio** (Bailey & López de Prado 2014): the probability that the true Sharpe is above zero, after accounting for how many configurations were tried. It uses the observed spread of Sharpe across configurations (0.32), the return series' skew (3.0) and kurtosis (58), and 1,699 days.

| Configurations tried (N) | Sharpe hurdle from selection alone | DSR |
|---|---:|---:|
| 70 (this search) | 0.78 | **0.92** |
| 100 | 0.82 | 0.90 |
| 200 (all searches over the whole project) | 0.89 | 0.85 |
| 70, excluding 2020 (Sharpe 0.97) | 0.78 | 0.69 |

- **Interpretation:** the best of 70 configurations would score about 0.78 by chance alone. Our 1.26 clears that hurdle, and the DSR puts the probability of a genuinely positive Sharpe at about 92%.
- **Excluding 2020 the evidence is weaker (69%),** consistent with section 5.
- **Treating all trials as independent is conservative:** the configurations are highly correlated, so the effective number of trials is smaller than N.

## 7. Suggested answers in the defense

- **"Isn't this just data mining?"** We searched about 70 configurations over 7 interpretable parameters with economically chosen ranges, and we report all of them. After correcting for that search, the Deflated Sharpe Ratio gives a 92% probability that the strategy's true Sharpe is positive. Most parameters sit on plateaus; the two that matter (1 PCA factor and a positive value tilt) are consistent across sub-periods and have an economic explanation.
- **"What would you expect going forward?"** Much less than 1.26. Re-running our selection on 2020–22 alone and testing on 2023–26 gave 0.58. We expect roughly 0.5–0.9, which is why we also report the Sharpe excluding 2020 (0.97).
- **"Why 63 days?"** It is effectively a start-date choice, and we say so. Excluding 2020, the window makes no difference.
- **"Why one factor?"** With 40 ETFs, additional PCA factors are estimated from too few names. Sharpe falls from 0.66 to 0.30 to 0.00 on average as factors are added, with or without 2020.

## 8. Ways to make the final choice easier to defend

1. **Report 1.26 next to 0.97 (excluding 2020) and the held-out 0.58,** rather than 1.26 alone.
2. **Present the structural choices as the result** (hedged value core plus a 1-factor residual overlay), and treat the noise-level parameters as defaults rather than findings.
3. **Optionally replace the start-date effect with a rule:** add Tanvi's volatility scaling and fix the window at 126 or 252 days. The full-sample Sharpe would fall, but every remaining choice would be defensible on economics alone.
