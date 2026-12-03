# Should the rebalancing rule depend on volatility?

**Question (user):** "In low-vol environments there is little displacement and less reason to rebalance; in high-vol
environments, the opposite." Should WHEN / HOW MUCH we trade back toward the target depend on market volatility?

**Short answer.** No vol-dependent band beats the current fixed 10% band by more than noise. A fixed band already
does what the hypothesis asks for: the current book trades on 5% of calm days and on 15% of stressed days. The one
robust result runs one way only. Any rule that slows trading when vol rises loses badly, all of it in the March 2020
crash: weekly or monthly calendars, a schedule that lengthens in high vol, and slow partial adjustment. Speeding up
in high vol helps at most marginally (+0.04 Sharpe, about 1.7 paired SE). Keep a fixed 5–10% band for the base book
and the team book, and never add a rule that delays de-risking.

Files in this folder:
- Code: `rebal.py` (rules), `run_all.py` (engine runs, parallel, cached in `runs/*.pkl`) and `analyze.py` (tables).
- Results: `results/summary.csv`, `regime_pnl_pct.csv`, `regime_sharpe.csv`, `vol_state.csv`, `mechanism.csv` and
  `analyze_output.txt`.

---

## 1. Two separate questions

- **(a) Rebalancing.** How far may holdings drift from a given target before we trade, and do we trade all the way
  back? This is the user's idea, and it is what this study varies.
- **(b) Sizing.** How big is the target? The base book already scales gross by the vol timer:
  `m = clip(sigma_ref / sigma, 0, 1/0.6)`.

The two interact. Most of the book's "displacement" is not price drift. It is the target itself moving, as the vol
multiplier and the inverse-vol weights change (`results/mechanism.csv`). In the zero-band run, the median one-day L1
gap between the book and the new target is:

| vol state (sigma_t / sigma_ref, known at T) | days | median daily L1 gap | median vol multiplier | median half-spread (bp) |
|---|---|---|---|---|
| calm (< 0.8) | 962 | 1.8% | 1.67 (capped) | 0.83 |
| normal | 376 | 2.1% | 1.06 | 0.90 |
| stressed (> 1.25) | 341 | 2.3% | 0.56 | 1.00 |

So in high vol the target moves toward lower risk. Tracking it fast is how the vol timer earns its return, which
argues for a narrower band, or at least not a wider one, when vol rises.

**How this engine charges costs.**
- It charges commission only: $0.0035 per share filled at the close (`src/execution.py`, `src/portfolio.py`).
- It charges no bid-ask spread and no market impact. Beyond the commission, the 3%-of-volume cap is the only
  friction.
- Commission per share does not rise with vol, so under the engine's rules the case for wider bands in high vol is
  absent.
- As a sensitivity I add an after-the-fact half-spread charge: |shares traded| × close × the 3PM half-spread from
  `md.snap`, capped at 25bp. Its median rises only from 0.83bp to 1.0bp between calm and stressed days, although it
  spikes 2–10x for some funds in March 2020.
- All costs are small. The current book pays about $36K of commission plus about $58K of estimated spread over
  6.8 years, or about 14bp a year on $10MM.

## 2. Literature

| Source | What it implies here |
|---|---|
| [Davis & Norman (1990), *Portfolio Selection with Transaction Costs*, Math. of OR](https://doi.org/10.1287/moor.15.4.676) | With proportional costs the optimal policy is a no-trade region around the target, and you trade only the minimum needed to reach its boundary. A band is the right structure, not a calendar. |
| [Leland (1999), *Optimal Portfolio Management with Transaction Costs and Capital Gains Taxes*, Berkeley WP](https://escholarship.org/uc/item/0fw6k0hm) ([1996 version](https://econwpa.ub.uni-muenchen.de/econ-wp/fin/papers/9610/9610004.html)) | Multi-asset no-trade region. Trading to the band edge instead of rebalancing to target on a schedule cuts costs sharply for similar tracking error. Band width is set by costs relative to the tracking loss. |
| [Janeček & Shreve (2004), Finance & Stochastics](https://doi.org/10.1007/s00780-003-0113-4) (also Rogers 2004, "Why is the effect of proportional transaction costs O(δ^{2/3})?") | Small-cost asymptotics: band half-width ∝ (λ/γ)^{1/3} (π*(1−π*))^{2/3}. **σ cancels** for a given target weight, because the tracking penalty and the drift speed both scale with σ². High vol already produces more trades through faster drift. The band should widen with vol only through costs: if λ ∝ σ, width ∝ σ^{1/3}, i.e. k ≈ +1/3, a weak effect. |
| [Donohue & Yip (2003), JPM](https://doi.org/10.3905/jpm.2003.319894) | Numerically optimal multi-asset rebalancing trades to the band boundary, not to target. Bands depend on costs, volatilities and correlations, and fixed calendar or fixed-% rules are dominated. |
| [Masters (2003), *Rebalancing*, JPM](https://doi.org/10.3905/jpm.2003.319883) | Practical cube-root corridor rule. Width rises with transaction cost and risk tolerance and falls as the tracking-error variance per unit of deviation rises. Riskier deviations get narrower corridors, so a band set in risk units narrows when vol is high. |
| [Sun, Fan, Chen, Schouwenaars & Albota (2006), JPM](https://doi.org/10.3905/jpm.2006.611801) ([SSRN WP](https://doi.org/10.2139/ssrn.639284)) | Dynamic programming over certainty-equivalent tracking loss plus costs. It beats calendar and 5% tolerance rebalancing, and the no-trade region's shape comes from the covariance matrix, i.e. it is a risk-based band. |
| [Kritzman, Myrgren & Page (2009), JOIM](https://joim.com/optimal-rebalancing-scalable-solution) ([SSRN](https://papers.ssrn.com/abstract=1340013)) | A quadratic (Markowitz–van Dijk) heuristic matches dynamic programming and scales to many assets. Trade when the tracking-error cost of the deviation exceeds the trading cost, a band in risk units. |
| [Dybvig (2005), *Mean-Variance Portfolio Rebalancing with Transaction Costs*, WP](https://dybfin.olin.wustl.edu/teaching/topicsquantfin19-3/papers/tcost1per3.pdf) | Exact single-period mean-variance solution: a no-trade region measured in mean-variance (tracking) loss, with partial trades toward the boundary. |
| [Gârleanu & Pedersen (2013), *Dynamic Trading with Predictable Returns and Transaction Costs*, JF](https://doi.org/10.1111/jofi.12080) | Trade a constant fraction toward an "aim" portfolio. The rate rises with risk aversion × variance relative to costs. With costs proportional to risk, which is their calibration, the trading rate does not depend on vol. Partial adjustment suits fast, transient signals; a persistent de-risking signal wants fast adjustment. |
| [Harvey, Mazzoleni & Melone (2025), *The Unintended Consequences of Rebalancing*, NBER w33554](https://www.nber.org/papers/w33554) (SSRN 5122748) | Predictable calendar and threshold rebalancing by large funds is front-run, with about 17bp of next-day price pressure, roughly $16bn a year. A predictable schedule has a hidden cost, which is one more reason against calendar rules. At $10MM our own impact is negligible. |
| [Moreira & Muir (2017), *Volatility-Managed Portfolios*, JF](https://doi.org/10.1111/jofi.12513); [Barroso & Detzel (2021), JFE](https://doi.org/10.1016/j.jfineco.2021.02.009) | Question (b). Vol scaling raises Sharpe, but the turnover it creates, which is concentrated in high-vol periods, eats much of the gain once realistic costs are charged. The cost of vol timing sits in the high-vol trades, but those trades are also where its benefit lies. |
| [NBIM (2018), *No-trade band rebalancing rules*, discussion note](https://www.nbim.no/contentassets/8cb41f89dce345f5a6a295238f7872fb/no-trade-band-rebalancing-rules-expected-returns-and-transaction-costs.pdf) | Practitioner evidence. Wider bands save cost and allow more drift, and differences between sensible bands are small. |

**What the literature predicts:**
1. Use a band, not a calendar.
2. Trade to (or toward) the band edge.
3. With constant proportional costs the optimal band does not depend on σ.
4. If costs rise with vol, the band should widen only weakly (about σ^{1/3}).
5. If the band is measured in risk (tracking-error) units, the weight band narrows in high vol.
6. None of this supports slowing down when the target itself moves fast.

I found no paper that tests a band explicitly scaled by market volatility, and the theory above suggests the
effect should be second order.

## 3. Experiments

**Base book.**
- Tanvi's `VolManagedCredit`, early start (`EarlyVolMgd`, trading from Feb 3, 2020).
- The target book is identical in every run; only the rebalancing rule changes (`rebal.py`).
- σ_t is the vol timer's EWMA vol through T−1, and σ_ref is the median of its earlier values. Both are point in time
  and are the same numbers that set the exposure multiplier.

**Rules:**
- **Fixed band b:** trade fully to target if L1(target − current) / gross ≥ b.
- **Vol band:** b_t = b0 (σ_t/σ_ref)^k, clipped to [b0/4, 4·b0]. k < 0 narrows the band in high vol; k > 0 widens it,
  which is the user's hypothesis.
- **Calendar:** trade fully on the first trading day of each week or month.
- **Vol calendar:** trade fully when the days since the last trade reach n_t = clip(round(5·(σ_ref/σ_t)^k), 1, 21).
  k = +1 trades faster in high vol; k = −1 trades slower.
- **Cost-aware rules:**
  - Edge: a band, but trade only far enough to land at half the band (Davis–Norman / Leland).
  - G-P: Gârleanu–Pedersen partial adjustment, w ← w + a(target − w) every day.
  - TE band: trade when the annualised tracking error of (target − current) reaches τ% of capital, using a 60-day
    covariance. This is the Kritzman / Sun risk-unit band, and its weight band narrows in high vol.

**Metrics:**
- Sharpe is the project formula over all 1,699 days.
- dSR is the Sharpe difference vs the current 10% band. Its SE comes from a paired moving-block bootstrap (21-day
  blocks, 1,000 draws).
  - The stand-alone Sharpe SE is about 0.39. Every rule holds the same target, though, so their PnLs are highly
    correlated, and the right yardstick for comparing them is the paired SE.
  - Even the paired SE is unreliable for rules whose differences come from a single event (the March 2020 crash).
- TE is the annualised tracking error vs the daily-rebalanced (zero-band) run.

## 4. Results: every configuration

| config | SR full | SR from 2020-04-03 | dSR vs 10% | paired SE | ann ret % | vol % | maxDD % | commission $K | est. spread $K | SR net of spread | turnover ×/yr | trade days | TE vs daily % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| band 0% (daily) | 0.900 | 1.152 | +0.011 | 0.016 | 7.53 | 8.37 | 13.8 | 84.0 | 133.6 | 0.876 | 23.4 | 1679 | 0.00 |
| band 2.5% | 0.901 | 1.153 | +0.011 | 0.015 | 7.51 | 8.34 | 13.7 | 67.6 | 108.2 | 0.881 | 18.7 | 846 | 0.08 |
| band 5% | 0.907 | 1.159 | +0.018 | 0.014 | 7.51 | 8.29 | 13.6 | 51.0 | 81.9 | 0.892 | 14.0 | 389 | 0.19 |
| **band 10% (current)** | **0.889** | **1.140** | 0 | – | 7.32 | 8.23 | 13.5 | 36.0 | 57.7 | 0.879 | 9.7 | 153 | 0.37 |
| band 20% | 0.899 | 1.150 | +0.010 | 0.026 | 7.25 | 8.07 | 13.1 | 27.5 | 44.6 | 0.891 | 7.4 | 65 | 0.68 |
| calendar weekly | 0.766 | 1.133 | −0.123 | 0.086 | 6.64 | 8.66 | 18.7 | 49.3 | 77.0 | 0.753 | 13.1 | 367 | 1.41 |
| calendar monthly | 0.729 | 1.159 | −0.160 | 0.167 | 6.96 | 9.55 | 25.3 | 32.9 | 51.9 | 0.721 | 8.7 | 102 | 3.45 |
| vol band 10%, k=−1 (narrow in high vol) | 0.901 | 1.154 | +0.012 | 0.018 | 7.35 | 8.16 | 13.5 | 30.8 | 50.4 | 0.892 | 8.3 | 174 | 0.52 |
| vol band 10%, k=−0.5 | 0.883 | 1.135 | −0.006 | 0.017 | 7.24 | 8.20 | 13.5 | 32.0 | 52.1 | 0.874 | 8.7 | 157 | 0.45 |
| vol band 10%, k=+0.5 | 0.879 | 1.131 | −0.011 | 0.016 | 7.27 | 8.27 | 13.6 | 40.0 | 63.8 | 0.867 | 10.9 | 176 | 0.34 |
| vol band 10%, k=+1 (wide in high vol) | 0.916 | 1.181 | +0.027 | 0.019 | 7.63 | 8.33 | 14.5 | 44.8 | 70.7 | 0.903 | 12.1 | 238 | 0.43 |
| vol band 5%, k=−1 | 0.890 | 1.144 | +0.001 | 0.014 | 7.36 | 8.26 | 13.7 | 44.6 | 71.3 | 0.878 | 12.2 | 360 | 0.29 |
| vol band 5%, k=+1 | 0.902 | 1.155 | +0.013 | 0.014 | 7.52 | 8.33 | 13.7 | 60.9 | 97.1 | 0.885 | 16.7 | 583 | 0.18 |
| vol calendar, faster in high vol | **0.931** | 1.171 | +0.041 | 0.024 | 7.74 | 8.32 | 13.0 | 44.2 | 70.2 | 0.918 | 11.6 | 342 | 0.51 |
| vol calendar, slower in high vol | 0.426 | 1.177 | −0.463 | 0.325 | 4.74 | 11.12 | 41.6 | 54.6 | 86.9 | 0.415 | 14.6 | 508 | 5.71 |
| edge 10% (trade to half-band) | 0.867 | 1.129 | −0.022 | 0.016 | 7.17 | 8.27 | 14.1 | 31.8 | 51.0 | 0.858 | 8.5 | 217 | 0.42 |
| edge 5% (trade to half-band) | 0.891 | 1.148 | +0.002 | 0.012 | 7.42 | 8.33 | 13.9 | 43.7 | 69.8 | 0.879 | 11.8 | 484 | 0.20 |
| G-P partial, a=0.25 | 0.791 | 1.147 | −0.098 | 0.082 | 6.96 | 8.79 | 18.9 | 46.5 | 74.1 | 0.779 | 12.3 | 1679 | 1.29 |
| G-P partial, a=0.5 | 0.862 | 1.149 | −0.027 | 0.031 | 7.33 | 8.51 | 15.5 | 59.2 | 94.0 | 0.845 | 16.0 | 1679 | 0.48 |
| TE band 0.5% | 0.907 | 1.157 | +0.018 | 0.013 | 7.56 | 8.34 | 13.6 | 37.9 | 60.9 | 0.896 | 10.2 | 234 | 0.28 |
| TE band 1% | 0.878 | 1.118 | −0.011 | 0.030 | 7.31 | 8.32 | 13.1 | 27.3 | 44.2 | 0.870 | 7.4 | 103 | 0.58 |

### Regimes (PnL, % of $10MM, net of commission)

| config | crash 2/20–3/23/20 | rebound to 6/20 | 2021 | 2022 | 2023–24 | 2025–26 |
|---|---|---|---|---|---|---|
| band 0% | −13.7 | 12.0 | 8.7 | −5.9 | 29.1 | −1.3 |
| band 2.5% | −13.7 | 11.9 | 8.9 | −5.9 | 29.0 | −1.4 |
| band 5% | −13.6 | 12.0 | 8.9 | −5.9 | 28.7 | −1.2 |
| band 10% (current) | −13.4 | 11.7 | 8.9 | −6.1 | 28.3 | −1.2 |
| band 20% | −13.0 | 11.0 | 9.3 | −5.2 | 27.4 | −2.3 |
| calendar weekly | −18.6 | 11.9 | 9.2 | −6.4 | 28.3 | −1.4 |
| calendar monthly | −25.1 | 13.7 | 8.6 | −3.7 | 30.8 | 1.4 |
| vol band k=−1 | −13.4 | 11.6 | 8.4 | −6.0 | 29.1 | −1.5 |
| vol band k=−0.5 | −13.4 | 11.8 | 9.0 | −6.1 | 27.7 | −2.0 |
| vol band k=+0.5 | −13.5 | 11.5 | 8.8 | −5.5 | 27.9 | −1.6 |
| vol band k=+1 | −14.4 | 12.5 | 9.1 | −4.9 | 29.1 | −1.6 |
| vol band 5% k=−1 | −13.7 | 12.0 | 8.7 | −5.8 | 28.4 | −1.4 |
| vol band 5% k=+1 | −13.6 | 11.9 | 8.7 | −5.8 | 29.1 | −1.3 |
| vol calendar, faster in high vol | −12.9 | 12.5 | 9.0 | −5.8 | 29.1 | −1.5 |
| vol calendar, slower in high vol | −41.4 | 17.0 | 9.1 | −5.9 | 30.6 | 1.1 |
| edge 10% | −14.0 | 11.5 | 9.1 | −5.9 | 27.9 | −1.9 |
| edge 5% | −13.8 | 12.0 | 8.9 | −5.9 | 28.6 | −1.4 |
| G-P a=0.25 | −18.9 | 11.9 | 9.2 | −5.9 | 29.4 | −0.6 |
| G-P a=0.5 | −15.5 | 12.0 | 8.9 | −5.9 | 29.1 | −1.1 |
| TE band 0.5% | −13.5 | 12.0 | 9.1 | −5.6 | 28.7 | −1.7 |
| TE band 1% | −12.9 | 11.9 | 9.8 | −6.2 | 27.7 | −2.5 |

Sharpe by regime is in `results/regime_sharpe.csv`, and returns, trading frequency and costs by vol state are in
`results/vol_state.csv`.

### What the data say

1. **The rebalancing rule barely matters outside the crash.** Every rule has a Sharpe of 1.12–1.18 from
   2020-04-03.
   - Fixed bands from 0% to 20% all fall within ±0.02 of each other in full-sample Sharpe, at most 1.3 paired SE.
   - Commission runs from $27K to $84K over 6.8 years, i.e. 4–12bp a year. Adding the spread estimate does not
     change the ranking.
   - A 5% band looks marginally better than 10% (+0.018, 1.3 SE): noise.
2. **The calm-market half of the hypothesis already holds under a fixed band.** The 10% band trades on 5.0% of calm
   days, 14.4% of normal days and 15.0% of stressed days. Making that explicit with a band that narrows in high vol
   (k < 0) changes nothing: k=−1 gives +0.012 and k=−0.5 gives −0.006.
3. **Direction.** Bands that widen in high vol (k = +0.5, +1) do not help in high vol. k=+1 loses 1 point more in
   the crash. Its +0.027 (1.4 SE) comes from its *narrower* band in calm markets, where it trades on 16% of days vs
   5%, and from 2022. The same rule at b0 = 5% gives only +0.013. The non-monotone pattern across k
   (+0.012, −0.006, −0.011, +0.027) is what noise looks like.
4. **Slowing down in high vol is clearly harmful.** The vol calendar that waits longer when vol is high lost 41% in
   the crash vs 13% (Sharpe 0.43 vs 0.89). Weekly (−18.6%), monthly (−25.1%) and slow partial adjustment
   (a=0.25: −18.9%) fail the same way: the vol timer cuts the target, and the book does not follow.
   - The bootstrap SEs are wide because the evidence is one event.
   - The mechanism is unambiguous, though: these rules delay de-risking.
   - The calendar rules' slightly better 2022 and 2025–26 results do not make up for this.
5. **Speeding up in high vol helps only marginally.** The vol calendar that trades more often when vol is high is the
   best run: 0.931, +0.041, about 1.7 paired SE, with the smallest crash loss (−12.9%). It does not beat the plain
   bands by more than noise, though. A band already reacts the moment the vol multiplier drops, because the L1 gap
   jumps.
6. **The cost-aware rules match theory but add nothing here.**
   - Trading to the band edge saves about 12% of commission at the same band but slightly lags de-risking
     (−0.022).
   - The TE band (0.5%: +0.018) behaves like a weight band between 5% and 10%.
   - Commission is so small that the cost-saving machinery has little to save.

**Verdict on the hypothesis.** The premise is right: there is less to do in calm markets. But a fixed band already
delivers that automatically, so a vol-dependent band adds nothing measurable. If vol is to change the rule at all, it
should be *narrower or faster when vol is high*, the opposite of trading less. That is because high vol is when the
vol-timed target moves most and when lagging it costs most. With commission-only costs that are flat in vol, there is
no cost argument for widening. The theory agrees: with proportional costs, σ cancels out of the optimal band.

## 5. Recommendation

- **Base book (VolManagedCredit):**
  - Keep a fixed band. 10% is fine and 5% is equally good; the difference is noise. Do not add a vol-dependent
    band.
  - If anything changes, make it an asymmetric safeguard: never let a rule delay de-risking. Bands do this already;
    calendar or slow partial-adjustment rules do not.
  - An untested option is to keep the band for gross-increasing changes and trade immediately when the vol
    multiplier cuts gross.
- **Combined team book (CombinedBook, 10% band at book level):**
  - The same conclusions carry over. Keep the book-level fixed band, and do not switch it to a calendar or a
    vol-lengthened schedule.
  - Book-level L1 includes the other sleeves' target changes, so de-risking moves in the vol-managed sleeve trigger
    trades as fast as they do here.
  - A band of 5–10% is supported, with the choice inside that range not identified by this data.
- **Caveat:** the engine charges no spread and no impact. With the 3PM half-spread added after the fact, rankings are
  unchanged. Total costs are about 14bp a year for the current band and 32bp a year for daily rebalancing, so the
  conclusion holds.
