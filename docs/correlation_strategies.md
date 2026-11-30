# Correlation strategies

**Decision:** Correlation is not used as a trading signal in the submission. Three versions were tested; each
lowered Sharpe or made no difference, for the same reason (below). The code was removed from the repo; this
document records the rules, the results and the reasoning. The volatility-managed strategy
(`src/strategies/vol_managed.py`) and the combined book (`src/strategies/combined.py`) do not depend on it.

## 1. What was tested

All three scale an existing book; none chooses positions.

| # | Name (registered as) | Applied to | Rule |
|---|---|---|---|
| 1 | Correlation regime (`credit_corr_regime`) | Our rates-hedged credit book (`credit_base`) | rho = mean pairwise correlation of the 8 funds' hedged daily returns (HYG, JNK, USHY, BKLN, SRLN, LQD, VCIT, EMB), 60-day window through T-1. pct = share of earlier rho at or below today's (expanding, seeded from the pre-trading history). Multiplier 1 below the 60th percentile, linear down to 0.25 at the 90th. |
| 1b | Absorption ratio (`credit_absorption_regime`) | Same | As 1, with rho = share of variance in the first principal component of the same 8x8 correlation matrix (Kritzman et al., 2011). |
| 1c | Volatility + correlation (`credit_risk_timing`) | Same | Volatility multiplier x correlation multiplier, capped at the gross target. |
| 2 | Pair-leg correlation filter (scratchpad test, never in the repo) | Teammates' loans-vs-HYG book, 20-day hold, data duration | For each loan leg, rho = 60-day correlation of its hedged return with HYG's through T-1 (weekly version: overlapping 5-day sums, 120 days). Full position above the 20th percentile of its own history, flat below the 5th, linear between (needs 60 earlier values). |

Rules for test 2 were fixed before it was run.

## 2. Results (engine runs, after costs)

### Correlation regime on the hedged credit book

| | Base book | Volatility managed | Correlation (1) | Absorption (1b) | Volatility + correlation (1c) |
|---|---|---|---|---|---|
| Sharpe | 0.48 | **0.93** | 0.42 | 0.43 | 0.72 |
| Sharpe net of financing | 0.39 | 0.75 | 0.33 | 0.34 | 0.55 |
| Sharpe excl. 2020 | 0.71 | 0.71 | 0.36 | 0.38 | 0.39 |
| Sharpe from June 2020 | 0.94 | 1.01 | 0.67 | 0.68 | 0.76 |
| Max drawdown | 39.2% | 9.9% | 28.4% | 28.4% | 8.6% |
| March 2020 PnL | -$2.07MM | -$0.74MM | -$0.98MM | -$0.98MM | -$0.60MM |
| Average gross | $33.4MM | $41.4MM | $27.4MM | $27.5MM | $36.4MM |
| Total costs | $18k | $34k | $65k | $65k | $75k |
| Days with trades | 76 | 146 | 239 | 233 | 307 |

With the timers' reference built only after trading starts (no seeding from earlier history), the correlation
version scored 0.25 (absorption 0.26, combined 0.41): it could not act in March 2020 at all. The daily PnLs of 1
and 1b have a correlation of 1.00, so the two measures carry the same information here.

### Pair-leg correlation filter on loans vs HYG

| | Sharpe | Excl. 2020 | 2020-22 | 2023-26 | Max drawdown | Average gross |
|---|---|---|---|---|---|---|
| As is | 0.32 | 0.44 | 0.30 | 0.42 | 7.4% | $14.9MM |
| Daily filter | 0.34 | 0.49 | 0.31 | 0.48 | 7.4% | $10.7MM |
| Weekly filter | 0.28 | 0.40 | 0.28 | 0.36 | 7.4% | $10.1MM |

The +0.02 of the daily filter is well inside one standard error. Neither filter could act in March 2020 (it needs
60 earlier values on top of its window).

## 3. Why they fail

The test behind each conclusion compares the next-day PnL of the unfiltered book on days the filter would cut
with the other days (a decision at T earns the return of T+1).

**Correlation across funds (1, 1b).** Next-day Sharpe of the base book:

| | 2020-22 | 2023-26 | Excl. 2020 |
|---|---|---|---|
| Cutting while volatility is low | 2.48 (47 days) | 4.42 (114 days) | 4.38 (119 days) |
| Cutting while volatility is high | -2.46 (100 days) | 2.34 (175 days) | 1.06 (272 days) |
| Not cutting | 0.70 (455 days) | -0.08 (594 days) | 0.04 (898 days) |

High correlation with low volatility is a steady rally in which every credit fund tightens together, which are the
best days for the book. Cutting in stress only helped in 2020-22. Outside the crash, high correlation came before
higher returns, the opposite of the hypothesis (and in line with Pollet and Wilson, 2010, who find average
correlation predicts higher market returns). The one case where cutting helps, a crash, is already handled better
by the volatility strategy. Correlation by year averaged 0.62 (2021) to 0.76 (2020, 2025).

**Correlation between pair legs (2).** Next-day Sharpe of the unfiltered pair book: 0.54 on days the daily filter
cuts against 0.25 otherwise; 0.89 against 0.13 for the weekly filter. Low leg correlation means the two spreads
are diverging, which is the opportunity the pair trade bets will close. In this sample the gap kept closing, so
the filter stepped out of the best days.

**Other issues found.**
- Ranking against an expanding history drifts when the level drifts: leg correlations were very high in 2020, so
  later values rank low and the "bottom 20%" rule cut on 31-36% of days instead of about 20%.
- Daily correlations understate co-movement in stress because ETF prices update unevenly day to day (HY raw edge
  against the base book: -0.71 daily, -0.85 weekly).