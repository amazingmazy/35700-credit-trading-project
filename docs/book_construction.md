# How the six strategies are combined

How `TeamBook` (`strategies.py`) turns six strategies into one traded book, why the weights are equal, and what we
know about which strategies belong in it. The figures for the final book are in `team_book_end_to_end.ipynb`
(sections 6, 8 and question Q3). The comparison of combination rules in section 3 comes from earlier research and is
labelled as such.

## 1. The six strategies

| Strategy | What it earns | When it loses |
|---|---|---|
| Vol-managed credit | The credit risk premium, with exposure cut when volatility is high | Spread widening; it is the book's main market risk |
| PCA residual-reversion overlay | Payment for providing liquidity when a fund moves away from the common factor (`docs/pca_overlay.md`) | Dislocations that keep going; sharp one-way sell-offs |
| Loans vs HYG | Convergence of the default rates implied by loans and HY bonds | When the gap trends |
| HY curve edge | Funds paying more spread than a fitted spread curve implies | When the extra spread reflects risk the curve does not see |
| IG carry | Spread plus roll-down per unit of duration | Sell-offs |
| IG curve gap (hazard model) | Funds cheap against a fitted default-intensity curve | When the pricing error reflects something the model leaves out |

Every strategy hedges its own rate risk with Treasury ETFs. Notebook section 1 gives the full first-principles
description.

## 2. The rule, step by step

Each day at 3:45PM:

1. **Each strategy proposes its own book**, as weights of the \$57MM gross target, including its Treasury hedge.
2. **Equal gross.** Strategy k is multiplied by m_k = (1/n) / g_k. Here n is the number of live strategies, and g_k
   is the median of the strategy's own gross over all its past days, updated weekly. A strategy at its typical size
   therefore uses 1/n of gross. A strategy counts as live once it has held positions on 20 days.
3. **Netting.** The six books are added together. Positions in the same ETF offset; for example, several strategies
   short the same Treasury ETFs. The netted book needs about \$54MM of gross where the six books add up to about
   \$80MM.
4. **Scaling up.** Every strategy is multiplied by the same factor:
   scale = min(2, \$54MM / average netted gross over the previous 20 days). Using past days only means today's
   targets do not set today's scale, and the 20-day average stops it jumping. The cap of 2 limits leverage if the
   strategies happen to offset almost completely. In the backtest the scale ranged from 0.98 to 1.88 (mean 1.41) and
   never reached the cap. \$54MM leaves room under the \$57MM target for the netted gross to drift between updates.
5. **One trade.** The engine trades the netted target, but skips the day if the book is within 10% of it (sum of
   absolute weight changes). The risk check trims any order that could take gross over the \$60MM cap, and each fill
   is capped at 3% of the day's volume.

**Why shares of gross differ from one sixth.** The multiplier is fixed at each strategy's typical size and is not
reset daily. HY curve edge, IG carry and IG curve gap use rank weights that sum to a fixed amount, so they stay at
14-22% of the book (2021-26). Vol-managed credit, the overlay and Loans vs HYG change size by design: with
volatility, with the number of signals and with the z-score of the loan-HY gap. Their shares range from about 6% to
28%. Resetting them daily would undo vol management and force the overlay to full size on days with few signals.

## 3. Why equal weights

Equal gross is a rule with **nothing estimated**: no expected returns, volatilities or correlations. With under seven
years of data, estimated weights are mostly noise, and equal weights match or beat optimized ones out of sample
(DeMiguel, Garlappi and Uppal 2009).

**Research (earlier eight-strategy set, 40-ETF universe, sleeve PnL without netting or the volume cap;
`reports/team_combination/README.md`).** We tested each common combination rule causally: weights on day T used only
PnL through T-1, re-estimated weekly, with a one-year Ledoit-Wolf covariance.

| Rule | Sharpe, all eight sleeves |
|---|---|
| **Equal weight** | **1.29** |
| Inverse volatility | 1.28 |
| Diagonal mean-variance (Sharpe / vol) | 1.27 |
| Enhanced portfolio optimization (correlations shrunk by half) | 1.27 |
| Shrinkage toward 1/N (Tu-Zhou) | 1.26 |
| Equal risk contribution | 1.24 |
| Maximum Sharpe, shrunk means | 1.23 |
| Equal risk + strategy momentum | 1.16 |
| Minimum variance | 1.14 |
| Hierarchical risk parity | 1.12 |
| *Full-sample maximum Sharpe (look-ahead, not tradable)* | *1.40* |

No causal rule beat equal weight, and even weights chosen with perfect hindsight would add only 0.11, within one
standard error. Rules that estimate means did worst. Adding a portfolio-level volatility target lowered the average
Sharpe across rules from 0.97 to 0.62, because it cut exposure after March 2020 and missed the rebound. **What matters is which
strategies go in, not how they are weighted.**

## 4. Why the strategies combine well

Over the full sample the six strategies' average pairwise daily correlation is 0.01. The sum of their volatilities is
12.6% a year; the volatility of the combined book is 6.2%. That halving of risk is why the book's Sharpe (1.26) is
above every single strategy's. The correlations stay between -0.07 and +0.09 on average in every macro period
(notebook sections 8 and 9).

## 5. Which strategies belong (notebook Q3)

We ran all 16 combinations of Michael's four strategies, with vol-managed credit and the overlay always included.

- **HY curve edge earns its place through one crash.** Added to any book without it, it raises the full-sample
  Sharpe (8 of 8) and lowers the maximum drawdown (8 of 8), but excluding 2020 it improves the Sharpe in only 1 of
  8. Its value is in the COVID crash: equal gross moves capital away from long credit.
- **IG carry does not clearly earn its place.** Adding it is a coin flip (better in 4 of 8).
- **The six-strategy book is 6th of 16 on the full sample** (1.26). It is the best in 2023-26 (1.28) and level with the
  best excluding 2020 (1.25 against 1.26).
- **A crash-robust alternative.** Vol-managed + overlay + HY curve edge + IG curve gap scores 1.42. It gained in the
  COVID crash and earned slightly more than ours in 2021-26 (5.59% against 5.50% a year), at higher volatility. If a
  2020-like year recurs at least about once every 25 years, it has the higher Sharpe.
- **Why we keep six.** The alternative was picked as the best of 16 after seeing the results. Its lead rests on one
  crash, and all 16 books sit within about one standard error (0.5) of each other. We keep the rule fixed in
  advance, which includes every strategy, and report the comparison rather than claim the six are optimal. A real
  decision would rest on a longer history of crashes: how often they occur, how alike they are, and how much past
  crashes say about the next.

## References

- DeMiguel, V., L. Garlappi, and R. Uppal (2009). Optimal versus naive diversification: how inefficient is the 1/N
  portfolio strategy? *Review of Financial Studies* 22(5), 1915-1953.
- Ledoit, O., and M. Wolf (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of
  Multivariate Analysis* 88(2), 365-411.
- Maillard, S., T. Roncalli, and J. Teiletche (2010). The properties of equally weighted risk contribution
  portfolios. *Journal of Portfolio Management* 36(4), 60-70.
- López de Prado, M. (2016). Building diversified portfolios that outperform out of sample. *Journal of Portfolio
  Management* 42(4), 59-69.
- Tu, J., and G. Zhou (2011). Markowitz meets Talmud: a combination of sophisticated and naive diversification
  strategies. *Journal of Financial Economics* 99(1), 204-215.
- Moreira, A., and T. Muir (2017). Volatility-managed portfolios. *Journal of Finance* 72(4), 1611-1644.
