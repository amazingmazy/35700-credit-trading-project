# The PCA residual-reversion overlay

How the overlay works, why it differs from Avellaneda and Lee (2010), and how we got to the final settings. The
figures for the final book are in `team_book_end_to_end.ipynb` (sections 7, 9 and 14).
The research figures quoted in the last section come from earlier versions of the code and universe, and are
labelled as such.

Code: `ResidualReversion`, `EarlyOverlay` and `OverlayStrategy` in `strategies.py`.

## 1. The idea

Credit ETFs share common drivers. When one fund moves away from what the common factor explains, the cause is
usually a temporary flow: a large creation or redemption, a fund trading at a discount to its NAV, a dealer clearing
inventory. These gaps tend to close. Buying the fund that sold off too much and selling the one that rallied too much
is a form of liquidity provision, and the reversion is the payment for it.

## 2. The rule

Each day at 3:45PM, using end-of-day data through T-1:

1. **Universe.** ETFs in the screened universe with at least 95% of returns present over the PCA window, a median
   dollar volume of at least \$10MM over 60 days, a valid DV01 and at least 2% annualized volatility. That leaves 22-38
   funds. The volatility floor removes near-cash and very short-duration funds, whose residuals are noise too small to
   cover trading costs.
2. **Factor.** The first principal component of the correlation matrix of daily total returns over 126 days, used as
   an eigenportfolio.
3. **Residuals.** Each fund's returns are regressed on the factor over 60 days; the cumulative residual is fitted as
   an AR(1), the discrete Ornstein-Uhlenbeck process. Funds whose fitted mean-reversion time exceeds 30 days are
   skipped.
4. **Signal.** s-score = (cumulative residual - its equilibrium mean) / its equilibrium standard deviation. A fund
   with no position is bought below -1.25 and sold above +1.25. A position is closed when the s-score crosses 0.
5. **Size.** Each signal gets the same dollar amount, 2% of gross, unless 10% of the fund's median dollar volume is
   smaller.
6. **Hedge.** The smallest position in IEF, TLT, LQD, HYG and EMB (minimum norm; the code's hedge list also names MUB, which fails the universe screen and is never held) that offsets the book's
   exposure to the factor and its DV01. The hedge ETFs are never traded as signals.

The data starts on 2 January 2020, so the PCA and residual windows grow from 40 days (`EarlyOverlay`) until they
reach full length. The overlay first holds positions on 31 March 2020, after the COVID crash.

Inside the team book the overlay is one of six strategies with an equal share of gross (`docs/book_construction.md`).

## 3. Differences from Avellaneda and Lee (2010)

| | Avellaneda and Lee | Ours | Why |
|---|---|---|---|
| Universe | About 1,000 US stocks | 22-38 credit ETFs | The course data |
| Factors | 15 PCA factors (or sector ETFs) | 1 | Their own rule gives 1 here (section 4) |
| PCA window | 252 days | 126 days | A 252-day window keeps the overlay out of the market until January 2021 |
| Residual window | 60 days | 60 days | Same |
| Entry | \|s\| > 1.25 | \|s\| > 1.25 | Same |
| Exit | Long above -0.50, short below +0.75 | Both at 0 | Fewer round trips; turnover decides net PnL under per-share costs and the 3% volume cap |
| Mean-reversion filter | Under 30 days | Under 30 days | Same |
| Hedge | The factor eigenportfolios | Minimum-norm position in 5 liquid ETFs, factor and DV01 | Trading every eigenportfolio means trading every fund daily, which the volume cap does not allow; DV01 is the dominant risk in bond funds |
| Costs | About 5bp a side | \$0.0035 per share, 3% of daily volume | Project rules |

## 4. Why one factor

A bond fund's return has a rates part, a credit-spread part and a fund-specific part. The PCA finds exactly these
(notebook section 14):

| | What it is | Variance explained | Evidence |
|---|---|---|---|
| Factor 1 | Level of rates (duration) | 52-82% (yearly averages) | Every bucket loads positively; correlation 0.90-0.96 with IEF from 2021 |
| Factor 2 | Credit spread | 10-30% | Long HY and loans, short Treasuries; correlation 0.83-0.93 with HYG's credit-only return |
| Factor 3 and up | Noise | 3-5% each | Eigenvalues below the Marchenko-Pastur noise threshold in every year; unstable from month to month |

So the choice is between removing rates only (1 factor) or rates and credit (2). We remove rates only:

1. **The paper's own rule gives one.** Avellaneda and Lee keep the number of factors needed to explain about 50-55% of
   the variance (their section 5.4 and conclusion); US stocks need 10-30. Here factor 1 alone explains 56-88% on every
   date from 2021. They also find that removing as much as 75% of the variance "leads invariably to steady losses",
   because what remains is too small to beat costs. Two factors here remove 84-92%. In 2020 factor 1 explained only
   46-61%, and their rule would sometimes have kept two.
2. **Factors 3 and up are noise.** Hedging them removes random directions and makes the hedge churn.
3. **The credit factor is what the overlay is paid for.** Forced selling in credit hits a whole group of funds at
   once, as in March 2020 (Haddad, Moreira and Muir 2021). That is largely a move in factor 2. Removing it would
   hedge away the dislocations the overlay provides liquidity against, leaving only differences between near-identical
   funds. Returns to liquidity provision are highest when volatility is high (Nagel 2012), which is when the overlay
   earns most (2022).
4. **Factor 2 is loosely estimated in some years.** In 2024 and 2026 it is close to the noise threshold; theory puts
   the overlap between the estimated and true factor at 0.43 and 0.74.

**The cost.** The overlay keeps a credit beta: 0.14 to HYG's credit-only return from 2021. In a sharp one-way sell-off
it buys too early (it lost 2.3% of capital in April 2025). After removing that beta its Sharpe from 2021 is 0.89. A
mandate that had to be credit-neutral should remove two factors or add a credit-spread hedge.

## 5. What it is and is not

- It is **factor-neutral and DV01-neutral, not dollar-neutral**: its net exposure ranges from about -\$2.9MM to
  +\$4.4MM.
- From 2021, when every strategy was running, it has the highest Sharpe in the book (1.04). After removing market
  exposure it is level with vol-managed credit (alpha Sharpe 0.89 against 0.88).
- Its edge has faded: Sharpe by year 1.88, 2.04, 1.05, 0.59, 0.32, 0.25 (2021-2026).
- It earns in prolonged, two-way stress (+4.4% of capital through HYG's 2022 drawdown) and loses alongside credit in
  sharp one-way sell-offs.
- It did not trade in the COVID crash, so its 0.00% there is not a hedge.

## 6. How we got here (research, earlier code and universes)

These figures come from the research branch (`reports/residual_reversion.md`, `reports/optimization_defense.md`),
run on wider universes than the final one. Use them as the history of the design choices, not as results of the final
book.

1. **First version: the paper's settings.** With 3 factors, a 252-day window and the paper's entry and exit, the
   signal was real but weak (Sharpe 0.66 before costs) and did not survive costs (-0.07 after). The book turned over
   about 1.5 times capital a day, and 75-88% of that was the hedge being re-solved against factors that rotate.
2. **Trading less is what matters.** A walk-forward test chose the settings on 2021-22 only and evaluated them on
   2023-26. It picked exit at the mean, which we kept. Every configuration had a positive Sharpe before costs except
   5 factors; after costs the results improved roughly in proportion to lower turnover.
3. **One factor.** The 1-factor variant first appeared outside the pre-specified selection set (Sharpe 1.16 on
   2023-26, against -0.19 for 3 factors and -1.72 for 5). A later grid on the 40-ETF universe included 1, 2 and 3
   factors from the start: mean Sharpe 0.66, 0.30 and 0.00 across the other settings, the same ordering with and
   without 2020. We treat this as supporting evidence; the reasons are those in section 4.
4. **126-day window.** 126 and 252 days were within noise of each other (mean Sharpe 0.38 against 0.33). 126 days
   deploys the overlay six months earlier.
5. **Entry 1.25.** 1.25 and 1.75 were within noise, so we kept the published value.
6. **Look-ahead.** The research code passed perturbation tests that scramble day T and delete later data; the final
   code repeats them in `tests/test_lookahead.py`.

The standard error of a Sharpe ratio over this sample is about 0.5, and many configurations were tried. None of these
choices clears a multiple-testing-adjusted bar on its own.

## References

- Avellaneda, M., and J.-H. Lee (2010). Statistical arbitrage in the US equities market. *Quantitative Finance*
  10(7), 761-782.
- Haddad, V., A. Moreira, and T. Muir (2021). When selling becomes viral: disruptions in debt markets in the
  COVID-19 crisis and the Fed's response. *Review of Financial Studies* 34(11), 5309-5351.
- Marchenko, V. A., and L. A. Pastur (1967). Distribution of eigenvalues for some sets of random matrices.
  *Mathematics of the USSR-Sbornik* 1(4), 457-483.
- Nagel, S. (2012). Evaporating liquidity. *Review of Financial Studies* 25(7), 2005-2039.
- Paul, D. (2007). Asymptotics of sample eigenstructure for a large dimensional spiked covariance model.
  *Statistica Sinica* 17(4), 1617-1642.
