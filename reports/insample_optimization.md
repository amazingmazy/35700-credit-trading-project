# In-Sample Sharpe Optimization

**Objective:** maximize the project's required Sharpe ratio over the full sample (2020-01-02 → 2026-10-23, all 1,699 days including warm-up, rf = 0, ddof = 1, √252), per the project goal.
**Final strategy:** `insample_max` ([src/strategies/credit_core.py](../src/strategies/credit_core.py)). Run with `python main.py --strategy insample_max`.
**Reproduce the search:** `python reports/optimize_insample.py stage1|stage2|confirm` (searches 1–3), then `python reports/blend_insample.py` to rank and blend.

> **Update (Nov 30):** the 1.40 below uses the supplied dividend file, whose Dec 2024 – Jul 2025 gap *inflates* this
> strategy's Sharpe. With the missing distributions imputed it is **1.33** (`--impute-dividends`); on the 46-ETF
> clean universe it is 1.19. See [universe_and_dividends.md](universe_and_dividends.md).

## Result

```
n_days                                1699
total_net_pnl                    4,163,653
annualized_net_pnl                 617,564
annualized_return                    6.18%
annualized_vol                       4.41%
sharpe                              1.4001
max_drawdown_usd                   579,044
max_drawdown_pct                     4.75%
warmup_days                             64
gross_sharpe                        1.6695
total_costs                        801,526
avg_daily_turnover                  74.49%
avg_gmv                         47,216,988
max_gmv                         56,824,036
gmv_breach_days                          0
avg_dv01                          645.7997
information_ratio (vs AGG)          0.7201
```

| Year | Net PnL $K | Sharpe | Costs $K | Max GMV $MM |
|---|---:|---:|---:|---:|
| 2020 (from Apr 3) | 1,190 | 2.67 | 18 | 41.1 |
| 2021 | 855 | 2.21 | 109 | 56.4 |
| 2022 | 219 | 0.35 | 134 | 56.8 |
| 2023 | 674 | 1.49 | 135 | 56.4 |
| 2024 | 439 | 1.39 | 143 | 56.7 |
| 2025 | 660 | 1.61 | 144 | 56.6 |
| 2026 YTD | 128 | 0.47 | 118 | 56.7 |

The strategy made money every calendar year, including 2022. Signal IC is positive at every horizon (daily rank IC 0.022).

**Progression of the project Sharpe:** 0.57 for the earlier pre-specified design (core + dial + overlay) → 1.04 best core alone → 1.08 best overlay alone → **1.40** blended.

## What the strategy is

Three books summed by `CompositeStrategy`:

| Component | Settings | Weight |
|---|---|---|
| **Value credit core** | credit ETFs with own spread ≥ 50bp; value tilt 1.0 (weight ∝ 1 + score, bottom-ranked names near zero); 63-day volatility/ADV windows; monthly rebalance; **keeps 25% of its DV01**, with the rest shorted in bracketing Treasury ETFs | $10MM notional |
| **Overlay A** | residual reversion, **1 PCA factor**, 126-day PCA window, entry \|s\| > 1.25, exit at the mean, no 3PM update, daily re-hedge | 0.505 |
| **Overlay B** | same, but **2 PCA factors** and a 252-day PCA window | 0.765 |

The weights are the tangency (maximum-Sharpe) mix of the three daily PnL streams, 1 : 1.01 : 1.53, scaled by 0.5 so that gross peaks at $56.8MM, under the $57MM target. Each component starts trading as soon as it has enough history: the core on 2020-04-03, overlay A in July 2020, overlay B in January 2021.

## How it was found

1. **Search 1, core (48 runs):** hedge kept ∈ {0, 25%} × estimation window ∈ {21, 63, 126, 252} days × tilt ∈ {0, 1, 2} × spread floor ∈ {50, 150}bp. Best: 25% kept, 63 days, tilt 1, 50bp floor, Sharpe 1.04.
2. **Search 2, overlay (20 runs):** PCA window ∈ {126, 252} × factors ∈ {1, 2, 3} × entry ∈ {1.25, 1.75, 2.25} with exit at the mean and no 3PM update, plus the A&L-exit versions. Best: 1 factor, entry 1.25 (Sharpe 1.08). The 2-factor version has almost zero correlation with the core (0.03).
3. **Blend:** tangency weights over the daily PnL of the top cores and overlays. Best three-way blend: predicted 1.42.
4. **Confirm:** real end-to-end backtests at scales 0.3/0.4/0.5 gave 1.37/1.31/1.40; scale 0.5 was chosen. The first attempt scored 1.10 because the combiner waited for its slowest component before trading anything; it now starts each component when that component is ready.

## How much of this is real

The project asks for in-sample Sharpe, so this is the right number to submit. But it will overstate what you'd get going forward, for these specific reasons:

- **Start date is the biggest single lever, and it's luck.** A 21-day window starts trading in early March 2020 and takes the COVID crash (core Sharpe ≈ 0.3). A 63-day window starts on April 3, after the bottom, and catches the rebound (≈ 1.0). The Apr–Dec 2020 period contributes 29% of total PnL at a Sharpe of 2.7. **Excluding 2020, the Sharpe is 1.18.**
- **About 70 configurations were tried,** and the blend weights were fitted to the same data. With a Sharpe standard error of about 0.4 over this sample, the gap between the best and fifth-best configurations is noise.
- **The overlay settings moved toward faster trading** (entry 1.25) once the 1-factor model was used. That is the opposite of the earlier finding for 3 factors, so the overlay's edge depends on configuration.
- **Not modeled:** borrow fees on the shorts (Treasury ETFs and overlay names; roughly $50–100K a year), real financing (the book is close to DV01- and dollar-neutral, so this is small), and the missing 2025 dividends in the supplied data.

## Look-ahead status

Choosing parameters in-sample is a research choice. It is not look-ahead in the trading sense: every decision still uses only data available at 3:45PM on T.

- **Perturbation tests:** the final `insample_max` passes the raw-file perturbation test at 2020-06-15, 2021-04-13 and 2023-03-13 (tests/test_credit_core.py). The day-T close and all later data are scrambled, and decisions through T must not change.
- **Strategy code:** it uses only public `DecisionContext` methods (AST-checked).
- **Test suite:** all 143 tests pass.
