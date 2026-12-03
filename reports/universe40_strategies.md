# Our Strategies on the 40-ETF Trading Universe

**Universe:** the 40 ETFs that pass the screen on branch `universe-40-filter` ([docs/universe.md](https://github.com/amazingmazy/35700-credit-trading-project/blob/universe-40-filter/docs/universe.md)):
- complete corporate-action records;
- data through the end of the sample;
- median daily $ volume of at least $5MM;
- close, volume and 3PM price on at least 99% of days, and yield, duration and DV01 on at least 95%.

Nothing is imputed.

**Conventions:**
- *Sharpe* is the project formula over all 1,699 days (rf = 0).
- *Sharpe vs T-bills* also charges the T-bill rate (SHV yield, lagged one day) on the book's net market value, the team convention.
- *213 ETFs* columns re-score our earlier full-universe runs, which used the dividend file as supplied, with the same formulas.
- All results are in-sample.

**Reproduce:** `python reports/run_universe40.py && python reports/analyze_universe40.py`. Full tables are in [universe40_tables.md](universe40_tables.md); the chart is [universe40_strategies.png](universe40_strategies.png).

## 1. Bottom line

- **Best strategy: the in-sample-optimized blend, at a Sharpe of 1.25–1.26.** That's down from 1.40 on all 213 ETFs. Its drawdown is 4.8–5.1%, it was profitable in every year including 2022, and its Sharpe excluding 2020 is 0.97.
- **The value credit core gets better on the clean universe.** Fully hedged, its Sharpe rises from 0.47 to 0.59, and to 0.64 against T-bills. Removing funds with missing 2025 dividends takes away false losses, and the liquidity screen removes funds that were hard to trade.
- **The stat-arb overlays get worse.** With 40 names instead of about 70, the PCA residuals have less to work with. The 1-factor version falls from 0.85 to 0.56 and the walk-forward version from 0.37 to 0.18. On its own the overlay no longer adds to the hedged core (0.58 vs 0.59). It only adds value inside the re-tuned blend.
- **The ranking of hedging choices holds.** A fully DV01-hedged core has the best risk profile and is the only core variant that made money in 2022 (+$107K). The duration dial again adds nothing over a fixed 50% hedge (0.62 vs 0.61).
- **Combining with Tanvi's book looks promising.** Our best blend and her combined book are correlated 0.63. A 50/50 mix of the two daily PnL series scores 1.34, above either alone (1.26 and 1.14). This is a paper blend and still needs a joint engine run.

## 2. All strategies

| Family | Strategy | Sharpe | Sharpe, 213 ETFs | Ex-2020 | vs T-bills | Net PnL | Vol | Max DD | 2022 PnL | Costs/yr | Avg GMV |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stat arb (residual reversion) | v1, Avellaneda–Lee defaults | −0.32 | −0.07 | −0.35 | −0.33 | −$595K | 2.7% | 9.4% | +$261K | $153K | $21.9MM |
| | walk-forward pick (entry 2.25, exit at mean) | 0.18 | 0.37 | 0.19 | 0.16 | $170K | 1.4% | 2.5% | +$263K | $23K | $8.2MM |
| | 1 PCA factor | 0.56 | 0.85 | 0.61 | 0.53 | $1.10MM | 2.9% | 3.5% | +$570K | $92K | $14.4MM |
| Value credit core ($20MM) | unhedged | 0.42 | 0.32 | 0.45 | −0.18 | $2.59MM | 9.3% | 31.6% | −$2.19MM | $2K | $17.0MM |
| | fixed 50% DV01 hedge | 0.61 | 0.47 | 0.66 | 0.20 | $2.66MM | 6.5% | 17.2% | −$1.04MM | $2K | $25.8MM |
| | duration dial | 0.62 | 0.47 | 0.68 | 0.17 | $2.77MM | 6.6% | 15.8% | −$890K | $3K | $25.2MM |
| | **fully DV01-hedged** | **0.59** | 0.47 | **0.64** | **0.64** | $2.70MM | 6.8% | **9.9%** | **+$107K** | $2K | $35.2MM |
| Core + stat-arb overlay | core + dial + overlay | 0.62 | 0.57 | 0.67 | 0.17 | $2.76MM | 6.6% | 15.2% | −$805K | $24K | $30.4MM |
| | core fully hedged + overlay | 0.58 | 0.62 | 0.63 | 0.61 | $2.60MM | 6.6% | 10.1% | +$63K | $24K | $38.7MM |
| In-sample optimized | `insample_max` (tuned on 213 ETFs) | 1.25 | 1.40 | 0.98 | 1.09 | $4.20MM | 5.0% | 5.1% | +$150K | $71K | $35.7MM |
| | **re-tuned on 40 ETFs, scale 0.5** | **1.26** | — | **0.97** | **1.11** | **$4.26MM** | 5.0% | **4.8%** | +$118K | **$32K** | $26.2MM |
| | re-tuned on 40 ETFs, scale 0.4 | 1.25 | — | 0.96 | 1.09 | $3.40MM | 4.0% | 4.2% | +$96K | $25K | $21.0MM |
| Benchmarks (long only) | 10 most liquid of the 40, $10MM | 0.03 | −0.05 | 0.03 | −0.48 | $96K | 4.5% | 17.6% | −$1.32MM | — | $7.4MM |
| | 10 most liquid of the 40, $20MM | 0.03 | −0.05 | 0.03 | −0.48 | $192K | 9.0% | 34.9% | −$2.63MM | — | $14.8MM |
| | AGG, $10MM | −0.09 | −0.09 | −0.10 | −0.59 | −$294K | 4.6% | 17.4% | −$1.26MM | — | $7.4MM |

The stat-arb and credit-core runs keep their earlier fixed 253-day warm-up (trading from 2021-01-05), so their figures compare like for like with the earlier reports. The in-sample strategies start trading on 2020-04-03.

## 3. What changed, family by family

**Stat arb (residual reversion).**
- **Every variant loses 0.2–0.3 of Sharpe.** It builds factors and residuals from the cross-section of liquid ETFs: about 70 names before, at most 40 now (fewer once its own $10MM point-in-time liquidity filter applies). With fewer names, the factors absorb more of each ETF's return and the residuals are noisier.
- **Its strength now is diversification.** The 1-factor version is still positive (0.56) and made money in 2022 (+$570K). The walk-forward version is essentially uncorrelated with everything else (−0.06 to 0.04).

**Value credit core.**
- **Every variant improves by about 0.1–0.15.** Two effects:
  - The 167 funds with missing 2025 dividend records are gone, along with the false ex-date losses they booked.
  - The screen removes thin funds that were costly to hold.
- **Full hedging is the best risk-adjusted choice.** It has the highest Sharpe against T-bills (0.64), the smallest drawdown (9.9%), and positive 2022 PnL.
- **The unhedged and 50%-hedged versions look fine** on the project formula (0.42–0.62) **but not against T-bills** (−0.18 to 0.20). They are long $10–20MM of credit financed at zero cost.

**Core + overlay.**
- **On the clean universe the overlay at its old settings no longer helps** (0.58 with it, 0.59 without), because it is weaker and more correlated with the core (0.42).

**In-sample optimized.**
- **Keeps most of its edge (1.40 → 1.25)** with no change to its settings, because its core component improves while its overlays weaken.
- **Re-tuning on the 40 ETFs gives the same Sharpe (1.26) with a simpler book:**
  - one 1-factor overlay entering at |s| > 1.75, instead of two overlays;
  - less than half the trading cost ($32K vs $71K a year);
  - a slightly smaller drawdown.

**Sharpe by year, main candidates:**

| Year | Core, fully hedged | Core hedged + overlay | `insample_max` | Re-tuned (0.5) | Liquid-10 buy & hold |
|---|---:|---:|---:|---:|---:|
| 2020 (from Apr) | — | — | 2.51 | 2.67 | — |
| 2021 | 1.57 | 1.52 | 2.40 | 1.91 | −0.01 |
| 2022 | 0.10 | 0.06 | 0.23 | 0.19 | −1.81 |
| 2023 | 1.07 | 1.00 | 2.00 | 2.25 | 1.07 |
| 2024 | 1.44 | 1.79 | 1.34 | 1.85 | 0.62 |
| 2025 | 0.04 | −0.04 | 0.48 | 0.40 | 1.81 |
| 2026 (to Oct) | 0.54 | 0.44 | 0.24 | 0.42 | −0.19 |

The weak years for the hedged strategies (2022 and 2025) are when credit spreads widened while the Treasury hedge didn't help. 2025 was also the long-only benchmark's best year (1.81), so the hedged books gave up the most relative to it then.

## 4. Combining with Tanvi's book

Tanvi's combined book (vol-managed hedged credit plus Michael's three relative-value sleeves) scores 1.14 on the same 40 ETFs. Daily PnL correlations:

| | Core, fully hedged | Stat arb, 1 factor | Stat arb, walk-forward | Re-tuned in-sample | Tanvi combined |
|---|---:|---:|---:|---:|---:|
| Core, fully hedged | 1 | 0.42 | −0.06 | 0.71 | 0.62 |
| Stat arb, 1 factor | | 1 | 0.02 | 0.55 | 0.29 |
| Stat arb, walk-forward | | | 1 | 0.00 | −0.05 |
| Re-tuned in-sample | | | | 1 | 0.63 |

| Paper blend of daily PnL | Sharpe |
|---|---:|
| Ours, re-tuned (0.5) | 1.26 |
| Tanvi combined (A) | 1.14 |
| **50/50 ours + Tanvi** | **1.34** |
| Max-Sharpe mix (0.45 ours / 0.55 Tanvi) | 1.34 |

- **Where the correlation comes from:** both books hold a rates-hedged long-credit position.
- **Where the diversification comes from:** her volatility timing and Michael's relative-value sleeves, against our value tilt and stat arb.
- **Caveat: this is a paper blend.** Run as one book, shared legs (HYG, the Treasury hedges) would net, and the gross cap would need re-scaling. The two average $26MM and $34MM of gross, so a 50/50 book fits under $57MM.

## 5. Caveats

- **All in-sample.** The re-tuned settings and the blend weights were chosen on this data. The Sharpe standard error over the sample is about 0.4, so 1.25 and 1.26 are the same number, and 1.34 for the blend is within noise of either.
- **2020 contributes heavily.** The in-sample strategies start on 2020-04-03, just after the COVID low, and earn a Sharpe of about 2.6 in the rest of 2020. Excluding 2020, they score 0.97–0.98.
- **The universe filters use the whole sample** (see docs/universe.md, section 6). They filter on data quality and tradability, not on returns.
- **Not modeled:** short-borrow fees (on Treasury ETFs and stat-arb shorts, roughly $50–100K a year) and real financing in the project-formula Sharpe. The *vs T-bills* column handles financing. Borrow fees would cost the hedged books about 0.1 of Sharpe.

## 6. Recommendation

1. **Submit the re-tuned in-sample blend** (core keeping 25% of DV01, plus one 1-factor overlay, scale 0.5): Sharpe 1.26, 1.11 against T-bills, max drawdown 4.8%. It matches `insample_max` on Sharpe with half the trading cost and one fewer component, and it is tuned on the universe we are submitting. **Caveat:** it isn't yet registered as a strategy or run through `main.py`; it currently exists only in the run script.
2. **Show the fully hedged value core** as the simple, explainable baseline: 0.59, 0.64 against T-bills, and positive in 2022.
3. **Test a joint book with Tanvi's strategy** in the engine before relying on the 1.34 paper blend. If it holds up, it's the strongest team result.
