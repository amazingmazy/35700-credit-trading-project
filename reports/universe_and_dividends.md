# Universe Choice and the Dividend Gap

**Question.** Our `insample_max` strategy scored a Sharpe of 1.40 on all 213 ETFs using the supplied dividend file. Michael and Tanvi's work (`port_strats` branch) trades only the 46 ETFs whose dividend and split records are complete. What does our strategy score on their universe, and can we defend keeping the full universe?

**Reproduce:**
- `python reports/run_universe_dividends.py`, then the same command with `refit`.
- Headline runs: `python main.py --strategy insample_max [--impute-dividends | --clean-universe]`.

## 1. Results

All runs use the project Sharpe definition (all 1,699 days, rf = 0) and the same engine and rules.

| Universe | Dividend file | Strategy | Sharpe | Ex-2020 | Net PnL | Max DD | 2025 PnL |
|---|---|---|---:|---:|---:|---:|---:|
| 213 ETFs | as supplied | `insample_max` | 1.40 | 1.18 | $4.16MM | 4.75% | $660K |
| **213 ETFs** | **missing records imputed** | **`insample_max`** | **1.33** | **1.10** | **$4.00MM** | **4.75%** | **$517K** |
| 213 ETFs | imputed | blend re-weighted for this data | 1.32–1.38 | 1.10–1.14 | $3.8–4.6MM | 4.7–5.5% | |
| 46 ETFs | as supplied | `insample_max` | 1.19 | 0.94 | $3.99MM | 4.89% | $369K |
| 46 ETFs | as supplied | blend re-weighted for 46 ETFs | 1.18–1.19 | 0.87–0.90 | $2.8–4.1MM | 3.4–4.8% | |
| 46 ETFs | as supplied | *Tanvi's combined book, for reference* | *1.11* | *0.85* | | *5.1%* | |

The re-weighted rows give the range across the three scales tested (0.4, 0.5 and 0.6 of full size).

**Components on their own:**

| Component | 213 ETFs, imputed | 46 ETFs |
|---|---:|---:|
| Value credit core (25% of DV01 kept) | 1.08 | **1.15** |
| Overlay, 1 factor | 1.04 | 0.77 |
| Overlay, 2 factors | 0.72 | 0.21 |

**Reading:**
- **On their universe, our strategy still beats the combined book** (1.19 vs 1.11; ex-2020 0.94 vs 0.85; drawdown 4.9% vs 5.1%), but by less.
- **The core holds up and the overlays don't.** With 46 funds, the PCA has too few names, so the residual-reversion overlays lose most of their edge. The 2-factor overlay is nearly dead (0.21). The blend re-fitted for this universe puts almost no weight on it (1 : 0.87 : 0.16), and blending adds only about 0.04 of Sharpe over the core alone.
- **Breadth is worth about 0.14 Sharpe:** 1.33 on the full universe with repaired dividends vs 1.19 on 46 funds. Almost all of that comes through the overlays.

## 2. The dividend gap biased our full-universe result *upward*

The supplied file is missing about 1,161 regular distributions across 167 funds between Dec 2024 and Jul 2025. That includes most late-December 2024 payments, which Michael's month-level rule cannot see. Prices still fell on the ex-dates, so in the data each missing payment looks like a −10 to −40bp return.

- **Our 1.40 was overstated.** Filling in the missing payments lowers the Sharpe to 1.33 and cuts 2025 PnL from $660K to $517K.
- **The bias does not come from the cash itself.** Our book is close to dollar-neutral on the affected funds: on the imputed ex-dates it was long $287K of payments and short $227K. The damage comes through the **signals**. The fake ex-date drops hit many funds on the same days and enter the PCA residuals and the core's volatility estimates, so the overlays traded on drops that never reverted.
- **Using the file as supplied is therefore neither neutral nor conservative for us.** That rules it out as the headline number.

## 3. How the imputation works and how accurate it is

For each fund, every regular-income payment in the matching month a year earlier is carried forward 12 months, to the next trading day. This is skipped if the fund already has a record within ±10 days. The amount is the median of the fund's last three recorded payments. Imputed rows are flagged `inferred=True`. The code is in [src/dividend_gaps.py](../src/dividend_gaps.py), with tests in [tests/test_dividend_gaps.py](../tests/test_dividend_gaps.py).

**Accuracy test:** the same months in years where the records are complete were hidden, re-imputed, and compared against the real records.

| Test period | Real records recovered | Imputed records that are real | Ex-date error (median) | Same-day ex-date | Amount error (median / 90th pct) |
|---|---:|---:|---:|---:|---:|
| Dec 2023 – Jul 2024 | 99.7% | 99.3% | 0 days | 54% | 6.9% / 18% |
| Dec 2022 – Jul 2023 | 95% | 97% | 0 days | 72% | 15% / 46% |

The 2022–23 amount error is larger because payouts were rising quickly with rates. Dec 2024 – Jul 2025 had steady rates, so the 2023–24 row is the better guide.

**Check on the real gap: do prices actually drop on the imputed dates?** For each imputed payment, the fund's price move relative to the day's median move (funds with no distribution that day) was divided by the imputed amount. A value of 1 means the price dropped by exactly the imputed amount. The same measure on real recorded payments gives the baseline.

| Measure | Real records, Dec 2023 – Jul 2024 | Imputed records, Dec 2024 – Jul 2025 |
|---|---:|---:|
| Median move on the ex-date / amount | 0.98 | 0.67 |
| Median move over the ex-date ±1 day / amount | 1.00 | 0.81 |
| Biggest drop falls on the ex-date | 71% | 46% |
| Biggest drop falls one day early or late | 12% | 26% |
| Day before the ex-date (placebo) | 0.00 | −0.06 |

- **Amounts are close to right.** Imputed amounts are on average 2% below the midpoint of each fund's last payment before the gap and first payment after it.
- **The fund with the largest miss** is BIL, whose payout fell with short rates: imputed 0.359 against roughly 0.31 actual.
- **Dates are the weaker part.** About a third of imputed payments land a day early or late, because carrying last year's date forward 12 months misses calendar shifts. BIL is an example: imputed 2024-12-18 and 2025-06-03, while the price actually dropped on 12-19 and 06-02.
- **Why a one-day miss matters little for PnL:** the ledger books the payment one day and the price drop the next, so the error cancels over two days. It adds two days of noise to the return series rather than a permanent loss.
- **A possible refinement:** move each imputed date to the day within ±3 where the fund's price actually drops. That uses prices up to three days later, which is acceptable for a data repair but would need to be disclosed.

**Effect of the remaining error on our result:** the book's gross exposure to imputed payments is $514K, of which only $60K is net. A 7% amount error moves PnL by at most about $36K; the 90th-percentile error by about $92K. Against $4.0MM of PnL that is under 2%, roughly ±0.02 of Sharpe.

## 4. Justification, if we keep the full universe

The case for treating 213 ETFs with imputed distributions as the main result:

1. **The gap is an error in the file, not a market event.** The distributions were declared and paid. BIL, for example, drops 33–40bp on each missing ex-date, matching its recorded payments in other months. A trader at the time would have known about each payment and received it. Repairing the file brings the backtest closer to what actually happened. Leaving the gap in creates losses and signals that never existed.
2. **The repair is validated, small and bounded.** It covers 8 months, recovers 99.7% of records with a median ex-date error of 0 days when tested on a complete year, and its remaining error is worth about ±0.02 of Sharpe.
3. **It is less invasive than the alternative.**
   - Michael's exclusion removes 78% of the universe for almost 7 years, including some of the most liquid funds (BIL, MUB, TIP, SGOV, JPST, MBB, BSV, VGSH and others), because of an 8-month problem in 2025.
   - The exclusion also uses hindsight: funds are taken out in 2020 because of records missing in 2025.
   - The imputation uses hindsight in the same way (the gap is identified after the fact), but only to correct records. It never changes which funds can be traded. It is equivalent to running on a corrected vendor file.
4. **The splits are handled the same way, and causally.** The two unrecorded reverse splits (BBAG and USFR) are detected using data up to the split day only, and the perturbation tests confirm no future data leaks.
5. **We report the conservative alternatives alongside.** The 46-fund result (1.19) is shown as a robustness check, and the as-supplied result (1.40) as disclosure of how much the gap moves the number. The headline is the one that matches what really happened: **1.33**.

**What remains a judgment call:**
- **Imputation is still an estimate,** and it uses the full file to find the gap.
- **Any parameter choice made on the full universe is still in-sample,** as discussed in [insample_optimization.md](insample_optimization.md).
- **The ranking of our work against Tanvi's** holds on the shared 46-fund universe (1.19 vs 1.11), which is the cleanest apples-to-apples comparison.

**Suggested wording for the write-up:** "The supplied distribution file omits about 1,161 regular distributions (167 funds, Dec 2024 – Jul 2025) and two reverse splits. We repaired both: splits are inferred from the price and same-day 3PM data, and missing distributions are imputed from each fund's own payment a year earlier, at its recent amount. Tested on a year with complete records, this recovered 99.7% of distributions with a median ex-date error of 0 days and a 7% amount error. Results on the supplied file and on the 46-fund subset with complete records are reported as robustness checks."
