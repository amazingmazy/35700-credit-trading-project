# Can We Time Duration? Literature Review

**Question.** Our planned core is a diversified, value-tilted credit ETF portfolio, with the residual stat-arb signal as an overlay. Its biggest weakness is losses when rates rise; 2022 cost the liquid-ETF basket 15%. Can past data predict rates, or more precisely the return to holding duration, well enough to tilt between longer- and shorter-duration bonds?

**Short answer.** Partly, but weakly:
- **Forecasting rate levels** (where the 10-year yield will be next month) barely beats a random walk.
- **Forecasting bond excess returns** (long bonds minus cash) works somewhat better. In-sample results are strong; out of sample they are much weaker and fragile.
- **Simple style signals hold up best out of sample:** trend/momentum, carry and value. Each delivers an information ratio of roughly 0.3–0.5 as a duration overlay.
- **Hedging out duration** needs no forecast at all, and the credit premium is reliably positive once duration is hedged. It may be the better first step, with a modest timing dial added on top.

---

## 1. Framing: what has to be predicted

A duration position's return over a period is approximately

  **excess return ≈ carry + roll-down − duration × Δyield (unexpected part)**

Two consequences:
1. **We don't need to predict the direction of rates, only the excess return.** A steep curve pays enough carry and roll-down to absorb some rise in yields. A flat or inverted curve, as from mid-2022, means holding duration costs money even if yields don't move.
2. **The literature splits accordingly.** One strand forecasts yield levels, which is hard. The other forecasts excess returns, the term premium, which is more promising. The second is the relevant one for a duration tilt.

## 2. Yield-curve shape predicts excess returns (in sample)

- **Fama & Bliss (1987), AER.** The spread between forward and spot rates predicts 1-year excess returns on longer bonds. This contradicts the expectations hypothesis, under which expected excess returns would be constant.
- **Campbell & Shiller (1991), RES.** When the curve is steep, long yields tend to *fall*, not rise as the expectations hypothesis implies. So a steep curve signals a high expected return to duration.
- **Cochrane & Piazzesi (2005), AER.** A single "tent-shaped" combination of forward rates explains about 35% of the variation in 1-year bond excess returns, far more than the slope alone.
- **Pushback on the statistics:**
  - **Bauer & Hamilton (2018), RFS, "Robust bond risk premia."** Standard tests overstate significance because the predictors are persistent and the return windows overlap. Under robust inference, much of the evidence weakens, especially for macro predictors. (This is the same overlap problem that inflated our own IC t-stats.)
  - **Thornton & Valente (2012), RFS.** Forward-rate predictability does not translate into better out-of-sample portfolio performance for an investor allocating between bonds and cash.

**Takeaway:** the slope of the curve and forward rates carry real information about the term premium, but naive regressions overstate how much.

## 3. Macro and inflation information

- **Ludvigson & Ng (2009), RFS.** Factors extracted from about 130 macro series, real activity and inflation in particular, predict bond excess returns beyond what forward rates capture.
- **Cieslak & Povala (2015), RFS, "Expected returns in Treasury bonds."** Split yields into a slow-moving trend tied to inflation expectations and a cyclical part. The cyclical part, yields relative to trend inflation, is a strong and economically intuitive predictor. *This is the academic version of a "value" signal for duration.*
- **Joslin, Priebsch & Singleton (2014), JF.** Macro risks that are not visible in the yield curve itself (unspanned) still move risk premia.
- **Gargano, Pettenuzzo & Timmermann (2019), Management Science.** This paper addresses the gap between statistical and economic value. A model with a forward spread, a combination of forward rates and a macro factor does produce out-of-sample economic gains, *but only* once volatility dynamics and parameter uncertainty are modeled. Predictability is concentrated in recessions and in periods of high inflation uncertainty.
- **Gürkaynak & Wright (2012), JEL** is a good survey of how macroeconomics connects to the term structure.

**Takeaway:** an inflation or real-yield anchor is the most useful macro input. Full macro panels add complexity, data-revision problems (release lags and vintages), and look-ahead risk.

## 4. Forecasting yield levels: a hard baseline

- **Duffee (2002), JF.** Standard affine term-structure models forecast future yields worse than a random walk. Fixing that requires flexible risk prices.
- **Diebold & Li (2006), J. Econometrics.** Dynamic Nelson–Siegel (level/slope/curvature factors) beats a random walk at 6–12 month horizons, but by small margins and not consistently.

**Takeaway:** don't build the overlay around a point forecast of the 10-year yield. Build it around excess-return signals.

## 5. Style signals: trend, carry, value (best out-of-sample record)

- **Moskowitz, Ooi & Pedersen (2012), JFE, "Time series momentum."** A bond future's own past 12-month return predicts its next-month return, across government bond futures in many countries.
- **Asness, Moskowitz & Pedersen (2013), JF, "Value and momentum everywhere."** Both value and momentum work for government bonds and are negatively correlated with each other, so they combine well.
- **Koijen, Moskowitz, Pedersen & Vrugt (2018), JFE, "Carry."** Bond carry (yield plus roll-down) predicts returns across countries and maturities.
- **Brooks & Moskowitz (2017, NBER working paper), "Yield curve premia."** Value (yield relative to expected inflation), momentum and carry explain the premia on level, slope and curvature trades. They subsume the yield-curve principal components and add predictive power beyond them.
- **Durham (2015), FAJ, "Can long-only investors use momentum to beat the US Treasury market?"** Under long-only, duration-neutral-to-index constraints, an average of momentum rules across 20 lookback windows earned an information ratio of about 0.46 on US Treasury data from 1985 onward. The abstracts report figures up to 57 bp a year and an IR of 0.66, so check the full article before quoting a specific number. *This is the closest published analogue to the overlay we have in mind.*

**Takeaway:** these signals are simple, use few parameters, are documented across countries and decades, and can be computed from our own data. They are the most credible basis for a duration dial.

## 6. Monetary policy

- **Hillenbrand (2025), RFS, "The Fed and the secular decline in interest rates."** Narrow windows around FOMC meetings account for essentially the entire secular decline in Treasury yields. Long yields fall when the Fed cuts the short rate or lowers its long-run dot projection.
- **Brooks, Katz & Lustig (2018), NBER WP, "Post-FOMC announcement drift in U.S. bond markets."** Yields keep moving in the direction of an FOMC surprise for weeks afterwards, which looks like slow information processing. That gives a policy-event momentum signal.

**Takeaway:** a meaningful share of rate moves happens around FOMC days. FOMC dates are public and known in advance, so an event-aware overlay is feasible without look-ahead. For example: reduce the size of duration tilts into meetings, or follow the post-meeting drift.

## 7. Machine learning, and a cautionary tale

- **Bianchi, Büchner & Tamoni (2021), RFS, "Bond risk premiums with machine learning."** Extreme trees and neural nets on forward rates plus macro data give strong out-of-sample predictability. **A corrigendum (RFS 34(2), pp. 1090–1103) corrected the analysis for using information not available at forecast time.** Out-of-sample R² fell, though the neural-net results remained significant.
- Later work is mixed. Some papers report gains from nonlinear models, others find linear methods match ML once properly restricted, and heavily restricted term-structure models tend to do better out of sample than unrestricted ones.

**Takeaway:** with roughly 70 monthly observations in our sample, ML is not appropriate here. The Bianchi et al. correction shows how easily look-ahead creeps into bond-predictability work, even in a top journal. Any macro inputs would need real-time vintage data (ALFRED).

## 8. Credit-specific evidence (our universe is mostly credit)

- **Asvanunt & Richardson (2017), J. Fixed Income, "The credit risk premium."** With 1926–2014 US data, the credit premium is clearly positive *once returns are measured against duration-matched Treasuries*. Earlier estimates were biased because they mixed term risk into the credit number. The premium varies over time with economic growth and default rates.
  - **The implication is direct:** a credit portfolio's 2022-style losses are mostly *term* risk, which can be hedged away without forecasting anything. What remains is the credit premium, which has been reliably positive over the long run.
- **Israel, Palhares & Richardson (2018), JOIM, "Common factors in corporate bond returns."** Carry, defensive, momentum and value explain much of the cross-section of corporate bond excess returns, and are not explained by equity or market premia. This supports our value tilt and its cousins.
- **Houweling & van Zundert (2017), FAJ.** Size, low-risk, value and momentum factor portfolios work in corporate bonds.
- **Greenwood & Hanson (2013), RFS**, and **López-Salido, Stein & Zakrajšek (2017), QJE.** When credit markets "overheat" (low-quality issuance share high, spreads tight), future credit excess returns are low. That gives a slow-moving signal for how much credit risk to hold.
- **Gilchrist & Zakrajšek (2012), AER.** The excess bond premium (spread beyond expected default) predicts economic activity and future credit returns.

## 9. Why rising rates hurt more in some regimes

- **Campbell, Sunderam & Viceira (2017), Critical Finance Review**, and **Campbell, Pflueger & Viceira (2020), JPE.** The stock–bond correlation and the risk in nominal bonds depend on the macro regime. When inflation shocks dominate, as in the 1970s–80s and 2022, bonds and risk assets fall together and duration stops hedging.
- In 2022 a value-tilted credit portfolio lost on both legs: spreads widened *and* rates rose. Timing duration helps the second leg only.

---

## 10. What this means for our project

**Recommended architecture, cheapest and most robust first:**

1. **Core: value-tilted credit, with a duration hedge.** Following Asvanunt & Richardson, hedge part or all of the core's DV01 with Treasury ETFs (or by tilting toward short duration). This removes most of the 2022-type loss without any forecast. Our backtester already reports DV01, and the stat-arb code already solves DV01-neutral hedges.
2. **Duration dial: a modest, signal-driven tilt on top.** Set the target DV01 to base × (1 + tilt), with the tilt between −1 and +1, from an equal-weighted z-score of:
   - **Trend:** the 3- and 12-month excess return of long Treasury ETFs over BIL. Lookbacks fixed in advance from Moskowitz et al. and Durham, not fitted.
   - **Carry plus roll-down:** yield of the long bucket minus the short bucket, per unit of duration. If the curve is inverted, carry argues for short duration.
   - **Value:** nominal yield minus a breakeven-inflation anchor (Cieslak–Povala, Brooks–Moskowitz).
   - Optionally, **credit overheating or spread value** to set the credit-risk budget.
   Rebalance monthly, so the dial adds little turnover, which matters given what we learned about costs.
3. **Stat-arb overlay: the residual-reversion book,** after its hedge-stability fix.

**What our data supports** (no outside data needed):

| Signal | Inputs in `etf_data_eod` |
|---|---|
| Treasury curve (level/slope) | `yield` and `duration` of SHV/BIL (~0.1–0.3y), SHY/VGSH (~1.8y), IEI (~4.4y), IEF (~7.5y), TLH (~13y), TLT/VGLT/SPTL (~16–17y), EDV/ZROZ (~24–27y) |
| Breakeven inflation, real yield | IEF (nominal, ~7.5y) vs TIP/SCHP (real, ~6.9y); SHY vs STIP/VTIP at the short end |
| Trend | Total returns (`total_return`) of TLT, IEF and SHY versus BIL |
| Credit spread value / overheating | `spread`, `gspread`, `ispread` of LQD, HYG and peers; HYG spread versus LQD spread |

**Data caveat.** The `yield` field has bad prints. SCHO shows 10.1% in Oct 2023, when SHY and VGSH were near 5.1–5.4%, and SCHR reads 5.9% versus 4.8% for IEI and VGIT. Build each curve point from the **median across fund families** in a duration bucket, not from a single ETF. Note also that the gap in the dividends file (Jan–Jul 2025) understates total returns and therefore trend signals.

**Expectations and risks:**
- **Realistic size of the gain.** Published duration-timing overlays earn information ratios of about 0.3–0.5. The overlay will soften a 2022, not dodge it entirely. Trend signals react only after rates have been rising for a few months.
- **We can't validate a timing model on our own sample.** 2020–26 is about one rate cycle and about 70 monthly observations of slow, autocorrelated signals. A backtest that "nails 2022" proves almost nothing. Fix the signal definitions from the literature in advance (as above), report them without tuning, and if the project rules allow outside data, validate on long FRED history (1960s onward).
- **Hindsight bias is the main look-ahead risk here.** Everyone now knows 2022 was a rate shock, so any parameter chosen with that knowledge is contaminated. The perturbation tests in `tests/test_lookahead.py` catch data leaks, not researcher hindsight.
- **Correlation regime.** In inflation-driven sell-offs, credit spreads and rates hurt at the same time. The duration hedge handles rates; spread risk needs its own budget.

**Open question for you:** do the project rules allow outside data, such as FRED Treasury yields and CPI? If yes, long-history validation of the dial becomes possible. If not, we build everything from the ETF fields above.

---

## Sources

- Fama & Bliss (1987), "The information in long-maturity forward rates," *AER* 77(4).
- Campbell & Shiller (1991), "Yield spreads and interest rate movements: a bird's eye view," *RES* 58(3).
- Cochrane & Piazzesi (2005), "Bond risk premia," *AER* 95(1).
- Bauer & Hamilton (2018), "Robust bond risk premia," *RFS* 31(2).
- Thornton & Valente (2012), "Out-of-sample predictions of bond excess returns and forward rates: an asset allocation perspective," *RFS* 25(10).
- Ludvigson & Ng (2009), "Macro factors in bond risk premia," *RFS* 22(12).
- Cieslak & Povala (2015), "Expected returns in Treasury bonds," *RFS* 28(10).
- Joslin, Priebsch & Singleton (2014), "Risk premiums in dynamic term structure models with unspanned macro risks," *JF* 69(3).
- Gargano, Pettenuzzo & Timmermann (2019), "Bond return predictability: economic value and links to the macroeconomy," *Management Science* 65(2), 508–540. [INFORMS](https://pubsonline.informs.org/doi/10.1287/mnsc.2017.2829)
- Gürkaynak & Wright (2012), "Macroeconomics and the term structure," *JEL* 50(2).
- Duffee (2002), "Term premia and interest rate forecasts in affine models," *JF* 57(1).
- Diebold & Li (2006), "Forecasting the term structure of government bond yields," *J. Econometrics* 130(2).
- Moskowitz, Ooi & Pedersen (2012), "Time series momentum," *JFE* 104(2).
- Asness, Moskowitz & Pedersen (2013), "Value and momentum everywhere," *JF* 68(3).
- Koijen, Moskowitz, Pedersen & Vrugt (2018), "Carry," *JFE* 127(2).
- Brooks & Moskowitz (2017), "Yield curve premia," NBER conference draft. [PDF](https://conference.nber.org/conf_papers/f96333/f96333.pdf)
- Durham (2015), "Can long-only investors use momentum to beat the US Treasury market?" *FAJ* 71(5), 57–74. [CFA Institute](https://rpc.cfainstitute.org/research/financial-analysts-journal/2015/can-long-only-investors-use-momentum-to-beat-the-us-treasury-market); earlier version: [NY Fed Staff Report 657](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr657.html)
- Hillenbrand (2025), "The Fed and the secular decline in interest rates," *RFS* 38(4), 981–1013. [SSRN](https://papers.ssrn.com/abstract=3550593)
- Brooks, Katz & Lustig (2018), "Post-FOMC announcement drift in U.S. bond markets," NBER WP 25127.
- Bianchi, Büchner & Tamoni (2021), "Bond risk premiums with machine learning," *RFS* 34(2), 1046–1089, and corrigendum, pp. 1090–1103. [WRAP](https://wrap.warwick.ac.uk/151797), [RePEc](https://ideas.repec.org/a/oup/rfinst/v34y2021i2p1046-1089..html)
- Asvanunt & Richardson (2017), "The credit risk premium," *J. Fixed Income* 26(3), 6–24. [AQR](https://www.aqr.com/Insights/Research/Journal-Article/The-Credit-Risk-Premium)
- Israel, Palhares & Richardson (2018), "Common factors in corporate bond returns," *J. Investment Management* 16(2), 17–46. [SSRN](https://papers.ssrn.com/abstract=2576784)
- Houweling & van Zundert (2017), "Factor investing in the corporate bond market," *FAJ* 73(2).
- Greenwood & Hanson (2013), "Issuer quality and corporate bond returns," *RFS* 26(6).
- López-Salido, Stein & Zakrajšek (2017), "Credit-market sentiment and the business cycle," *QJE* 132(3).
- Gilchrist & Zakrajšek (2012), "Credit spreads and business cycle fluctuations," *AER* 102(4).
- Campbell, Sunderam & Viceira (2017), "Inflation bets or deflation hedges? The changing risks of nominal bonds," *Critical Finance Review* 6(2).
- Campbell, Pflueger & Viceira (2020), "Macroeconomic drivers of bond and equity risks," *JPE* 128(8).
