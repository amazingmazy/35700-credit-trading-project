# Team strategy audit and how to combine the books

Written 2026-12-01. Every number is in-sample, on the 40-ETF universe (`universe-40-filter`), from the same engine
($10MM, 3% volume cap, $0.0035/share, fills at the close). Sharpe = project formula unless stated. The standard
error of a full-sample Sharpe is about 0.39.

Sources audited: `origin/port_strats` @ `2e4e09d` (Tanvi), `origin/data-quality-and-research` @ `753de76`
(Michael, incl. `scripts/session_2026-11-30/`), our `credit-rv-strategy` @ `11823d5`.

## 1. Every sleeve on its own (40 ETFs, one engine)

| Sleeve | Owner | Sharpe | Excl. 2020 | 2020-22 | 2023-26 | Vol | Mar 2020 | 2022 | $/yr |
|---|---|---|---|---|---|---|---|---|---|
| Value credit core (hedged) | us | 1.05 | 0.66 | 1.35 | 0.75 | 4.0% | n/a (starts Apr 3) | +$16k | $418k |
| PCA residual overlay | us | 0.79 | 0.87 | 1.39 | 0.36 | 3.3% | n/a | +$736k | $261k |
| credit_rv (core + overlay, equal risk) | us | **1.16** | 0.96 | 1.71 | 0.70 | 6.1% | n/a | +$915k | $705k |
| Hedged credit base book | Tanvi | 0.48 | 0.71 | 0.21 | 1.22 | 12.3% | -$2,068k | -$485k | $590k |
| Volatility-managed credit | Tanvi | 0.93 | 0.71 | 0.89 | 1.00 | 8.2% | -$736k | -$640k | $769k |
| Loans vs HYG, 20d hold | Michael | 0.32 | 0.44 | 0.30 | 0.42 | 4.5% | -$173k | +$259k | $145k |
| Loans vs HYG, 60d hold | Michael | 0.48 | 0.55 | 0.26 | 0.84 | 2.8% | -$54k | +$89k | $132k |
| HY hazard-curve edge, 60d | Michael | 0.22 | 0.21 | 0.27 | 0.33 | 4.4% | +$371k | -$151k | $98k |
| IG carry + roll-down, 20d | Michael | 0.19 | 0.39 | 0.14 | 0.57 | 4.7% | -$527k | +$53k | $92k |
| IG hazard-curve edge, 20d | Michael | 0.46 | 0.34 | 0.51 | 0.50 | 3.4% | +$651k | +$163k | $159k |
| NAV discount, 60d | Michael | 0.21 | -0.08 | 0.38 | -0.20 | 4.8% | +$411k | -$46k | $101k |
| Tanvi's combined book (4 × 1/4) | Tanvi | **1.10** | 0.91 | 1.07 | 1.18 | 2.6% | -$342k | -$122k | $285k |

Sharpe by year and the correlation matrices are in `results/`.

## 2. Audit findings

### Tanvi: `credit_vol_managed` and `CombinedBook`

- **Look-ahead: clean.** The strategy runs inside the engine's decision context. Her 45 tests pass on our branch,
  including the test that corrupts all data from day T onward.
- **The vol-managed gain is almost all from March 2020.** Excluding 2020 it scores 0.71, the same as the unmanaged
  base book; she says so herself. In-sample, from one crash: that matches Cederburg et al. (2020), who find that
  vol-managed portfolios do not reliably beat their unmanaged versions out of sample.
- **The reference is seeded from history before trading starts.** Without the seed, it switches on after the
  trough and scores 0.62. The seed is point-in-time, so it is legal. But it was chosen knowing the outcome; disclose it.
- **"Equal-dollar" is not equal risk.** Vol-managed runs at 8.2% volatility against about 4.5% for each of
  Michael's three books, so it carries about 52% of the combined book's variance.
- **The "equal-risk scored 0.36" result does not test risk parity.** Her inverse-vol weighting used short windows,
  so it was really vol timing applied to every component. With a one-year shrunk covariance, risk parity scores
  1.09 against 1.13 for equal weight on the same four sleeves (section 4). That is no material difference.
- **"Close to uncorrelated" holds only for daily data.** Weekly, full sample: HY edge vs IG carry -0.80, HY edge vs
  NAV +0.82. These are opposite bets on credit crashes. They do diversify, but through one shared crash factor,
  not as independent trades.
- **The loan duration is inconsistent within one book.** Vol-managed hedges BKLN/SRLN at 0.25 years; Michael's
  loans sleeve uses the data's 3.6. Pick one.
- On 40 ETFs her book scores 1.10 (1.11 on 46). Nothing in it depended on the 6 dropped funds.

### Michael: the research books (handed to the engine as precomputed weights)

- **Look-ahead in weights: clean.** These books bypass the engine's information guard, so I ran our perturbation
  test on them (`lookahead_michael.py`). The raw files were rebuilt as known at 3:45PM on T (day T scrambled,
  later rows and later corporate actions deleted), then panels, curve fits and all five books were rebuilt.
  Every weight dated up to T is identical (max |Δw| = 0) at four dates, including 2020-03-16.
- **Look-ahead in sizing (small).** Each book is scaled by `0.95 / max over the full sample of target gross`. The
  scale changes when future data is removed: HY edge 0.66 → 0.78 at T = 2020-03-16. A constant scale leaves the
  Sharpe unchanged, apart from volume-cap effects. The `liquid` list uses the full-sample median dollar volume.
  Fix: an expanding maximum, or a fixed target.
- **Look-ahead in his combination weights (material for the defence).** `engine_combo*.py` sets `equal_vol` from
  each book's full-sample PnL volatility and `equal_gross` from its full-sample mean gross. Both are post-hoc. Use
  trailing estimates instead.
- **His write-up is honest.** About 25 signals at 3 horizons; corrections logged (§11); no book reaches t = 2 after
  costs, as he states.
- **What the books really are:**
  - **HY edge:** a static tilt. Long SJNK/SPHY and short SHYG/HYG on 99% of days; the timing part loses money (his §7).
  - **IG carry:** long short-maturity IG, short long-maturity IG, about $19MM short SHY. It is a curve-and-carry
    trade that loses in crashes (-$527k in March 2020).
- **SCHJ is not in the 40**, so IG carry runs without it here: 0.19 against 0.22.

### Ours: `credit_rv`

- Audited earlier (`tests/test_lookahead.py` on the branch): 1.16.
- **Caveat for any combined book:** our sleeves start on 2020-04-03, after the crash. Tanvi's and Michael's trade
  through March 2020. Any combined number mixes these two start dates.

## 3. How the sleeves relate

- **Our core and Tanvi's vol-managed book are the same trade.** Daily correlation 0.89 excluding 2020; 0.75 weekly.
  Both are long a liquid credit basket hedged with the two Treasury ETFs that bracket each fund's duration. Holding
  both doubles one bet; it does not diversify.
- **Our overlay** correlates about 0.35 with either long-credit book and near 0 with Michael's sleeves.
- **Michael's sleeves** correlate near 0 with ours day to day. In 2020 his HY edge, IG gap and NAV books are
  short-crash (-0.45 to -0.50 with the long-credit books) and pay off in March.
- **Implication:** the team has roughly four independent bets:
  1. long hedged credit (our core or Tanvi's book)
  2. credit mean reversion (our overlay)
  3. the crash-hedging relative-value trades (HY edge, IG gap, NAV; IG carry is their mirror image)
  4. loans vs HYG

  Diversification across those four is where combined Sharpe comes from. How each one is weighted matters much less.

## 4. Literature review: frameworks for combining strategies

| Framework | What it says | Inputs estimated | Paper |
|---|---|---|---|
| 1/N | Estimation error usually wipes out the gain from optimising; sample mean-variance needs centuries of data to beat 1/N | none | DeMiguel, Garlappi & Uppal (2009, RFS) |
| Inverse vol / equal risk contribution (risk parity) | Each sleeve contributes the same risk; the result sits between min-variance and 1/N | covariance | Maillard, Roncalli & Teiletche (2010, JPM) |
| Hierarchical risk parity | Cluster the sleeves, then split risk between clusters; no matrix inversion | covariance | López de Prado (2016, JPM) |
| Covariance shrinkage | Shrink the sample covariance toward a structured target before optimising | covariance | Ledoit & Wolf (2004, JPM) |
| Shrinkage toward 1/N | Blend 1/N with mean-variance to trade off bias against variance | means, covariance | Tu & Zhou (2011, JFE); Kan & Zhou (2007) |
| Enhanced portfolio optimization | Shrink correlations toward 0, then mean-variance | means, covariance | Pedersen, Babu & Levine (2021, FAJ) |
| Alpha combination at scale | Regression-based weights for many weak alphas | means, covariance | Kakushadze & Yu (2017, JAM) |
| Vol targeting / vol management | Scale exposure inversely to recent vol; helps risk assets, rarely helps Sharpe out of sample | vol | Moreira & Muir (2017); Harvey et al. (2018); Cederburg et al. (2020) |
| Strategy (factor) momentum | Overweight sleeves with positive trailing returns | trailing return | Gupta & Kelly (2019, JPM); Ehsani & Linnainmaa (2022, JF) |
| Signal blending vs portfolio blending | Blend books (positions) or blend signals; portfolio blending wins at moderate exposure | none | Ghayur, Heaney & Platt (2018, FAJ) |

**The common lesson:** the fewer estimated inputs, especially means, the more robust the rule. Every rule above is
defensible if its weights use only past data and it has no knob tuned on the full sample. A post-hoc
mean-variance optimisation is neither.

## 5. Each framework tested, causally

`combine.py`.
- **Timing:** weights on day T use only sleeve PnL through T-1 and apply from T+1. They are re-estimated weekly and
  whenever a sleeve goes live.
- **Estimates:** a one-year window and a Ledoit-Wolf covariance. Sharpe inputs come from the expanding history,
  shrunk halfway to the cross-sleeve mean.
- **Start-up:** a sleeve with under a quarter of history gets the average weight. All methods use 1/N until any
  estimate exists, so every method trades March 2020.
- **Limitation:** this runs on sleeve PnL (paper), so there is no netting and no volume cap.

Sharpe by method and sleeve set:

| Method | Tanvi's 4 | Michael's 5 | Ours (2) | Team 8 (all) | Team 7 (no vol-mgd) |
|---|---|---|---|---|---|
| Equal weight (Tanvi's rule) | **1.13** | **0.60** | **1.10** | **1.29** | **1.09** |
| Inverse vol | 1.10 | 0.56 | 1.05 | 1.28 | 1.07 |
| Equal risk contribution | 1.09 | 0.57 | 1.05 | 1.24 | 1.08 |
| Hierarchical risk parity | 0.97 | 0.52 | 1.02 | 1.12 | 1.05 |
| Minimum variance | 0.94 | 0.57 | 1.00 | 1.14 | 1.04 |
| Diagonal mean-variance (Sharpe / vol) | 1.03 | 0.43 | 1.03 | 1.27 | 1.04 |
| Max Sharpe, shrunk means | 1.04 | 0.44 | 1.01 | 1.23 | 1.00 |
| Enhanced portfolio optimization (correlation shrink 0.5) | 1.04 | 0.43 | 1.03 | 1.27 | 1.03 |
| Tu-Zhou (half equal risk, half max Sharpe) | 1.07 | 0.51 | 1.04 | 1.26 | 1.05 |
| Equal risk + sleeve momentum | 1.02 | 0.52 | 1.03 | 1.16 | 0.99 |
| *Full-sample max Sharpe (look-ahead, not tradable)* | *1.17* | *0.74* | *1.14* | *1.40* | *1.36* |

Adding a portfolio-level volatility target to any of these lowers the Sharpe: across all rows, the average falls
from 0.97 to 0.62. The target cuts exposure after March 2020 and so misses the April-December rebound.

**What this shows:**
1. **No causal rule beats equal weight on any sleeve set.** The risk-based rules match it on the Sharpe and give
   smaller drawdowns (Team 8: 1.08 against 1.49 vol-units for equal weight). The rules that estimate means do worst.
   This is DeMiguel et al. (2009) on our data.
2. **Post-hoc mean-variance would add only 0.04 to 0.27.** Team 8 goes from 1.29 to 1.40; that is within one
   standard error, and it is pure look-ahead. It would not survive a defence, and the data says it isn't worth it.
3. **The lever is which sleeves go in, not how they are weighted.** Taking all distinct sleeves at equal weight
   gives 1.29 on paper, against 1.10 for Tanvi's book and 1.16 for ours. The gain comes from adding independent
   bets.
4. **Choosing the sleeves is itself an in-sample decision.** Report it as such, with a Deflated Sharpe that counts
   the sets tried.

## 6. Recommendation

1. **Combine with a rule that has no fitted inputs.**
   - Either 1/N, or equal risk contribution on a trailing one-year shrunk covariance; both are defensible.
   - Prefer equal risk contribution: it gives the same Sharpe, smaller drawdowns, and does not let one 8%-vol
     sleeve carry half the risk. It also extends our `EqualRiskBook` to N sleeves.
   - Do not estimate means.
2. **Combine by risk bucket, not by owner.** Take one long-credit sleeve, not both (core and vol-managed correlate
   0.89). The candidates for the "long credit" bucket are our hedged core, Tanvi's vol-managed book, or 50/50.
3. **Net positions across sleeves before trading**, as Tanvi's `CombinedBook` does. Portfolio blending also keeps
   each sleeve's PnL attributable (Ghayur et al. 2018).
4. **Next step: verify the chosen set in the engine.**
   - Make `CombinedBook` take time-varying shares from a causal rule.
   - Add our `credit_rv` sleeves.
   - Check gross capacity: Team 8 at equal weight runs about 15% paper volatility, so it must be scaled to fit
     the $57MM target.

## Reproduce

Run from the `credit-rv-strategy` worktree with the `finm` environment:

    python reports/team_combination/sleeves.py . <out>            # standalone engine runs (~5 min)
    python reports/team_combination/lookahead_michael.py .         # perturbation test on Michael's weights
    python reports/team_combination/combine.py <out> results/credit_rv <res>   # section 5 (~10 min)

Note: `sleeves.py` star-imports `scripts/audit/common.py`, which defines its own `OUT`. The pickles therefore land
in `results/audit/` (gitignored); pass that folder as `<out>` to `combine.py`, or move them.
