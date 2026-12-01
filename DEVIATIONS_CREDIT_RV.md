# Deviations: the `credit_rv` strategy

Branch `credit-rv-strategy`, started from `universe-40-filter` at commit `59bef23`. Everything in `DEVIATIONS.md` (Michael) and `DEVIATIONS_UNIVERSE.md` still applies. This branch adds a strategy; it changes no engine behavior.
To see everything that changed: `git diff 59bef23 --stat`.

The strategy, its parameters and their justification are in `docs/credit_rv_strategy.md`.

## A. Changes to shared code

| ID | File | What changed | Why | Effect on existing results | Test |
|---|---|---|---|---|---|
| C1 | `src/context.py` | New `DecisionContext.symbology()`. It returns a copy of the static symbology table: ticker, name and other reference fields, with no market data. | The value core excludes local-currency EM funds by name, and reference data is not available through any other method. | None. It is a new read-only method. | `tests/test_credit_core.py::TestNoLookahead::test_no_private_context_access` (the strategy uses only public methods) |
| C2 | `tests/test_lookahead.py` (new on this branch) | The perturbation helper `run_pair` holds the trading universe fixed: the poisoned market uses the clean market's `quality` report. | The universe is a declared full-sample filter (`docs/universe.md`, section 6). Poisoning day T can otherwise trip Michael's unrecorded-split detector and exclude a fund for the whole sample, which the test would then misreport as a strategy leak. Everything else is still rebuilt from the poisoned raw data. | None on results. | The control strategy that reads the day-T close still fails the check (`test_control_peeking_strategy_is_detected`). |

No existing file other than `src/context.py` and `src/strategies/__init__.py` is modified. `__init__.py` imports and registers the new modules.

## B. Additions

| File | Contents |
|---|---|
| `src/strategies/residual_reversion.py` | Avellaneda–Lee (2010) PCA-residual mean reversion. Factors are eigenportfolios from the trailing correlation matrix; residuals are fitted as an Ornstein–Uhlenbeck process and traded on the s-score; the book is hedged to zero factor exposure and zero DV01. Registered as `residual_reversion`. |
| `src/strategies/credit_core.py` | `ValueCreditCore`: credit ETFs ranked on spread per unit of credit risk, rebalanced monthly. `DurationDial`: Treasury DV01 hedge, fixed or signal-driven. `CompositeStrategy` and `CreditCoreDial`: fixed-weight combinations, kept for comparison. **`EqualRiskBook`**: sleeves sized to equal trailing volatility, with a capacity rule. **`CreditRV`**: the final strategy, registered as `credit_rv`. Also registers `value_credit_core` and `credit_core_dial`. |
| `tests/test_credit_core.py` | Treasury curve, core filters and value tilt, hedge sizing, the combiners, and the equal-risk weights checked against an independent calculation. Also capacity (anchor never scaled, gross target respected), the `credit_rv` configuration, and look-ahead perturbation tests on synthetic and real data. |
| `tests/test_lookahead.py` | The look-ahead harness: raw files poisoned from day T, every decision through T must match; a control strategy that peeks must fail. Includes synthetic and real-data tests of `residual_reversion`. |
| `scripts/credit_rv_report.py` | Reproduces every result table in `docs/credit_rv_strategy.md`. |
| `docs/credit_rv_strategy.md` | Strategy description, parameter justification, results, robustness and limitations. |
| `DEVIATIONS_CREDIT_RV.md` | This file. |

## C. Information rule and look-ahead

- **Public inputs only:** the strategy reads only `DecisionContext` public methods. An AST test rejects any `ctx._…` access.
- **Equal-risk weights use only past data.** Each sleeve's PnL for day T−1 is simulated from the targets that sleeve decided at T−2, using the close of T−2 and the total return of T−1. Both are EOD data through T−1.
- **Perturbation tests pass.** Every target and signal through T is unchanged when the day-T close and all later data are scrambled (synthetic data, plus real data at three dates for `credit_rv`).

## D. Judgment calls (for the group)

| # | Observation |
|---|---|
| R1 | **The capacity rule gives the core priority:** when the book would exceed the $57MM gross target, only the overlay is scaled down. The alternative, scaling everything, would let a volatile overlay shrink the core. |
| R2 | **The equal-risk weight assumes the overlay's targets are fully filled** when it simulates the overlay's PnL. Under the 3% volume cap the realized overlay can be smaller, so the weight is a sizing rule, not an exact risk match. |
| R3 | **The core is $10MM (1× capital), the single sizing choice.** Its Treasury hedge roughly doubles its gross, and the overlay uses the remaining capacity. |
