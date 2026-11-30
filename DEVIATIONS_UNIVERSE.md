# Deviations: the 40-ETF trading-universe screen

Branch `universe-40-filter`, started from `port_strats` at commit `2e4e09d` ("Adding vol managed strategy and creating a combined strat"). It builds on Michael's data-quality work: everything in `DEVIATIONS.md` (D1–D5, J1–J7) still applies.
To see everything that changed: `git diff 2e4e09d --stat`.

Rule for this branch: follow the instructor's guidance of Nov 30, 2026. Missing data is not imputed. The trading universe is filtered to ETFs with enough volume and complete data for the fields the strategies use, and the thresholds are stated and justified (`docs/universe.md`). Every behaviour change is listed here with its reason and its test.

The suite had 202 tests before this branch's changes, all passing. It now has 215, all passing, including the real-data tests when the four parquet files are in `data/`.

## A. Changes to behaviour

| ID | Files | What changed | Why | Effect on the supplied data | Test |
|---|---|---|---|---|---|
| U1 | `src/data_quality.py` | New trading-universe screen (`screen_universe`, `assess(rule="screened")`). On top of Michael's corporate-action rule, an ETF must have: data to within 5 days of the sample end; median daily $ volume ≥ $5MM; close, volume > 0 and 3PM price on ≥ 99% of days since listing; yield, duration and DV01 on ≥ 95%. The thresholds are module constants. `DataQualityReport` gains `excluded_corp_actions`, `screen` (per-ETF table) and `rule`. `excluded`, which drives `excluded_mask()`, holds the final list under the chosen rule. | Instructor guidance: filter rather than impute, on volume and data completeness, with stated thresholds. | 213 → 46 (corporate actions, unchanged) → **40**. Excluded by the screen: EUHY, ISHG, SCHJ and EMHY (liquidity); FLOT and BND (analytics coverage). No ETF is excluded only for its data ending early (PHB and GBF already fail the corporate-action rule). | `tests/test_universe_screen.py::TestChecks` |
| U2 | `src/data_loader.py` | `DataLoader.load(universe_rule="screened")` is the new default. `MarketData.from_frames(universe_rule="corp_actions")` keeps Michael's rule as its default. Options: `"screened"`, `"corp_actions"`, `"none"`. | All real-data entry points (`main.py`, the audit scripts, Tanvi's scripts, the notebook) go through `DataLoader.load`, so they all switch to the 40-ETF universe with no code changes. The synthetic test fixtures build markets with `from_frames` and include deliberately thin funds (e.g. volume-cap tests), so they keep the earlier rule and their meaning is unchanged. | Real-data runs use 40 ETFs instead of 46. | `TestRules::test_dataloader_defaults_to_screened`, `::test_corp_actions_rule_ignores_the_screen`, `::test_none_rule_excludes_nothing_but_reports`, `::test_unknown_rule_rejected` |
| U3 | `main.py` | New `--universe {screened,corp_actions,none}` flag, default `screened`. The console line now reports the rule, the ETF count, the corporate-action count and the count excluded by each check. | Lets anyone reproduce the 46-ETF or all-ETF result from the command line. | None beyond U2. | Covered by the existing `tests/test_main_and_smoke.py` runs. |
| U4 | `src/data_quality.py` (`DataQualityReport.summary`) | New keys in `data_quality.json`: `universe_rule`, `n_excluded_corp_actions`, `excluded_by_check`. The existing keys keep their names; `n_clean` and `n_excluded` now follow the chosen rule. | The written output records which universe a run used. | `n_clean` = 40 by default (was 46). | `TestRules::test_summary_counts` |

The engine path is unchanged. `ctx.universe()`, the risk check and `research.panels.build_panels` still read `MarketData.excluded_mask()`, and `BacktestConfig.clean_universe_only` (default True) still switches blocking on or off.

## B. Existing tests that were changed

None. No existing test was edited.

## C. Additions

| File | Contents |
|---|---|
| `docs/universe.md` | Presentation-ready description of every filter: Michael's corporate-action rule and the new screen, with thresholds, justification, the ETFs each one excludes, the 40 tradable ETFs by bucket, the sensitivity of the count to each threshold, its limits, and its effect on existing results. |
| `scripts/universe_report.py` | Regenerates every number in `docs/universe.md`: the funnel, ETFs by bucket, the excluded ETFs with the metric that failed, and the sensitivity table. Writes `results/universe/screen.csv`, which is not committed because it holds per-ETF statistics of the supplied data. |
| `tests/test_universe_screen.py` | 13 tests: each check excludes the right ETF; the corporate-action rule still applies first; the rules and the `DataLoader` default; screened ETFs are never held by the engine; the thresholds match the documented values. |
| `DEVIATIONS_UNIVERSE.md` | This file. |

`README.md` now points to `docs/universe.md` and this file. `docs/data_gap.md`, section 4, notes the further screen.

## D. Checked and left unchanged

- **Corporate-action rule** (Michael's D1): identical gap months (Dec 2024 – Jul 2025), the same 167 exclusions, the same two unrecorded splits. The screen only adds to it.
- **D2–D5:** total-return formula, annualized risk-free rate, Newey-West IC t-stats, and the net-of-financing Sharpe are untouched.
- **No imputation:** no distribution, split, price or analytics value is filled in anywhere on this branch.
- **Engine handling of gaps:** unchanged. A missing 3PM price means hold; a missing close means mark at the last valid close and allow no fill.
- **Teammates' hard-coded tickers:** all are in the 40. That covers Tanvi's eight credit funds (HYG, JNK, USHY, BKLN, SRLN, LQD, VCIT, EMB), the Treasury hedge anchors (SHY, IEI, IEF, TLH, TLT), and the reference funds LQD and HYG.

## E. Effect on existing results

Re-run of `scripts/combined_portfolio.py` on this branch (40 ETFs) against `port_strats` (46 ETFs):

| Run | Sharpe 46 → 40 | Sharpe net of financing 46 → 40 | Max DD 46 → 40 |
|---|---|---|---|
| A: vol-managed + loans (20d) + HY edge + IG carry | 1.11 → 1.14 | 1.02 → 1.04 | 5.1% → 4.7% |
| B: same, loans held 60 days | 1.14 → 1.16 | 1.05 → 1.06 | 5.3% → 4.9% |
| C: Michael's three sleeves only | 0.63 → 0.61 | 0.71 → 0.68 | 3.6% → 3.1% |

- **Where the change comes from:** Michael's IG carry sleeve loses SCHJ from its short-maturity leg. The other sleeves keep their funds.
- **Docs now out of date:** `docs/combined_portfolio.md` still lists SCHJ and quotes the 46-ETF figures. `docs/results_audit.md` likewise reflects 46 ETFs. Both should be refreshed by their authors on this universe.

## F. Judgment calls (for the group)

| # | Observation |
|---|---|
| G1 | The **$5MM liquidity cutoff** sits in a clear gap: the excluded funds are all below $2.6MM, and the next funds up are IGOV at $5.57MM and SCHI at $9.86MM. A $10MM cutoff, which matches a typical strategy-level filter, would also drop IGOV and SCHI (38 ETFs). |
| G2 | The **95% analytics floor** excludes BND ($466MM a day) because of a 17% gap in its yield, duration and DV01 fields. A strategy that does not read those fields could argue for keeping it. We keep one rule for every strategy. |
| G3 | **Delistings are excluded rather than unwound.** No symbology ETF actually delists; two lose their 3PM data (PHB, GBF), and both already fail the corporate-action rule. |
| G4 | **Like Michael's rule, the screen is not point-in-time:** it uses the whole sample. It filters on data integrity and tradability, not on returns. Within each bucket, funds with complete and incomplete records earned similar returns before the gap. |

## G. Points for the instructor

1. **The universe rule and its thresholds,** stated as requested: `docs/universe.md`, sections 2 and 5.
2. **Delisting treatment:** we exclude rather than unwind (G3).
3. **The questions in `docs/data_gap.md`, section 6, are answered by the Nov 30 guidance:** no imputation, so a corrected file is not needed, and the affected ETFs are excluded.
