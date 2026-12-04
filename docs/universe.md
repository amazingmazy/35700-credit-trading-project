# Trading Universe: Filters, Thresholds and Justification

**Result:** 213 ETFs in the symbology file → **46** with complete corporate-action records → **40 tradable ETFs**.
**Default everywhere:** `DataLoader("data").load()` builds the 40-ETF universe. `ctx.universe()` leaves the other 173 out, and the engine forces any target in them to zero.
**Reproduce:** `python scripts/universe_report.py` prints every number in this document. Tests are in `tests/test_universe_screen.py` and `tests/test_data_quality.py`.
**Assumptions:** how the universe fits with the other data and trading rules is explained in `docs/explanation.md`.

## 1. Guidance we follow

The instructor's answer on missing data (Nov 30, 2026):

- **Do not impute.** Missing values in fields such as duration, DV01, yield, close or volume are real features of the data, mostly for illiquid ETFs.
- **Filter instead.** Restrict the trading universe to ETFs with enough volume and complete data for the fields the strategy uses. The thresholds are ours to choose, but they must be stated and justified.
- **The universe is defined by the symbology file.** Other instruments in the price files are ignored.
- **ETFs that delist during the sample** must either be unwound (keeping the last day's PnL) or excluded from the trading universe.

## 2. The filters, in order

An ETF is tradable only if it passes every filter. The table lists the filter that excludes each ETF first.

| # | Filter | Threshold | Excluded | Source |
|---|---|---|---:|---|
| 0 | Symbology and calendar | ISINs in `etf_symbology`; trading days present in both the EOD and 3PM files | instruments not in the symbology; 6 EOD-only bond holidays | scaffold |
| 1 | Complete corporate-action records | No missing distribution in a gap month and no unrecorded split | 167 | Michael (D1) |
| 2 | Data to the end of the sample | Close and 3PM price within 5 calendar days of the last sample date | 0 *(PHB and GBF fail but are already out at filter 1)* | this branch |
| 3 | Liquidity | Median daily dollar volume (close × volume over the ETF's life) ≥ **$5MM** | 4 | this branch |
| 4 | Price-data coverage | Close, volume > 0 and 3PM price on ≥ **99%** of days since listing | 0 *(EUHY and ISHG fail but are already out at filter 3)* | this branch |
| 5 | Analytics coverage | Yield, duration and DV01 on ≥ **95%** of days since listing | 2 | this branch |
| | **Tradable** | | **40** | |

### Filter 1: complete corporate-action records (Michael)

The supplied dividend file has almost no cash distributions for most ETFs between Dec 2024 and Jul 2025: about 42 funds have a record in each month of Feb–Jul 2025, against about 205 in a normal month. Two reverse splits are also missing (BBAG on 2021-04-12 and USFR on 2022-03-24).

The engine books PnL only from recorded events, so a held fund would book:
- a false loss of about one month's income on every missing ex-date (the price still drops), and
- a false gain of about 100% on a missing reverse split.

The rules are data-driven, with no hard-coded dates or tickers (`src/data_quality.py`):
- **Gap month:** fewer than 90% as many ETFs have a cash record as in the same month a year earlier, *and* the shortfall is at least 10% of the universe. This flags Dec 2024 through Jul 2025.
- **Missing distribution:** the ETF had a cash record in the same month a year earlier and has none in a gap month. 167 ETFs are affected.
- **Unrecorded split:** the overnight price ratio is within 3% of 2, 3, 4, 5 or 10 (or its inverse) with no split recorded. Only BBAG and USFR are flagged.

Michael's full analysis is in `docs/data_gap.md`. In line with the guidance, the missing records are **not imputed**.

### Filter 2: data to the end of the sample (delistings)

No ETF in the symbology file delists during the sample, but two lose their 3PM snapshot early: PHB after 2026-02-20 and GBF after 2026-08-31. A position in either could not be traded after that date. Of the two options in the guidance, we **exclude rather than unwind**, so no position can be stranded. Both funds already fail filter 1.

### Filter 3: liquidity (median daily dollar volume ≥ $5MM)

- **Why it matters:** the project fills at most 3% of each day's volume. At $5MM a day, that is about **$150K of trading per day**, so a $1MM position takes at least 7 trading days to build or unwind. Below that, an ETF cannot be traded at a meaningful size.
- **What it excludes:** EUHY ($0.21MM), ISHG ($0.28MM), SCHJ ($2.36MM) and EMHY ($2.51MM).
- **Closest pass:** IGOV, at $5.57MM.
- **The cutoff sits in a clear gap.** The excluded funds are all below $2.6MM, and the next funds up are IGOV at $5.6MM and SCHI at $9.9MM.
- **Strategies can be stricter.** They may add their own point-in-time liquidity filter (for example, a trailing 60-day median) on top of this one.

### Filter 4: price-data coverage (≥ 99%)

The engine needs a 3PM price to decide and a close and volume to fill. 99% allows a handful of missing days over 6.8 years; the engine already handles those (a position without a 3PM price is held, and a fund without a close is marked at its last valid close).

No ETF that passes filters 1–3 falls below 99%. EUHY (96.8% of 3PM prices) and ISHG (97.4% of closes) would fail, but they are already out for liquidity.

### Filter 5: analytics coverage (≥ 95% for yield, duration and DV01)

These are the fields the strategies use for rates hedging (DV01 and duration) and for spread and carry signals (yield). A 95% floor allows short gaps, which strategies bridge by forward-filling for a few days or by skipping the fund that day. It excludes funds with long stretches of missing data:
- **FLOT:** 78.9% coverage. It is a floating-rate fund, and its duration fields are often blank.
- **BND:** 82.8% coverage, despite $466MM of daily volume.

## 3. Data handling that is not a universe filter

These treatments still apply inside the 40-ETF universe. None of them imputes a value.

| Treatment | Rule | Source |
|---|---|---|
| Risk-field cleaning | Duration below 0 or above 50, negative DV01, and DV01 implausibly large relative to price are set to missing | scaffold |
| Decision price | 3PM `last`; if missing, the 3PM bid/ask mid | scaffold (J5) |
| Missing close | The position is marked at its last valid close; no fill is possible without a close | scaffold |
| Missing 3PM price | The position is held, because it cannot be traded that day | scaffold (J1) |
| Research analytics | Implausible yield, duration or spread values are set to missing (`clean_analytics`); spread spikes are removed using past data only (`despike`) | Michael (`src/research/panels.py`) |
| Total return | Includes splits and cash distributions exactly as recorded; nothing is filled in | scaffold + Michael (D2) |

## 4. The 40 tradable ETFs

| Bucket | ETFs |
|---|---|
| Investment-grade corporate (12) | IGSB, SPSB, VCSH, IGIB, SCHI, SPIB, VCIT, IGLB, SPLB, VCLT, LQD, USIG |
| IG floating rate (2) | FLRN, FLTR |
| High yield (6) | HYG, JNK, USHY, SPHY, SHYG, SJNK |
| Bank loans (2) | BKLN, SRLN |
| Treasuries (9) | SHV, SHY, SCHO, IEI, SCHR, IEF, TLH, TLT, GOVT |
| Other (9) | AGG, BOND, IUSB, SCHZ, EMB, HYMB, IAGG, IGOV, SCHP |

Compared with the 46-ETF set in `docs/data_gap.md`, six are dropped: EUHY, ISHG, SCHJ and EMHY for liquidity, and FLOT and BND for analytics coverage. All the Treasury hedge anchors (SHY, IEI, IEF, TLH, TLT) remain.

## 5. Sensitivity of the count to each threshold

One threshold is varied at a time, with the others at their defaults.

| Threshold | Values → tradable ETFs |
|---|---|
| Median $ volume | $1MM → 42 · $2.5MM → 41 · **$5MM → 40** · $10MM → 38 · $20MM → 34 |
| Price coverage | 95% → 40 · 98% → 40 · **99% → 40** · 99.5% → 40 |
| Analytics coverage | 75% → 42 · 90% → 40 · **95% → 40** · 98% → 39 · 99% → 38 |

The universe is stable around the chosen values. The one fund close to a threshold is IGOV ($5.57MM against $5MM), and it is a small, rarely traded fund.

## 6. Limits and how we address them

- **Not point-in-time.** Filters 1–5 use the whole sample: an ETF is excluded in 2020 because of records missing in 2025, or because of its average liquidity over the sample. This is a filter on data integrity and tradability, not on returns.
  - **Evidence it doesn't select on returns:** before the dividend gap, ETFs with complete and incomplete records returned about the same within each bucket. Annual returns for Jan 2020 – Nov 2024 were IG 1.33% vs 1.44% and HY 4.46% vs 4.42%.
- **Breadth.** 40 ETFs is narrower than 213. Strategies that rely on cross-sectional breadth, such as PCA-residual reversion, lose some edge.
- **A blind spot in the gap rule.** It checks whether an ETF has *any* record in a month, so a missing *second* record within a month is not caught. This happened in late December 2024 for many funds, but none of the 40 is affected: none of them has two December records in both 2023 and 2025 and only one in 2024.
- **Bad yield prints remain in research analytics.** SCHR and SCHO have isolated one-day yield spikes that pass `clean_analytics`. This doesn't affect the universe, but signals built on `yield` should use a robust value, such as the median across funds in a bucket.

## 7. Effect on existing results

Tanvi's combined book (`scripts/combined_portfolio.py`), comparing the 46- and 40-ETF universes:

| Run | Sharpe, 46 ETFs | Sharpe, 40 ETFs | Max DD, 46 | Max DD, 40 |
|---|---:|---:|---:|---:|
| A: vol-managed + loans (20d) + HY edge + IG carry | 1.11 | 1.14 | 5.1% | 4.7% |
| B: same, loans held 60 days | 1.14 | 1.16 | 5.3% | 4.9% |
| C: Michael's three sleeves only | 0.63 | 0.61 | 3.6% | 3.1% |

The IG carry sleeve loses SCHJ from its short-maturity leg; every other sleeve keeps its funds.

## 8. How to use it

```python
from src.data_loader import DataLoader
market = DataLoader("data").load()                               # 40-ETF universe (default)
market = DataLoader("data").load(universe_rule="corp_actions")   # 46 ETFs: corporate-action rule only
market = DataLoader("data").load(universe_rule="none")           # all 213; checks still reported
market.quality.screen                                            # per-ETF metrics, flags, reason excluded
market.quality.summary()                                         # counts, as written to data_quality.json
```

- **Command line:** `python main.py --strategy <name> [--universe screened|corp_actions|none]`
- **Turning blocking off:** `BacktestConfig(clean_universe_only=False)` stops the engine from blocking excluded ETFs. Michael's existing option.
- **Thresholds:** constants at the top of `src/data_quality.py` (`MIN_DOLLAR_VOLUME`, `MIN_PRICE_COVERAGE`, `MIN_ANALYTICS_COVERAGE`, `SCREEN_ANALYTICS_FIELDS`, `END_TOLERANCE_DAYS`). `tests/test_universe_screen.py` pins them to the values in this document.
