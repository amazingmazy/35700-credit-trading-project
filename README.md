# Credit ETF Trading Strategy — FINM 35700 Group Project

A modular, object-oriented daily backtester for the credit ETF project, and the strategy built on it: a portfolio of
five credit strategies traded as one book. The engine enforces the project's information, execution and capital
rules, and pytest checks them.

## The strategy

Five credit strategies, one-fifth each, traded as one book on a 40-ETF universe:

| # | Component | Role |
|---|---|---|
| 1 | Volatility-managed credit: rates-hedged long credit basket, sized down when volatility rises | Return engine |
| 2 | Value credit core with duration dial: credit ETFs paying the most spread per unit of risk, rate exposure timed | Return engine |
| 3 | Credit residual mean reversion (Avellaneda–Lee), hedged to the rates factor and DV01 | Diversifier |
| 4 | High-yield hazard curve: HY funds against a fitted Nelson–Siegel spread curve | Diversifier |
| 5 | Investment-grade hazard curve: the same across IG funds | Diversifier |

| Full sample, 2020-01-02 to 2026-10-23, after costs | |
|---|---|
| Sharpe (project formula) | **1.40** (1.39 adjusted for autocorrelation) |
| Sharpe net of financing | 1.14 |
| Sharpe excluding 2020 | 0.98 |
| Annual net PnL | $375k |
| Maximum drawdown | 3.3% ($416k) |
| Average / maximum gross exposure | $26MM / $37MM (cap $60MM, never breached) |

- **The strategy, results and checks:** [`docs/combined_portfolio.md`](docs/combined_portfolio.md)
- **Every assumption and implementation choice:** [`docs/explanation.md`](docs/explanation.md)

## Setup

The supplied data is not in the repo. Copy the four course parquet files (`etf_symbology`, `etf_data_eod`,
`etf_data_3pm`, `etf_dividends_splits`) into `data/`. Real-data tests skip automatically without them.

```bash
conda create -n finm python=3.12 -y
conda activate finm
pip install -r requirements.txt
```

## Run

```bash
# the portfolio as one book (~10 min) -> results/selection/engine_portfolios.csv and daily PnL
python scripts/strategy_selection.py engine C

# checks on the portfolio: PnL identity, yields, distribution, extreme days, rates vs credit, PnL by component
python scripts/audit_combined_book.py                   # -> results/portfolio_c/audit/

# how the components were compared (slow: each candidate run alone, then combinations scored)
python scripts/strategy_selection.py run
python scripts/strategy_selection.py select             # -> results/selection/

# component 1: against the unmanaged basket, and robustness to its settings
python scripts/robustness_vol_managed.py                # -> results/vol_managed/

# a single registered strategy
python main.py --list
python main.py --strategy credit_vol_managed            # -> results/credit_vol_managed/

# the trading universe (213 -> 46 -> 40 ETFs)
python scripts/universe_report.py

# tests
pytest -m "not slow"                                    # synthetic tests
pytest                                                  # + real-data runs
```

`main.py` writes, per strategy: `daily.csv` (PnL, distributions, costs, equity, gross, DV01, turnover),
`positions.csv`, `orders.csv`, `metrics.json`, `signal_ic.csv` (if the strategy defines `signal`), `report.png` and
`data_quality.json`. Pass `--universe corp_actions` (46 ETFs) or `--universe none` (213) to compare universes.

Registered strategies: `credit_vol_managed` and `credit_base` (component 1 and its unmanaged basket),
`value_credit_core`, `credit_core_dial`, `residual_reversion`, `credit_rv`, and the engine baselines `no_trade`,
`buy_and_hold`, `equal_weight_long`, `momentum_ls`. Components 4 and 5 are built from the research library and run
through the same backtester in `scripts/strategy_selection.py`.

## Documentation

| File | Contents |
|---|---|
| [`docs/combined_portfolio.md`](docs/combined_portfolio.md) | The strategy: components, why these five, results, checks, risks |
| [`docs/explanation.md`](docs/explanation.md) | Data treatment, corporate actions, universe, information rule, execution, metrics and construction choices |
| [`docs/universe.md`](docs/universe.md) | The 40-ETF universe: every filter, its threshold, justification and sensitivity |
| [`docs/data_gap.md`](docs/data_gap.md) | The gaps in the supplied corporate-action file |
| [`docs/results_audit.md`](docs/results_audit.md) | Research appendix: the signal measurements the strategies came from (46-ETF universe) |

The research notebook regenerates the signal measurements in `docs/results_audit.md`:

```bash
pip install -r requirements-notebook.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/credit_etf_research.ipynb
```

## Repository layout

```
src/                  engine: data loading, decision context, risk check, execution, portfolio, performance
src/strategies/       strategies: hedged_credit, vol_managed, credit_core, residual_reversion, combined, baselines
src/research/         signal library: hazard curves, panels and rates hedge, signals, statistics, universe buckets
scripts/              portfolio runs, selection, audit, robustness, universe report
scripts/audit/        research scripts behind docs/results_audit.md (common.py also builds components 4 and 5)
tests/                engine, strategies, combined book, universe screen and look-ahead tests
```

## Adding a strategy

```python
# src/strategies/my_strategy.py   (then import it in src/strategies/__init__.py)
import pandas as pd
from src.strategies.base import WeightStrategy, register

@register("carry")
class Carry(WeightStrategy):
    warmup = 20

    def signal(self, ctx):                       # optional: enables IC / Rank IC / ICIR / decay
        return ctx.eod_row("spread", lag=1).reindex(ctx.universe(20))

    def target_weights(self, ctx):               # fractions of config.gmv_target; sum |w| <= 1
        s = self.signal(ctx).dropna()
        z = (s - s.mean()) / s.std()
        return z / z.abs().sum()
```

Use `Strategy.generate_targets(ctx) -> pd.Series` (target **shares**) for full control, or
`WeightStrategy.target_weights(ctx)` (fractions of the $57MM gross target). In the returned Series, omitted symbols mean
*flatten* and NaN means *hold*. A held position can still be scaled down by the gross checks. To trade several
strategies as one book, combine them with `CombinedBook` (`src/strategies/combined.py`); wrap a share-target strategy
in `SharesSleeve`.

## What a strategy can see (`DecisionContext`)

| Method | Data | Rule |
|---|---|---|
| `history(field, lookback)` / `eod_row(field, lag>=1)` | EOD fields + `total_return` | dates **< T** only |
| `snapshot()` / `price` | 3PM last/bid/ask/mid; decision price = last, else mid | day T |
| `known_corp_actions()` | events with `declared_date <= T` | known at submission |
| `symbology()` | static reference data (ticker, name) | no market data |
| `positions`, `equity`, `universe(min_history)`, `weights_to_shares()` | portfolio state and helpers | point-in-time, except the universe filter (full sample) |

Day-T close and volume are only used by `ExecutionHandler`/`Portfolio`. Tests corrupt every value from day T onward
and assert that the day-T decisions do not change.

## Architecture

```
DataLoader ─► MarketData (dates × symbols panels, corp actions, total returns, 40-ETF universe)
                   │
Backtester loop, each date T:
  Portfolio.apply_corporate_actions(T)    splits rescale shares; cash distributions to holders (shorts pay)
  DecisionContext(T) ─► Strategy.generate_targets / signal   (CombinedBook: sum of components' weights)
  RiskManager.check                       normalise, untradable → hold, scale to gross target, worst-case gross
  ExecutionHandler.execute                MOC @ close_T, ≤ floor(3% · volume_T), $0.0035/share, remainder cancelled
  Portfolio.apply_fills / mark            mark-to-market, PnL, gross, DV01
                   ▼
BacktestResult ─► PerformanceAnalyzer (required metrics, net-of-financing Sharpe, costs/turnover)
              └─► SignalAnalyzer (IC, Rank IC, ICIR, decay at 1/5/20 days)
```

## Key assumptions

Full detail, with reasons and tests, in [`docs/explanation.md`](docs/explanation.md).

- **Calendar:** dates common to the EOD and 3PM files (the six EOD-only bond holidays are dropped).
- **Universe:** 40 ETFs. 167 of the 213 are excluded for incomplete dividend or split records, and 6 more for
  liquidity or missing analytics. The filters use the full sample and screen data integrity, not performance.
  Missing data is never imputed.
- **Corporate actions** apply on `ex_date_adj`: cash is paid per share held at the previous close (shorts pay),
  splits rescale the share count.
- **Execution:** fills at the day-T close, at most 3% of day-T volume, whole shares, $0.0035 per share; unfilled
  quantity is cancelled.
- **Capital and gross:** $10MM fixed capital; gross sized to $57MM at 3PM prices against the $60MM cap.
- **Metrics:** r_T = PnL_T / $10MM, r_f = 0, ddof = 1, 252 days a year, every day included. A net-of-financing
  Sharpe is reported alongside, because with r_f = 0 a net-long book's whole yield counts as excess return.
- **DV01:** sum of shares × `dv01` / 100, in $ per −1bp, longs positive.
