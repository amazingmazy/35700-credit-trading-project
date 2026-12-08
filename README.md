# Credit ETF Trading Strategy: six-strategy book

FINM 35700 group project. One book of six strategies on the supplied credit ETF data, traded under the project
statement's rules (3:45PM decision, market-on-close fills, 3% of daily volume, $0.0035 per share, $60MM gross cap,
$10MM capital).

## Setup

Python 3.12, then

```
pip install -r requirements.txt
```

Copy the four supplied files into `data/`:

```
data/etf_data_eod.parquet
data/etf_data_3pm.parquet
data/etf_dividends_splits.parquet
data/etf_symbology.parquet
```

## Run

```
python run_six_strategy_book.py
```

This takes about two minutes, prints the result tables and writes them to `results/` together with the daily
PnL, gross exposure and DV01 of every run (`*_daily.csv`).

`six_strategy_book.ipynb` runs the same functions and shows the required metrics, the daily table and the charts.

`team_book_end_to_end.ipynb` is the full analysis:
- the strategies from first principles
- the required metrics, with the Sharpe ratio before costs and net of financing
- how the book is sized
- attribution by strategy, regimes, drawdowns and market exposure
- the PCA overlay in detail
- answers to the questions we expect on the design
- references

It reuses the backtests saved in `results/` (about two minutes). Set `RERUN = True` at the top to recompute
everything, which takes about 30 minutes.

```
python -m pytest tests
```

## Files

| File | Content |
|---|---|
| `data.py` | `BacktestConfig`, loading of the four files, the trading-universe screen, the 3:45PM decision view |
| `engine.py` | Ledger, pre-trade risk checks, execution, the daily backtest loop, performance metrics, result tables |
| `signals.py` | ETF buckets, ticker panels, the Treasury hedge return, the spread curve and hazard-rate curve fits |
| `strategies.py` | The six strategies and `TeamBook`, which sizes them into one book |
| `run_six_strategy_book.py` | Builds and runs the book and the two base-book benchmarks |
| `six_strategy_book.ipynb` | Results notebook |
| `team_book_end_to_end.ipynb` | End-to-end run and analysis of the book |
| `docs/pca_overlay.md` | The PCA overlay: rule, differences from Avellaneda and Lee (2010), why one factor, research history |
| `docs/book_construction.md` | How the six strategies are sized, netted and scaled; why equal weights; which strategies belong |
| `tests/` | Unit tests of the engine, the data handling and the strategies |

Tested with Python 3.12.16, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, pyarrow 26.0.1, matplotlib 3.11.2,
seaborn 0.13 (for `team_book_end_to_end.ipynb`).
