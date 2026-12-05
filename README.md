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
| `tests/` | Unit tests of the engine, the data handling and the strategies |

Tested with Python 3.12.16, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, pyarrow 26.0.1, matplotlib 3.11.2.
