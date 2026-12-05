"""Run the six-strategy book and the two base-book benchmarks on the supplied data: python run_six_strategy_book.py"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import pandas as pd

from data import BacktestConfig, DataLoader, MarketData
from engine import (Backtester, BacktestResult, create_benchmark_table, create_strategy_table, create_summary_table,
                    get_bill_rate)
from signals import Panels, calibrate_hazard_curve_panel, create_panels, get_tickers_in_bucket
from strategies import (PRECOMPUTED_STRATEGIES, STRATEGY_LABELS, EarlyBase, EarlyVolManaged, OverlayStrategy,
                        PrecomputedStrategy, TeamBook, create_precomputed_strategy_weights)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results"


def load_market(data_dir: Path = DATA_DIR) -> tuple[MarketData, Panels]:
    market = DataLoader(data_dir).load()
    return market, create_panels(market)


def calibrate_ig_hazard_edges(market: MarketData, panels: Panels, out_dir: Path = OUT_DIR) -> pd.DataFrame:
    ig_tickers = get_tickers_in_bucket(panels.tickers, "IG")
    edges_df, rmse = calibrate_hazard_curve_panel(panels, ig_tickers, get_bill_rate(market), lam=3.0)
    edges_df.to_csv(out_dir / "hazard_edges_ig.csv")
    print(f"hazard fit: {rmse.notna().sum()} days, median error {rmse.median():.2f} bp", flush=True)
    return edges_df


def create_six_strategy_book(market: MarketData, panels: Panels, ig_hazard_edges_df: pd.DataFrame) -> TeamBook:
    weights = create_precomputed_strategy_weights(market, panels, ig_hazard_edges_df)
    strategies = {"vol_managed": EarlyVolManaged(), "overlay": OverlayStrategy()}
    strategies.update({k: PrecomputedStrategy(weights[k]) for k in PRECOMPUTED_STRATEGIES})
    return TeamBook(strategies)


def run_and_save(market: MarketData, strategy, name: str, out_dir: Path = OUT_DIR) -> tuple[BacktestResult, dict]:
    t0 = time.time()
    result = Backtester(market, strategy, BacktestConfig(), record_targets=True).run()
    run = {"daily": result.daily, "pos": result.positions, "tgt": result.targets}
    if isinstance(strategy, TeamBook):
        run.update(diag=strategy.get_diagnostics_df(), wh=strategy.weight_history, names=strategy.names)
    with open(out_dir / f"{name}.pkl", "wb") as f:
        pickle.dump(run, f)
    result.daily.to_csv(out_dir / f"{name}_daily.csv")
    print(f"ran {name} in {time.time() - t0:.0f}s", flush=True)
    return result, run


def run_six_strategy_book(market: MarketData, panels: Panels, out_dir: Path = OUT_DIR) -> tuple[BacktestResult, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    book = create_six_strategy_book(market, panels, calibrate_ig_hazard_edges(market, panels, out_dir))
    result, run = run_and_save(market, book, "six_strategy_book", out_dir)
    create_summary_table(market, {"six_strategy_book": run}).to_csv(out_dir / "six_strategy_book_summary.csv")
    return result, run


def run_base_books(market: MarketData, out_dir: Path = OUT_DIR) -> dict[str, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    books = {"base_vol_managed": EarlyVolManaged(), "base_unscaled": EarlyBase()}
    return {name: run_and_save(market, book, name, out_dir)[1] for name, book in books.items()}


def get_benchmark_daily_dfs(run: dict, base_runs: dict[str, dict]) -> dict[str, pd.DataFrame]:
    return {
        "Team book (six strategies)": run["daily"],
        "Base long credit (vol-scaled)": base_runs["base_vol_managed"]["daily"],
        "Base long credit (unscaled)": base_runs["base_unscaled"]["daily"],
    }


def main() -> None:
    market, panels = load_market()
    _, run = run_six_strategy_book(market, panels)
    base_runs = run_base_books(market)
    summary_df = create_summary_table(market, {"six_strategy_book": run})
    benchmark_df, equity_pct_df = create_benchmark_table(market, get_benchmark_daily_dfs(run, base_runs))
    strategy_df, correlation_df = create_strategy_table(market, run, STRATEGY_LABELS)
    benchmark_df.to_csv(OUT_DIR / "benchmark_table.csv")
    equity_pct_df.to_csv(OUT_DIR / "benchmark_equity_pct.csv")
    strategy_df.to_csv(OUT_DIR / "strategy_table.csv")
    correlation_df.to_csv(OUT_DIR / "strategy_correlations.csv")
    for table_df in (summary_df.T, benchmark_df, strategy_df.T, correlation_df):
        print(table_df.round(2).to_string(), "\n")


if __name__ == "__main__":
    main()
