"""Run every rebalancing configuration in rebal.CONFIGS through the engine (cached, parallel).

Usage: python run_all.py [n_workers]
Engine and data come from the credit-rv worktree; results go to ./runs/<name>.pkl.
"""
import logging
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = Path(r"c:\Users\a_1a8\OneDrive\UChi\Credit Markets\Credit Trading - credit-rv")
sys.path.insert(0, str(WT))
sys.path.insert(0, str(HERE))
RUNS = HERE / "runs"


def fname(name):
    return RUNS / (name.split(" ")[0] + ".pkl")


def run_one(name):
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    import pandas as pd
    from src.backtester import Backtester
    from src.config import BacktestConfig
    from src.data_loader import DataLoader
    from rebal import CONFIGS, RebalVolMgd

    t0 = time.time()
    md = DataLoader(WT / "data").load()
    _, rule, p = CONFIGS[name]
    s = RebalVolMgd(rule, **p)
    res = Backtester(md, s, BacktestConfig(), record_orders=False).run()
    with open(fname(name), "wb") as f:
        pickle.dump({"name": name, "daily": res.daily, "pos": res.positions,
                     "diag": pd.DataFrame(s.diag).set_index("date")}, f)
    return name, time.time() - t0


if __name__ == "__main__":
    from rebal import CONFIGS

    RUNS.mkdir(exist_ok=True)
    todo = [n for n in CONFIGS if not fname(n).exists()]
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    print(f"{len(todo)} runs on {nw} workers", flush=True)
    with ProcessPoolExecutor(nw) as ex:
        for fut in as_completed([ex.submit(run_one, n) for n in todo]):
            n, dt = fut.result()
            print(f"done {n} in {dt:.0f}s", flush=True)
