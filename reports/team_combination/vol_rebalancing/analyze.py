"""Tables for the vol-dependent rebalancing study. Reads ./runs/*.pkl, writes CSVs to ./results/.

Usage: python analyze.py
"""
import logging
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
HERE = Path(__file__).resolve().parent
WT = Path(r"c:\Users\a_1a8\OneDrive\UChi\Credit Markets\Credit Trading - credit-rv")
sys.path.insert(0, str(WT))
sys.path.insert(0, str(HERE))
from rebal import CONFIGS  # noqa: E402
from run_all import fname  # noqa: E402
from src.data_loader import DataLoader  # noqa: E402

CAP = 1e7
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
md = DataLoader(WT / "data").load()
idx = md.dates
YEARS = len(idx) / 252

runs = {n: pickle.load(open(fname(n), "rb")) for n in CONFIGS if fname(n).exists()}
names = list(runs)
P = pd.DataFrame({n: runs[n]["daily"]["pnl"].reindex(idx).fillna(0) / CAP for n in names})

# ---- after-the-fact bid-ask charge: |shares traded| x close x 3PM half-spread (the engine charges commission only)
half = ((md.snap["ask"] - md.snap["bid"]) / md.snap["mid"] / 2).clip(0, 0.0025)  # cap at 25bp: stale quotes
half = half.fillna(half.median())
split = md.split_ratio.reindex(idx).fillna(1.0)
close = md.eod["close"].ffill()
SPREAD = {}
for n in names:
    q = runs[n]["pos"].reindex(idx).fillna(0)
    dq = (q - q.shift(1).fillna(0) * split).abs()
    SPREAD[n] = (dq * close * half).sum(axis=1).fillna(0) / CAP
SPREAD = pd.DataFrame(SPREAD)


def sharpe(x):
    return np.sqrt(252) * x.mean() / x.std() if x.std() > 0 else np.nan


def maxdd(x):
    c = x.cumsum()
    return (c.cummax() - c).max() * 100


rng = np.random.default_rng(0)
N, BLK, REPS = len(idx), 21, 1000
starts = rng.integers(0, N - BLK, size=(REPS, N // BLK + 1))
boot_idx = (starts[:, :, None] + np.arange(BLK)).reshape(REPS, -1)[:, :N]


def sr_diff_se(a, b):
    """Paired moving-block bootstrap SE of Sharpe(a) - Sharpe(b) on the full daily sample."""
    A, B = a.to_numpy()[boot_idx], b.to_numpy()[boot_idx]
    d = np.sqrt(252) * (A.mean(1) / A.std(1) - B.mean(1) / B.std(1))
    return d.std()


BASE, REF = "band_10 (current)", "band_0"
rows = []
for n in names:
    d = runs[n]["daily"].reindex(idx)
    x, gross_spread = P[n], P[n] - SPREAD[n]
    traded = d["traded_notional"].fillna(0) > 0
    rows.append({
        "config": n, "group": CONFIGS[n][0],
        "sharpe_full": sharpe(x), "sharpe_from_2020-04-03": sharpe(x["2020-04-03":]),
        "dSR_vs_band10": sharpe(x) - sharpe(P[BASE]), "se_dSR (paired boot)": sr_diff_se(x, P[BASE]),
        "ann_ret_pct": x.mean() * 252 * 100, "vol_pct": x.std() * np.sqrt(252) * 100, "maxdd_pct": maxdd(x),
        "commission_$K": d["costs"].sum() / 1e3, "spread_est_$K": SPREAD[n].sum() * CAP / 1e3,
        "sharpe_net_spread": sharpe(gross_spread),
        "turnover_x_per_yr": d["turnover"].sum() / YEARS, "trade_days": int(traded.sum()),
        "TE_vs_daily_pct": (x - P[REF]).std() * np.sqrt(252) * 100,
        "avg_gmv_$MM": d["gmv"][d["gmv"] > 0].mean() / 1e6,
    })
T = pd.DataFrame(rows).set_index("config")
T.to_csv(OUT / "summary.csv")

# ---- regimes: PnL (% of capital), commission-net
REG = [("crash", "2020-02-20", "2020-03-23"), ("rebound", "2020-03-24", "2020-06-30"), ("2021", "2021-01-01", "2021-12-31"),
       ("2022", "2022-01-01", "2022-12-31"), ("2023-24", "2023-01-01", "2024-12-31"), ("2025-26", "2025-01-01", "2026-12-31")]
R = pd.DataFrame({n: {r: P[n][a:z].sum() * 100 for r, a, z in REG} for n in names}).T
R.to_csv(OUT / "regime_pnl_pct.csv")
RS = pd.DataFrame({n: {r: sharpe(P[n][a:z]) for r, a, z in REG if r not in ("crash",)} for n in names}).T
RS.to_csv(OUT / "regime_sharpe.csv")

# ---- vol-state breakdown (sigma_t / sigma_ref known at T, from the current-band run's diagnostics)
dg = runs[BASE]["diag"].reindex(idx)
ratio = dg["ratio"]
state = pd.cut(ratio, [0, 0.8, 1.25, 99], labels=["calm (<0.8)", "normal", "stressed (>1.25)"])
V = {}
for n in names:
    d = runs[n]["daily"].reindex(idx)
    tr = d["traded_notional"].fillna(0) > 0
    for s in state.cat.categories:
        m = (state == s).to_numpy()
        V[(n, s)] = {"days": int(m.sum()), "ann_ret_pct": P[n][m].mean() * 25200, "sharpe": sharpe(P[n][m]),
                     "trade_freq_pct": tr[m].mean() * 100, "commission_bp_per_yr": d["costs"][m].mean() * 252 / CAP * 1e4,
                     "spread_bp_per_yr": SPREAD[n][m].mean() * 252 * 1e4}
V = pd.DataFrame(V).T
V.index.names = ["config", "vol_state"]
V.to_csv(OUT / "vol_state.csv")

# ---- mechanism: how fast does the book drift from target, by vol state (zero-band run: l1 = one-day drift)
mech = runs[REF]["diag"].reindex(idx).assign(state=state)
M = mech.groupby("state")[["l1", "mult", "ratio"]].median()
M["half_spread_bp_credit+hedge"] = [float((half.rename(columns=md.ticker_for)[["HYG", "JNK", "USHY", "BKLN", "SRLN", "LQD", "VCIT", "EMB", "SHY", "IEI", "IEF", "TLH", "TLT"]]
                                           .mean(axis=1)[(state == s).to_numpy()]).median() * 1e4) for s in M.index]
M.to_csv(OUT / "mechanism.csv")

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(T.drop(columns=["group"]).round(3).to_string())
print("\nREGIME PnL %\n", R.round(2).to_string())
print("\nREGIME SHARPE\n", RS.round(2).to_string())
print("\nVOL STATE\n", V.round(2).to_string())
print("\nMECHANISM\n", M.round(4).to_string())
