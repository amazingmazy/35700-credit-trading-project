"""Tables and charts for reports/universe40_strategies.md (run reports/run_universe40.py first).

Sharpe = project formula over all 1,699 days (rf = 0). "vs T-bills" charges the T-bill rate on the net market value,
using the team convention (SHV yield field, lagged one day). "213 ETFs" columns re-score the earlier
full-universe runs (supplied dividend file) with the same formulas.
"""
from __future__ import annotations

import logging
import math
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loader import DataLoader  # noqa: E402
from src.performance import drawdowns, max_drawdown, sharpe_ratio  # noqa: E402

C0 = 1e7
R40 = ROOT / "results" / "universe40"
TANVI = ROOT.parent / "Credit Trading - universe-40-filter" / "results" / "combined" / "daily_pnl.csv"
OLD = {  # earlier full-universe run of the same configuration
    "rr_v1": "residual_reversion_grid/v1_final", "rr_walkforward": "residual_reversion_grid/grid_e2.25_xmean_3pm0",
    "rr_k1": "residual_reversion_grid/k1",
    "core_unhedged": "credit_core/core_unhedged", "core_hedged": "credit_core/core_hedged",
    "core_static50": "credit_core/core_static50", "core_dial": "credit_core/core_dial", "full": "credit_core/full",
    "full_hedged": "credit_core/full_hedged", "insample_max": "universe_dividends/full_raw",
    "liquid10_10mm": "residual_reversion_grid/bench_liquid10_10mm", "liquid10_20mm": "credit_core/bench_liquid10_20mm",
    "agg_10mm": "residual_reversion_grid/bench_agg_10mm",
}
GROUPS = [
    ("Residual-reversion stat arb", [("rr_v1", "v1: A&L defaults"), ("rr_walkforward", "walk-forward pick (entry 2.25, exit at mean)"),
                                     ("rr_k1", "1 PCA factor")]),
    ("Value credit core ($20MM)", [("core_unhedged", "unhedged"), ("core_static50", "fixed 50% DV01 hedge"),
                                   ("core_dial", "duration dial"), ("core_hedged", "fully DV01-hedged")]),
    ("Core + overlay", [("full", "core + dial + overlay"), ("full_hedged", "core fully hedged + overlay")]),
    ("In-sample optimized", [("insample_max", "insample_max (tuned on 213 ETFs)"),
                             ("insample40_s0.5", "re-tuned on 40 ETFs, scale 0.5"),
                             ("insample40_s0.4", "re-tuned on 40 ETFs, scale 0.4")]),
    ("Benchmarks (long only)", [("liquid10_10mm", "10 most liquid, $10MM"), ("liquid10_20mm", "10 most liquid, $20MM"),
                                ("agg_10mm", "AGG, $10MM")]),
]


def load(path: Path) -> pd.DataFrame:
    with open(path, "rb") as f:
        return pickle.load(f)["daily"]


def stats(d: pd.DataFrame, rf: pd.Series) -> dict:
    r = d["pnl"] / C0
    ex = (d["pnl"] - rf.reindex(d.index).fillna(0.0) * (d["long_mv"] + d["short_mv"])) / C0
    dd_usd, dd_pct = max_drawdown(d["pnl"], C0)
    y = d.index.year
    return {
        "Sharpe": sharpe_ratio(r), "Sharpe ex-2020": sharpe_ratio(r[y != 2020]), "Sharpe vs T-bills": sharpe_ratio(ex),
        "net PnL $K": d["pnl"].sum() / 1e3, "ann. vol": math.sqrt(252) * r.std(ddof=1), "max DD": dd_pct,
        "2022 PnL $K": d.loc[y == 2022, "pnl"].sum() / 1e3,
        "costs $K/yr": 252 * d["costs"].mean() / 1e3, "avg GMV $MM": d["gmv"].mean() / 1e6,
        "max GMV $MM": d["gmv"].max() / 1e6,
    }


def main():
    logging.disable(logging.WARNING)
    md = DataLoader(ROOT / "data").load()
    rf = (md.eod["yield"][md.symbol_for("SHV")].ffill().shift(1) / 100 / 252).fillna(0.0)
    runs = {p.stem: load(p) for p in sorted(R40.glob("*.pkl"))}
    old = {k: load(ROOT / "results" / f"{v}.pkl") for k, v in OLD.items() if (ROOT / "results" / f"{v}.pkl").exists()}
    lines = []

    rows = []
    for group, items in GROUPS:
        for key, label in items:
            if key not in runs:
                continue
            s = stats(runs[key], rf)
            s_old = stats(old[key], rf) if key in old else {}
            rows.append({"group": group, "strategy": label, **s,
                         "Sharpe, 213 ETFs": s_old.get("Sharpe", np.nan),
                         "ex-2020, 213 ETFs": s_old.get("Sharpe ex-2020", np.nan)})
    T = pd.DataFrame(rows)
    pct = ("ann. vol", "max DD")
    show = T.copy()
    for c in T.columns:
        if c in pct:
            show[c] = [f"{v:.1%}" for v in T[c]]
        elif T[c].dtype.kind == "f":
            show[c] = [f"{v:,.2f}" if abs(v) < 100 else f"{v:,.0f}" for v in T[c]]
    lines.append("### All strategies on the 40-ETF universe (all 1,699 days)\n")
    lines.append(show.to_markdown(index=False) + "\n")

    # by year, for the main candidates
    main_keys = ["core_hedged", "full_hedged", "insample_max", "insample40_s0.5", "liquid10_20mm"]
    Y = pd.DataFrame({k: runs[k]["pnl"].groupby(runs[k].index.year).sum() / 1e3 for k in main_keys if k in runs})
    lines.append("### Net PnL by year ($K)\n")
    lines.append(Y.round(0).to_markdown() + "\n")
    YS = pd.DataFrame({k: runs[k]["pnl"].groupby(runs[k].index.year).apply(lambda x: sharpe_ratio(x / C0))
                       for k in main_keys if k in runs})
    lines.append("### Sharpe by year\n")
    lines.append(YS.round(2).to_markdown() + "\n")

    # correlations and a blend with Tanvi's combined book (run on the same 40 ETFs on the branch)
    series = {k: runs[k]["pnl"] for k in ["core_hedged", "rr_k1", "rr_walkforward", "insample_max", "insample40_s0.5"] if k in runs}
    if TANVI.exists():
        tv = pd.read_csv(TANVI, index_col=0, parse_dates=True).iloc[:, 0]
        series["tanvi_combined"] = tv
        a = runs["insample40_s0.5"]["pnl"].reindex(tv.index).fillna(0.0)
        X = np.column_stack([a.to_numpy(), tv.to_numpy()])
        z = np.linalg.solve(np.cov(X.T), X.mean(0))
        w = z / z.sum()
        blend = {f"50/50 ours + Tanvi": 0.5 * a + 0.5 * tv, f"tangency ({w[0]:.2f} ours / {w[1]:.2f} Tanvi)": X @ w}
        brow = {"ours (re-tuned, 0.5)": sharpe_ratio(a / C0), "Tanvi combined (A)": sharpe_ratio(tv / C0)}
        brow.update({k: sharpe_ratio(pd.Series(v, index=tv.index) / C0) for k, v in blend.items()})
        lines.append("### Combining with Tanvi's combined book (both on 40 ETFs; paper blend of daily PnL)\n")
        lines.append(pd.Series(brow, name="Sharpe").round(2).to_frame().to_markdown() + "\n")
    C = pd.DataFrame(series).corr()
    lines.append("### Daily PnL correlations\n")
    lines.append(C.round(2).to_markdown() + "\n")

    (ROOT / "reports" / "universe40_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    fig, ax = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    plot = [("liquid10_20mm", "10 most liquid, buy & hold $20MM", "--"), ("core_unhedged", "Value core, unhedged", "-"),
            ("core_hedged", "Value core, fully hedged", "-"), ("full_hedged", "Core hedged + overlay", "-"),
            ("insample40_s0.5", "In-sample re-tuned (40 ETFs)", "-"), ("rr_k1", "Stat arb, 1 factor", ":")]
    for k, label, ls in plot:
        if k in runs:
            ax[0].plot(runs[k].index, runs[k]["pnl"].cumsum() / 1e6, ls, lw=1.8 if "insample" in k else 1.1, label=label)
            _, ddp = drawdowns(runs[k]["pnl"], C0)
            ax[1].plot(ddp.index, -ddp * 100, ls, lw=1.1, label=label)
    if TANVI.exists():
        ax[0].plot(tv.index, tv.cumsum() / 1e6, "-.", lw=1.1, label="Tanvi combined (A)")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("Cumulative net PnL ($MM)")
    ax[0].set_title("Strategies on the 40-ETF trading universe")
    ax[0].legend(fontsize=8)
    ax[1].set_ylabel("Drawdown (% of $10MM)")
    for a_ in ax:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "universe40_strategies.png", dpi=110)


if __name__ == "__main__":
    main()
