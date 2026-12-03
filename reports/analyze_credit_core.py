"""Tables and charts for reports/credit_core_dial.md (run reports/run_credit_core.py first)."""
from __future__ import annotations

import logging
import math
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import BacktestConfig  # noqa: E402
from src.data_loader import DataLoader  # noqa: E402
from src.performance import PerformanceAnalyzer, drawdowns, max_drawdown, sharpe_ratio  # noqa: E402

RES = ROOT / "results" / "credit_core"
GRID = ROOT / "results" / "residual_reversion_grid"
REP = ROOT / "reports"
C0 = BacktestConfig().initial_capital
LABELS = {
    "bench_liquid10_20mm": "Liquid-10 buy & hold ($20MM)",
    "core_unhedged": "Core, unhedged",
    "core_hedged": "Core, fully hedged",
    "core_static50": "Core, fixed 50% hedge",
    "core_dial": "Core + dial",
    "full_static50": "Core + 50% hedge + overlay",
    "full": "Core + dial + overlay (proposed)",
    "full_hedged": "Core + full hedge + overlay (post hoc)",
    "overlay_stable": "Overlay alone (stable hedge)",
}


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def stats(d: pd.DataFrame, rf: pd.Series) -> dict:
    r = d["pnl"] / C0
    carry = rf.reindex(d.index).fillna(0.0) * (d["long_mv"] + d["short_mv"])
    ex = (d["pnl"] - carry) / C0
    dd_usd, dd_pct = max_drawdown(d["pnl"], C0)
    _, ddp = drawdowns(d["pnl"], C0)
    under = (ddp > 0).astype(int)
    longest = int(under.groupby((under != under.shift()).cumsum()).sum().max()) if under.any() else 0
    return {
        "net PnL $K": d["pnl"].sum() / 1e3, "ann. return": 252 * r.mean(), "ann. vol": math.sqrt(252) * r.std(ddof=1),
        "Sharpe": sharpe_ratio(r), "Sharpe (excess, real fin.)": sharpe_ratio(ex),
        "max DD $K": dd_usd / 1e3, "max DD %": dd_pct, "longest DD (days)": longest,
        "costs $K/yr": 252 * d["costs"].mean() / 1e3, "turnover x cap/day": d["turnover"].mean(),
        "avg GMV $MM": d["gmv"].mean() / 1e6, "avg DV01 $K/bp": d["dv01"].mean() / 1e3,
    }


def fmt(df, pct=()):
    out = df.copy().astype(object)
    for c in df.columns:
        if c in pct:
            out[c] = [f"{v:.2%}" for v in df[c]]
        elif df[c].dtype.kind in "fi":
            out[c] = [f"{v:,.2f}" for v in df[c]]
    return out.to_markdown()


def main():
    logging.disable(logging.WARNING)
    md = DataLoader(ROOT / "data").load()
    tr = md.total_return
    rf = tr[md.symbol_for("BIL")].fillna(0.0)
    runs = {k: load(RES / f"{k}.pkl") for k in LABELS}
    live = runs["full"]["daily"].index[~runs["full"]["daily"]["warmup"]]
    lines = []
    pct = ("ann. return", "ann. vol", "max DD %", "turnover x cap/day")

    # 1. headline (framework metrics, all days) for the proposed strategy
    for k in ("full", "full_hedged"):
        m = PerformanceAnalyzer().summary(SimpleNamespace(daily=runs[k]["daily"]), tr[md.symbol_for("AGG")].fillna(0.0))
        lines.append(f"### Framework metrics: {LABELS[k]} (all 1,699 days, warm-up included)\n")
        lines.append(PerformanceAnalyzer.format_summary(m).join(["```\n", "\n```\n"]))

    # 2. ablation table (trading period)
    T = pd.DataFrame({LABELS[k]: stats(v["daily"].loc[live], rf) for k, v in runs.items()}).T
    lines.append("### Building up the strategy (trading days 2021-01-05 onward)\n")
    lines.append(fmt(T, pct) + "\n")

    # 3. by year
    Y = pd.DataFrame({LABELS[k]: v["daily"].loc[live, "pnl"].groupby(live.year).sum() / 1e3 for k, v in runs.items()})
    lines.append("### Net PnL by year ($K)\n")
    lines.append(Y.round(0).to_markdown() + "\n")

    # 4. rate-shock windows
    windows = {"2021 Q1 (reflation)": ("2021-01-05", "2021-03-31"), "2022 (hiking cycle)": ("2022-01-01", "2022-10-31"),
               "Aug-Oct 2023 (long-end selloff)": ("2023-08-01", "2023-10-31"),
               "Mar 2023 (SVB)": ("2023-03-01", "2023-03-31"), "Apr 2025 (tariffs)": ("2025-04-01", "2025-04-30")}
    W = pd.DataFrame({w: {LABELS[k]: v["daily"].loc[a:b, "pnl"].sum() / 1e3 for k, v in runs.items()}
                      for w, (a, b) in windows.items()})
    lines.append("### PnL in stress windows ($K)\n")
    lines.append(W.round(0).to_markdown() + "\n")

    # 5. does the dial predict? monthly dial vs next-month return of the duration it controls
    dial = pd.DataFrame(runs["full"]["dial_diag"]).set_index("date")
    long_syms = [md.symbol_for(t) for t in ("TLT", "VGLT", "SPTL", "SCHQ")]
    long_r = tr[long_syms].median(axis=1).fillna(0.0)
    excess = long_r - rf
    nxt = []
    for i, d0 in enumerate(dial.index):
        d1 = dial.index[i + 1] if i + 1 < len(dial) else tr.index[-1]
        nxt.append((1 + excess.loc[d0:d1].iloc[1:]).prod() - 1)              # from close of d0 to d1
    dial["next_month_long_tsy_excess"] = nxt
    rows = {}
    for c in ("trend", "carry", "value", "dial"):
        x, y = dial[c], dial["next_month_long_tsy_excess"]
        rho = x.corr(y)
        n = len(x)
        rows[c] = {"corr with next-month long-Tsy excess return": rho,
                   "t (approx)": rho * math.sqrt((n - 2) / max(1 - rho ** 2, 1e-12)), "months": n,
                   "hit rate (sign)": float((np.sign(x) == np.sign(y))[x != 0].mean())}
    lines.append("### Dial signals vs next-month excess return of long Treasuries\n")
    lines.append(pd.DataFrame(rows).T.round(3).to_markdown() + "\n")
    dial_pnl = runs["core_dial"]["daily"].loc[live, "pnl"] - runs["core_static50"]["daily"].loc[live, "pnl"]
    lines.append(f"Dial value added vs fixed 50% hedge: ${dial_pnl.sum() / 1e3:,.0f}K total, "
                 f"Sharpe of the difference {sharpe_ratio(dial_pnl / C0):.2f}, "
                 f"monthly hit rate {(dial_pnl.resample('ME').sum() > 0).mean():.0%}\n")

    # 6. overlay: stable hedge vs daily re-hedge, and diversification
    old = load(GRID / "grid_e2.25_xmean_3pm0.pkl")["daily"].loc[live]
    new = runs["overlay_stable"]["daily"].loc[live]
    O = pd.DataFrame({"daily re-hedge (earlier walk-forward pick)": stats(old, rf),
                      "stable hedge (tolerance 25%)": stats(new, rf)}).T
    lines.append("### Overlay: effect of the stable hedge\n")
    lines.append(fmt(O, pct) + "\n")
    core_r = runs["core_dial"]["daily"].loc[live, "pnl"]
    ov_r = runs["full"]["daily"].loc[live, "pnl"] - core_r
    lines.append(f"Overlay contribution inside the full book: ${ov_r.sum() / 1e3:,.0f}K, "
                 f"correlation with core+dial daily PnL {ov_r.corr(core_r):.2f}\n")

    # 7. core composition
    cd = pd.DataFrame(runs["full"]["core_diag"]).set_index("date")
    lines.append("### Core composition (monthly rebalances)\n")
    lines.append(cd[["n_names", "avg_own_spread_bp", "avg_duration"]].describe().T[["mean", "min", "max"]]
                 .round(2).to_markdown() + "\n")
    (REP / "credit_core_dial_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # charts
    fig, ax = plt.subplots(3, 1, figsize=(11, 12), sharex=True)
    for k in ("bench_liquid10_20mm", "core_unhedged", "core_hedged", "core_static50", "core_dial", "full", "full_hedged"):
        c = runs[k]["daily"].loc[live, "pnl"].cumsum() / 1e6
        ax[0].plot(c.index, c, lw=2.0 if k == "full" else 1.0, ls="--" if k.startswith("bench") else "-",
                   label=LABELS[k])
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("Cumulative net PnL ($MM)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Value credit core: hedging, duration dial and overlay")
    for k in ("bench_liquid10_20mm", "core_unhedged", "full", "full_hedged"):
        _, ddp = drawdowns(runs[k]["daily"].loc[live, "pnl"], C0)
        ax[1].plot(ddp.index, -ddp * 100, lw=1.2, label=LABELS[k])
    ax[1].set_ylabel("Drawdown (% of capital)")
    ax[1].legend(fontsize=8)
    ax[2].step(dial.index, dial["f"], where="post", label="fraction of core DV01 kept (f)", color="k")
    for c, col in (("trend", "tab:blue"), ("carry", "tab:orange"), ("value", "tab:green")):
        ax[2].step(dial.index, dial[c], where="post", lw=0.8, alpha=0.7, label=c, color=col)
    ax[2].axhline(0.5, color="grey", ls=":", lw=1)
    ax[2].set_ylabel("Dial")
    ax[2].legend(fontsize=8, ncol=4)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REP / "credit_core_dial.png", dpi=110)


if __name__ == "__main__":
    main()
