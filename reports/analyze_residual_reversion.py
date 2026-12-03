"""Build the tables and charts for reports/residual_reversion.md from the grid results.

    python reports/run_residual_reversion.py      # backtests (about 5 min on 6 cores)
    python reports/analyze_residual_reversion.py  # writes reports/residual_reversion_tables.md + PNGs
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

from src.config import BacktestConfig  # noqa: E402
from src.data_loader import DataLoader  # noqa: E402
from src.performance import PerformanceAnalyzer, max_drawdown, sharpe_ratio  # noqa: E402
from src.signal_analysis import SignalAnalyzer  # noqa: E402

GRID = ROOT / "results" / "residual_reversion_grid"
REP = ROOT / "reports"
TRAIN = ("2021-01-01", "2022-12-31")
TEST = ("2023-01-01", "2026-12-31")
C0 = BacktestConfig().initial_capital


def load(name):
    with open(GRID / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def period_stats(d: pd.DataFrame) -> dict:
    r, g = d["pnl"] / C0, (d["pnl"] + d["costs"]) / C0
    dd_usd, dd_pct = max_drawdown(d["pnl"], C0)
    return {
        "net PnL ($K)": d["pnl"].sum() / 1e3,
        "ann. return": 252 * r.mean(),
        "ann. vol": math.sqrt(252) * r.std(ddof=1),
        "net Sharpe": sharpe_ratio(r),
        "gross Sharpe": sharpe_ratio(g),
        "costs ($K/yr)": 252 * d["costs"].mean() / 1e3,
        "turnover (x cap/day)": d["turnover"].mean(),
        "max DD ($K)": dd_usd / 1e3,
        "avg GMV ($MM)": d["gmv"].mean() / 1e6,
    }


def fmt_table(df: pd.DataFrame, pct=(), dec=2) -> str:
    out = df.copy().astype(object)
    for c in df.columns:
        if c in pct:
            out[c] = [f"{v:.2%}" for v in df[c]]
        elif df[c].dtype.kind in "fi":
            out[c] = [f"{v:,.{dec}f}" for v in df[c]]
    return out.to_markdown()


def main():
    logging.disable(logging.WARNING)
    md = DataLoader(ROOT / "data").load()
    tr = md.total_return
    bench = {t: tr[md.symbol_for(t)].fillna(0.0) for t in ("AGG", "HYG", "LQD", "TLT")}
    lines = []

    v1, v0 = load("v1_final"), load("v0_preregistered")
    d1 = v1["daily"]
    live = d1.index[~d1["warmup"]]
    d1l = d1.loc[live]

    # ---- 1. headline (framework metrics, all days incl. warm-up as the project requires)
    pa = PerformanceAnalyzer()
    for nm, run in (("v1_final", v1), ("v0_preregistered", v0)):
        from types import SimpleNamespace
        m = pa.summary(SimpleNamespace(daily=run["daily"]), bench["AGG"])
        lines.append(f"### Framework metrics: {nm} (all {m['n_days']} days, warm-up included)\n")
        lines.append(PerformanceAnalyzer.format_summary(m).join(["```\n", "\n```\n"]))

    # ---- 2. by period
    rows = {}
    for nm, run in (("v0_preregistered", v0), ("v1_final", v1)):
        d = run["daily"].loc[live]
        rows[(nm, "trading period")] = period_stats(d)
        for y, g in d.groupby(d.index.year):
            rows[(nm, str(y))] = period_stats(g)
    t = pd.DataFrame(rows).T
    lines.append("### Performance by period (trading days only)\n")
    lines.append(fmt_table(t, pct=("ann. return", "ann. vol", "turnover (x cap/day)")) + "\n")

    # ---- 3. neutrality: betas of daily strategy returns to market ETFs
    r1 = d1l["pnl"] / C0
    nb = {}
    for t_, b in bench.items():
        bb = b.reindex(live)
        beta = np.cov(r1, bb)[0, 1] / bb.var()
        nb[t_] = {"beta": beta, "corr": r1.corr(bb)}
    lines.append("### Market exposure of v1 daily returns\n")
    lines.append(fmt_table(pd.DataFrame(nb).T, dec=3) + "\n")
    ex = {
        "avg |DV01| ($/bp)": d1l["dv01"].abs().mean(),
        "95th pct |DV01| ($/bp)": d1l["dv01"].abs().quantile(0.95),
        "avg long MV ($MM)": d1l["long_mv"].mean() / 1e6,
        "avg short MV ($MM)": d1l["short_mv"].mean() / 1e6,
        "avg positions": d1l["n_positions"].mean(),
        "days gross cap binding (scale<1)": int((d1l["gross_scale"] < 1).sum()),
        "GMV breach days": int(d1l["gmv_breach"].sum()),
    }
    diag = pd.DataFrame(v1["diagnostics"]).set_index("date")
    ex.update({
        "avg universe size": diag["n_universe"].mean(),
        "avg longs / shorts (alpha)": f"{diag['n_long'].mean():.1f} / {diag['n_short'].mean():.1f}",
        "avg alpha gross target ($MM)": diag["alpha_gross"].mean() / 1e6,
        "avg hedge gross target ($MM)": diag["hedge_gross"].mean() / 1e6,
        "PCA variance explained (k=3)": f"{diag['explained_var'].mean():.1%}",
    })
    lines.append(pd.Series(ex, name="value").to_frame().to_markdown() + "\n")

    # ---- 4. signal diagnostics
    sa = SignalAnalyzer(tr)
    ic = sa.analyze(v1["signals"], horizons=(1, 2, 5, 10, 20))
    # Overlapping h-day windows make daily IC observations autocorrelated, which inflates t_stat.
    # t_nonoverlap uses every h-th day only (h disjoint sub-samples; median t reported).
    tno = {}
    for (kind, h) in ic.index:
        ser = sa.ic_series(v1["signals"], h, rank=(kind == "RankIC"))
        ts = [x.mean() / x.std(ddof=1) * math.sqrt(len(x)) for x in (ser.iloc[o::h] for o in range(h))]
        tno[(kind, h)] = float(np.median(ts))
    ic["t_nonoverlap"] = pd.Series(tno)
    lines.append("### Signal IC (signal = -s-score, forward total return from close_T)\n")
    lines.append(fmt_table(ic[["mean", "std", "icir_annualized", "t_stat", "t_nonoverlap", "hit_rate", "n_days"]],
                           dec=4) + "\n")

    # ---- 5. grid + walk-forward selection
    g = {}
    for p in sorted(GRID.glob("*.pkl")):
        if p.stem.startswith("bench_"):
            continue
        run = load(p.stem)
        d = run["daily"]
        d = d.loc[~d["warmup"]]
        full, trn, tst = period_stats(d), period_stats(d.loc[TRAIN[0]:TRAIN[1]]), period_stats(d.loc[TEST[0]:TEST[1]])
        g[p.stem] = {
            "full net SR": full["net Sharpe"], "full gross SR": full["gross Sharpe"],
            "turnover": full["turnover (x cap/day)"], "costs $K/yr": full["costs ($K/yr)"],
            "train net SR": trn["net Sharpe"], "test net SR": tst["net Sharpe"],
            "test gross SR": tst["gross Sharpe"], "test net PnL $K": tst["net PnL ($K)"],
        }
    G = pd.DataFrame(g).T.sort_values("train net SR", ascending=False)
    lines.append("### Configuration grid, sorted by TRAIN (2021-22) net Sharpe\n")
    lines.append(fmt_table(G) + "\n")
    cands = G.loc[G.index.str.startswith("grid_")]
    pick = cands["train net SR"].idxmax()
    lines.append(f"**Walk-forward pick (best train net Sharpe among grid_*):** `{pick}` -> "
                 f"test net Sharpe {G.loc[pick, 'test net SR']:.2f}, test net PnL ${G.loc[pick, 'test net PnL $K']:,.0f}K\n")

    # ---- 6. entry-threshold sweep (slow family: exit at mean, no 3PM)
    hedge_syms = {md.symbol_for(t) for t in ("IEF", "TLT", "LQD", "HYG", "EMB", "MUB")}
    sw = {}
    for p in sorted(GRID.glob("sweep_*.pkl")):
        run = load(p.stem)
        cfg, d = run["config"], run["daily"]
        d = d.loc[~d["warmup"]]
        pos = run["positions"].loc[d.index]
        alpha = np.sign(pos[[c for c in pos.columns if c not in hedge_syms]])
        opened = ((alpha != 0) & (alpha != alpha.shift().fillna(0))).to_numpy().sum()
        held = (alpha != 0).to_numpy().sum()                       # name-days in an alpha position
        diag = pd.DataFrame(run["diagnostics"]).set_index("date")
        full, trn, tst = period_stats(d), period_stats(d.loc[TRAIN[0]:TRAIN[1]]), period_stats(d.loc[TEST[0]:TEST[1]])
        gross_pnl = (d["pnl"] + d["costs"]).sum()
        sw[(cfg["entry"], f"{cfg['max_name_frac']:.0%}")] = {
            "avg GMV $MM": full["avg GMV ($MM)"],
            "turnover x cap/day": full["turnover (x cap/day)"],
            "turnover % GMV/day": d["traded_notional"].sum() / d["gmv"].sum(),
            "days w/ alpha pos": float(((diag["n_long"] + diag["n_short"]) > 0).mean()),
            "avg alpha names": float((diag["n_long"] + diag["n_short"]).mean()),
            "positions opened": int(opened),
            "avg hold (days)": held / max(opened, 1),
            "gross SR": full["gross Sharpe"], "net SR": full["net Sharpe"],
            "net PnL $K": full["net PnL ($K)"], "costs $K/yr": full["costs ($K/yr)"],
            "costs % gross PnL": d["costs"].sum() / gross_pnl if gross_pnl > 0 else float("nan"),
            "max DD $K": full["max DD ($K)"],
            "train net SR": trn["net Sharpe"], "test net SR": tst["net Sharpe"],
        }
    if sw:
        S = pd.DataFrame(sw).T.sort_index()
        S.index.names = ["entry |s|", "max/name"]
        lines.append("### Entry-threshold sweep (exit at mean, no 3PM update)\n")
        lines.append(fmt_table(S, pct=("turnover x cap/day", "turnover % GMV/day", "days w/ alpha pos",
                                       "costs % gross PnL")) + "\n")

    # ---- 7. versus long-only buy-and-hold of liquid ETFs (same engine, same start day)
    bil = tr[md.symbol_for("BIL")].fillna(0.0)                     # T-bill proxy for financing costs
    runs = {
        "Liquid-10 buy & hold, $10MM (1x)": "bench_liquid10_10mm",
        "Liquid-10 buy & hold, $57MM (5.7x)": "bench_liquid10_57mm",
        "AGG buy & hold, $10MM": "bench_agg_10mm",
        "Strategy v1 (default)": "v1_final",
        f"Strategy walk-forward pick ({pick})": pick,
        "Strategy k=1 (lead)": "k1",
    }
    base = load("bench_liquid10_10mm")["daily"].loc[live, "pnl"] / C0
    cmp_rows, yearly, curves = {}, {}, {}
    for label, nm in runs.items():
        d = load(nm)["daily"].loc[live]
        st = period_stats(d)
        r = d["pnl"] / C0
        # Real-world carry: capital earns T-bills, the net market value (long + short, shorts negative)
        # is financed at T-bills. Excess return over cash = PnL - rf * net MV. Borrow fees ignored.
        rf_t = bil.reindex(live)
        carry = rf_t * (d["long_mv"] + d["short_mv"])
        excess = (d["pnl"] - carry) / C0
        dd_usd, dd_pct = max_drawdown(d["pnl"], C0)
        cmp_rows[label] = {
            "net PnL $K": st["net PnL ($K)"], "ann. return": st["ann. return"], "ann. vol": st["ann. vol"],
            "Sharpe (rf=0, rules)": st["net Sharpe"], "max DD $K": dd_usd / 1e3, "max DD %": dd_pct,
            "corr w/ liquid-10": r.corr(base),
            "avg net MV $MM": (d["long_mv"] + d["short_mv"]).mean() / 1e6,
            "excess ret over T-bills": 252 * excess.mean(),
            "Sharpe (excess, real financing)": sharpe_ratio(excess),
        }
        yearly[label] = d["pnl"].groupby(d.index.year).sum() / 1e3
        curves[label] = d["pnl"].cumsum() / 1e6
    lines.append("### Versus long-only buy-and-hold (trading period only, 2021-01-05 onward)\n")
    lines.append("Benchmarks buy on the strategy's first trading day, through the same engine (3% volume cap, "
                 "$0.0035/share). Liquid-10 = 10 ETFs with the highest 60-day median $ volume on the buy date, "
                 "equal $. The project rules set financing to zero (Sharpe rf=0 column). The excess columns use "
                 "BIL's daily total return as the T-bill rate: capital earns it and net market value pays it, "
                 "so excess return = (PnL - rf x net MV) / $10MM. Short borrow fees are ignored.\n")
    lines.append(fmt_table(pd.DataFrame(cmp_rows).T,
                           pct=("ann. return", "ann. vol", "max DD %", "excess ret over T-bills")) + "\n")
    members = load("bench_liquid10_10mm").get("members", [])
    lines.append("Liquid-10 members: " + ", ".join(md.ticker_for(s) for s in members) + "\n")
    lines.append("#### Net PnL by calendar year ($K)\n")
    lines.append(pd.DataFrame(yearly).round(0).to_markdown() + "\n")
    (REP / "residual_reversion_tables.md").write_text("\n".join(lines), encoding="utf-8")

    fig2, ax2 = plt.subplots(figsize=(11, 5))
    for label, c in curves.items():
        ax2.plot(c.index, c, lw=1.6 if "Strategy" in label else 1.0, ls="-" if "Strategy" in label else "--",
                 label=label)
    ax2.axhline(0, color="k", lw=0.6)
    ax2.set_ylabel("Cumulative net PnL ($MM), no financing cost")
    ax2.set_title("Residual reversion vs long-only buy-and-hold of liquid credit ETFs")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(REP / "residual_reversion_vs_buyhold.png", dpi=110)

    # ---- charts
    fig, ax = plt.subplots(4, 1, figsize=(11, 13))
    for nm, run, ls in (("v1 net", v1, "-"), ("v0 net", v0, ":")):
        d = run["daily"]
        ax[0].plot(d.index, d["pnl"].cumsum() / 1e6, ls, label=nm)
    ax[0].plot(d1.index, (d1["pnl"] + d1["costs"]).cumsum() / 1e6, "--", label="v1 gross (before costs)")
    best = load(pick)["daily"]
    ax[0].plot(best.index, best["pnl"].cumsum() / 1e6, "-.", label=f"walk-forward pick net ({pick})")
    k1 = load("k1")["daily"]
    ax[0].plot(k1.index, k1["pnl"].cumsum() / 1e6, lw=0.9, label="k=1 net (lead, not selected)")
    ax[0].axvline(pd.Timestamp(TEST[0]), color="grey", lw=1)
    ax[0].set_ylabel("Cumulative PnL ($MM)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Residual reversion: cumulative PnL (grey line = start of test period)")
    ax[1].plot(d1.index, d1["gmv"] / 1e6, label="GMV")
    ax[1].plot(d1.index, d1["long_mv"] / 1e6, lw=0.8, label="long MV")
    ax[1].plot(d1.index, -d1["short_mv"] / 1e6, lw=0.8, label="|short MV|")
    ax[1].axhline(60, ls="--", color="k", lw=1)
    ax[1].set_ylabel("$MM")
    ax[1].legend(fontsize=8)
    ax[2].plot(d1.index, d1["dv01"] / 1e3)
    ax[2].set_ylabel("Book DV01 ($K/bp)")
    icd = ic.xs("IC", level="type")
    se = (icd["mean"] / icd["t_nonoverlap"]).abs()       # standard error implied by the non-overlapping t-stat
    ax[3].bar(icd.index.astype(str), icd["mean"], yerr=1.96 * se, capsize=4)
    ax[3].set_title("Signal IC by horizon (95% CI from non-overlapping samples)")
    ax[3].set_xlabel("horizon (days)")
    ax[3].set_ylabel("mean IC (95% CI)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REP / "residual_reversion.png", dpi=110)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
