"""Which 4-5 strategies make the best portfolio? Candidate runs, then a search over combinations.

    python scripts/strategy_selection.py run [names]  # engine run of every candidate (or the named ones) alone (slow)
    python scripts/strategy_selection.py select   # score every 4- and 5-strategy combination (fast)
    python scripts/strategy_selection.py engine [keys]  # run the chosen portfolios as one book each (slow)
    python scripts/strategy_selection.py size     # the chosen portfolio (C) at 1x to 2x size (slow)

Rules fixed before any combination was scored:
  * Candidates and their settings are listed in CANDIDATES below: each strategy's documented default, or the
    common 20-day hold for the research books (60 days for HY hazard edge, its audited headline).
  * The value credit core enters as two mutually exclusive versions (fully hedged, duration dial); no portfolio
    holds both. credit_rv is not a candidate: its two parts (value core, residual reversion) are.
  * Universe: the 40-ETF screen (DataLoader default). Every candidate runs alone through the engine with $10MM.
  * A portfolio holds its strategies in equal dollar shares: its daily PnL is the mean of their daily PnLs, the
    same as running each at 1/n of its size. Netting and the shared volume cap are ignored here; the chosen
    portfolios are re-run as one book afterwards.
  * Sharpe = project formula on PnL / $10MM, every day included.

Selection checks reported (not only the best full-sample Sharpe):
  * Sharpe in 2020-22 and 2023-26, and the worse of the two;
  * split-sample choice: best portfolio on one half, scored on the other;
  * deflated Sharpe ratio (Bailey and Lopez de Prado, 2014) for the number of portfolios tried.
Writes results/selection/*.csv.
"""
from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "selection"
CAP = 1e7
EXCLUSIVE = [{"value_core_hedged", "value_core_dial"}, {"residual_reversion", "residual_reversion_3f"}]
HALVES = {"2020_22": lambda i: i.year <= 2022, "2023_26": lambda i: i.year >= 2023}

CANDIDATES = {
    "vol_managed": "Volatility-managed credit (VolManagedCredit defaults)",
    "value_core_hedged": "Value credit core, fully rates-hedged (credit_rv core settings)",
    "value_core_dial": "Value credit core with the duration dial (credit_rv core settings)",
    "residual_reversion": "Residual reversion (credit_rv overlay settings)",
    "loans_vs_hyg": "BKLN + SRLN vs HYG, 20-day hold",
    "hy_hazard_edge": "HY hazard raw edge, 60-day hold",
    "ig_hazard_edge": "IG hazard raw edge, 20-day hold",
    "ig_carry": "IG carry + roll-down, 20-day hold",
    "ig_vs_hyg_pairs": "Every IG fund vs HYG (spread-ratio z), one book, 20-day hold",
    "nav_discount": "NAV discount at the T-1 close, ranked within bucket, 20-day hold",
    # added after the first search (2026-12-01): two existing strategies that were not in the first list
    "ig_hazard_edge_z": "IG hazard edge deviation z (curve gap against its own 120-day mean), 20-day hold",
    "residual_reversion_3f": "Residual reversion, the strategy's defaults (3 factors, 252-day PCA, 3PM update, "
                             "segment hedge basket)",
}


# ----------------------------------------------------------------------------- candidate builders
def candidate_factories(as_sleeves: bool = False):
    """(market, {name: factory}). With as_sleeves, every factory returns a CombinedBook sleeve: share-target
    strategies are wrapped in SharesSleeve, and the value core's own no-trade band is switched off (the combined
    book applies one band to the whole book)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "scripts" / "audit"))
    sys.path.insert(0, str(ROOT))
    from common import (  # noqa: E402  (loads the market, 40-ETF universe by default)
        CARRY_DAYS, H, carried_weights, credit, gs, groups, held, ig, p, per_gross, signals, stats, with_hedge,
    )
    from combined_portfolio import hy_raw_edge, ig_carry_rolldown, loans_vs_hyg, lookup, market  # noqa: E402
    from src.backtester import Backtester  # noqa: E402
    from src.config import BacktestConfig  # noqa: E402
    from src.strategies.combined import SharesSleeve  # noqa: E402
    from src.strategies.credit_core import CompositeStrategy, DurationDial, ValueCreditCore  # noqa: E402
    from src.strategies.residual_reversion import ResidualReversion  # noqa: E402
    from src.strategies.vol_managed import VolManagedCredit  # noqa: E402

    wrap = SharesSleeve if as_sleeves else (lambda s: s)
    band = dict(min_trade_usd=0.0, rebalance_band=0.0) if as_sleeves else {}

    def value_core(mode):
        core = ValueCreditCore(notional=10e6, vol_days=63, adv_days=63, tilt=1.0, min_spread_bp=50.0)
        return wrap(CompositeStrategy([core, DurationDial(core, mode=mode)], **band))

    def xs_book(sig, cols, grp=None, hold=20):
        cols = [c for c in cols if c in sig.columns]
        w0, first = carried_weights(sig, cols, grp)
        w = held(w0, hold)
        w.loc[w.index < first] = 0.0
        full = with_hedge(w, H)
        return full * (0.95 / full.abs().sum(axis=1).max())

    def ig_vs_hyg(hold=20):
        pos = {}
        for leg in [t for t in ig if t != "HYG"]:
            lr = np.log(gs[leg].where(gs[leg] > 0) / gs["HYG"].where(gs["HYG"] > 0))
            z = stats.trailing_z(lr, 120, 40).shift(1).ffill(limit=CARRY_DAYS).clip(-3, 3) / 3.0
            pos[leg] = z.fillna(0.0).rolling(hold, min_periods=1).mean()
        w = pd.DataFrame(pos)
        w["HYG"] = -w.sum(axis=1)
        full = with_hedge(w, H)
        return full * (0.95 / full.abs().sum(axis=1).max())

    fit_ig = signals.hazard_edge_fit(p, ig, 3.0, 3)
    sig_nav = signals.nav_discount_lagged(p)
    strategies = {
        "vol_managed": lambda: VolManagedCredit(),
        "value_core_hedged": lambda: value_core(0.0),
        "value_core_dial": lambda: value_core("dial"),
        "residual_reversion": lambda: wrap(ResidualReversion(
            pca_window=126, resid_window=60, n_factors=1, entry=1.25, exit_long=0.0, exit_short=0.0, use_3pm=False,
            hedge_tolerance=None, min_trade_usd=0.0, rebalance_band=0.0)),
        "loans_vs_hyg": lambda: lookup("loans20", loans_vs_hyg(20)),
        "hy_hazard_edge": lambda: lookup("hy60", hy_raw_edge(60)),
        "ig_hazard_edge": lambda: lookup("igedge20", xs_book(fit_ig.edges.shift(1), ig)),
        "ig_carry": lambda: lookup("igcarry20", ig_carry_rolldown(20)),
        "ig_vs_hyg_pairs": lambda: lookup("igvshyg20", ig_vs_hyg(20)),
        "nav_discount": lambda: lookup("nav20", xs_book(sig_nav, credit, groups)),
        "ig_hazard_edge_z": lambda: lookup("igedgez20", xs_book(signals.edge_deviation_z(fit_ig.edges), ig)),
        # defaults, except that as a sleeve its own no-trade band (which reads ctx.positions) is off
        "residual_reversion_3f": lambda: wrap(ResidualReversion(**band)),
    }
    return market, strategies


# ----------------------------------------------------------------------------- stage 1: candidate runs
def run_candidates(names: list[str] | None = None) -> None:
    """Run every candidate, or only `names`, adding them to the saved PnL files."""
    market, strategies = candidate_factories()  # puts the repo root on the import path
    from src.backtester import Backtester
    from src.config import BacktestConfig

    OUT.mkdir(parents=True, exist_ok=True)
    pnl, gmv = {}, {}
    if names and (OUT / "candidate_pnl.csv").exists():
        old_p = pd.read_csv(OUT / "candidate_pnl.csv", index_col=0, parse_dates=True)
        old_g = pd.read_csv(OUT / "candidate_gmv.csv", index_col=0, parse_dates=True)
        pnl = {c: old_p[c] for c in old_p if c not in names}
        gmv = {c: old_g[c] for c in old_g if c not in names}
    for name in names or list(strategies):
        make = strategies[name]
        d = Backtester(market, make(), BacktestConfig(), record_orders=False).run().daily
        pnl[name], gmv[name] = d["pnl"], d["gmv"]
        print(f"done {name}: Sharpe {math.sqrt(252) * d['pnl'].mean() / d['pnl'].std(ddof=1):.2f}, "
              f"avg gross ${d['gmv'].mean() / 1e6:.1f}MM, breaches {int(d['gmv_breach'].sum())}", flush=True)
    pd.DataFrame(pnl).to_csv(OUT / "candidate_pnl.csv")
    pd.DataFrame(gmv).to_csv(OUT / "candidate_gmv.csv")


# ----------------------------------------------------------------------------- stage 2: selection
def sharpe(x: pd.Series) -> float:
    x = x.dropna()
    s = x.std(ddof=1)
    return float(math.sqrt(252) * x.mean() / s) if s > 0 else float("nan")


def deflated_sharpe(r: pd.Series, trial_daily_sharpes: np.ndarray) -> float:
    """Bailey and Lopez de Prado (2014): probability that the true Sharpe exceeds the expected maximum Sharpe of
    N independent trials with zero skill, given the variance of the trials' Sharpes. Daily units throughout."""
    r = r.dropna()
    n_trials, T = len(trial_daily_sharpes), len(r)
    sr = r.mean() / r.std(ddof=1)
    gamma = 0.5772156649
    sd_trials = float(np.std(trial_daily_sharpes, ddof=1))
    sr0 = sd_trials * ((1 - gamma) * norm.ppf(1 - 1 / n_trials) + gamma * norm.ppf(1 - 1 / (n_trials * math.e)))
    skew, kurt = float(r.skew()), float(r.kurt()) + 3.0
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return float(norm.cdf((sr - sr0) * math.sqrt(T - 1) / denom))


def stats_row(pnl: pd.Series) -> dict:
    idx = pnl.index
    eq = CAP + pnl.cumsum()
    row = {"sharpe": sharpe(pnl / CAP), "excl_2020": sharpe(pnl[idx.year != 2020] / CAP)}
    for k, f in HALVES.items():
        row[k] = sharpe(pnl[f(idx)] / CAP)
    row["worse_half"] = min(row["2020_22"], row["2023_26"])
    row["max_dd_pct"] = 100 * float(((eq.cummax() - eq) / eq.cummax()).max())
    row["ann_pnl_k"] = 252 * pnl.mean() / 1e3
    row["years_negative"] = int((pnl.groupby(idx.year).sum() < 0).sum())
    return row


def select() -> None:
    P = pd.read_csv(OUT / "candidate_pnl.csv", index_col=0, parse_dates=True).fillna(0.0)
    names = list(P.columns)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 90)
    pd.set_option("display.float_format", "{:,.2f}".format)

    alone = pd.DataFrame({c: stats_row(P[c]) for c in names}).T
    print("Each candidate alone:\n", alone.to_string())
    active = P.where(P.ne(0).cumsum().gt(0))
    corr = active[P.index.year != 2020].corr()
    print("\nDaily PnL correlation, excluding 2020:\n", corr.round(2).to_string())

    combos = [c for k in (4, 5) for c in itertools.combinations(names, k)
              if not any(ex <= set(c) for ex in EXCLUSIVE)]
    rows, daily_sr = {}, []
    for c in combos:
        pnl = P[list(c)].mean(axis=1)
        rows[" + ".join(c)] = {"n": len(c), **stats_row(pnl)}
        daily_sr.append(pnl.mean() / pnl.std(ddof=1))
    res = pd.DataFrame(rows).T
    daily_sr = np.asarray(daily_sr)
    res["deflated_sharpe"] = [deflated_sharpe(P[k.split(" + ")].mean(axis=1), daily_sr) for k in res.index]
    res = res.sort_values("sharpe", ascending=False)
    print(f"\n{len(res)} portfolios scored ({(res.n == 4).sum()} of 4, {(res.n == 5).sum()} of 5).")
    cols = ["n", "sharpe", "excl_2020", "2020_22", "2023_26", "worse_half", "max_dd_pct", "ann_pnl_k",
            "years_negative", "deflated_sharpe"]
    print("\nTop 15 by full-sample Sharpe:\n", res[cols].head(15).to_string())
    print("\nTop 15 by the worse half's Sharpe:\n", res.sort_values("worse_half", ascending=False)[cols].head(15).to_string())

    # split-sample choice
    for pick, test in (("2020_22", "2023_26"), ("2023_26", "2020_22")):
        best = res.sort_values(pick, ascending=False).index[0]
        rank = int(res[test].rank(ascending=False)[best])
        print(f"\nChosen on {pick}: {best}\n  {pick} Sharpe {res.at[best, pick]:.2f}; {test} Sharpe {res.at[best, test]:.2f} "
              f"(rank {rank} of {len(res)} on {test}; median portfolio {res[test].median():.2f})")
    rho = res["2020_22"].corr(res["2023_26"], method="spearman")
    print(f"\nRank correlation of portfolio Sharpe between the two halves: {rho:.2f}")

    top = res.head(20).index
    freq = pd.Series({c: sum(c in k.split(" + ") for k in top) for c in names}).sort_values(ascending=False)
    print("\nHow often each candidate appears in the top 20 by full-sample Sharpe:", freq.to_dict())

    alone.to_csv(OUT / "candidates_alone.csv")
    corr.to_csv(OUT / "candidate_correlation_excl_2020.csv")
    res.to_csv(OUT / "portfolios.csv")
    print(f"\nWritten to {OUT}")


# ----------------------------------------------------------------------------- stage 3: chosen portfolios as one book
PORTFOLIOS = {
    "A: vol + dial + loans + HY edge + IG edge":
        ["vol_managed", "value_core_dial", "loans_vs_hyg", "hy_hazard_edge", "ig_hazard_edge"],
    "B: vol + dial + loans + HY edge + IG carry":
        ["vol_managed", "value_core_dial", "loans_vs_hyg", "hy_hazard_edge", "ig_carry"],
    "Reference: vol + loans + HY edge + IG carry (current book)":
        ["vol_managed", "loans_vs_hyg", "hy_hazard_edge", "ig_carry"],
    "C: vol + dial + residual reversion + HY edge + IG edge":
        ["vol_managed", "value_core_dial", "residual_reversion", "hy_hazard_edge", "ig_hazard_edge"],
}


def engine_portfolios(only: list[str] | None = None) -> None:
    """Each portfolio in PORTFOLIOS as ONE book (CombinedBook, equal shares, one 10% band): netting, the shared 3%
    volume cap, costs and the gross checks all apply. Compared with the paper value from `select`.
    `only`: labels' leading keys (e.g. ["C"]) to run just those; earlier results are kept in the output files."""
    market, factories = candidate_factories(as_sleeves=True)
    from src.backtester import Backtester
    from src.config import BacktestConfig
    from src.performance import PerformanceAnalyzer, bill_rate_from_market
    from src.strategies.combined import CombinedBook

    # paper Sharpe from `select`, shown for comparison when available (not needed to run a portfolio)
    paper = pd.read_csv(OUT / "portfolios.csv", index_col=0) if (OUT / "portfolios.csv").exists() else None
    OUT.mkdir(parents=True, exist_ok=True)
    config, bill = BacktestConfig(), bill_rate_from_market(market)
    rows, pnls = {}, {}
    todo = {k: v for k, v in PORTFOLIOS.items() if not only or k.split(":")[0] in only}
    if only and (OUT / "engine_portfolios.csv").exists():
        old = pd.read_csv(OUT / "engine_portfolios.csv", index_col=0)
        old_pnl = pd.read_csv(OUT / "engine_portfolios_daily_pnl.csv", index_col=0, parse_dates=True)
        rows = {k: old.loc[k].to_dict() for k in old.index if k not in todo}
        pnls = {k: old_pnl[k] for k in old_pnl if k not in todo}
    for label, names in todo.items():
        book = CombinedBook({n: (factories[n](), 1.0 / len(names)) for n in names})
        r = Backtester(market, book, config, record_orders=False).run()
        d = r.daily
        m = PerformanceAnalyzer(config).summary(r, None, bill)
        row = stats_row(d["pnl"])
        row.update({
            "paper_sharpe": paper.at[" + ".join(names), "sharpe"] if paper is not None else float("nan"),
            "sharpe_net_of_financing": m["sharpe_net_of_financing"],
            "max_dd_usd_k": m["max_drawdown_usd"] / 1e3,
            "avg_gmv_mm": d["gmv"].mean() / 1e6, "max_gmv_mm": d["gmv"].max() / 1e6,
            "gmv_breach_days": int(d["gmv_breach"].sum()), "total_costs_k": d["costs"].sum() / 1e3,
            "trading_days": m["trading_days"], "avg_net_exposure_mm": m["avg_net_exposure"] / 1e6,
        })
        rows[label], pnls[label] = row, d["pnl"]
        print(f"done: {label}", flush=True)
    table = pd.DataFrame(rows).T
    table.to_csv(OUT / "engine_portfolios.csv")
    pd.DataFrame(pnls).to_csv(OUT / "engine_portfolios_daily_pnl.csv")
    pnl = pd.DataFrame(pnls)
    by_year = (pnl.groupby(pnl.index.year).sum() / 1e3).round(0)
    with pd.option_context("display.width", 240, "display.max_columns", 30, "display.float_format", "{:,.2f}".format):
        print("\n", table.T.to_string())
        print("\nPnL by year ($k):\n", by_year.T.to_string())


# ----------------------------------------------------------------------------- stage 4: sizing of the chosen portfolio
CHOSEN = "C: vol + dial + residual reversion + HY edge + IG edge"
SIZES = (1.0, 1.25, 1.5, 1.75, 2.0)


def _run_size(scale: float) -> tuple[float, dict, pd.Series]:
    market, factories = candidate_factories(as_sleeves=True)
    from src.backtester import Backtester
    from src.config import BacktestConfig
    from src.performance import PerformanceAnalyzer, bill_rate_from_market
    from src.strategies.combined import CombinedBook

    names = PORTFOLIOS[CHOSEN]
    share = scale / len(names)
    book = CombinedBook({n: (factories[n](), share) for n in names}, max_total_share=scale)
    config = BacktestConfig()
    r = Backtester(market, book, config, record_orders=False, record_targets=True).run()
    d = r.daily
    m = PerformanceAnalyzer(config).summary(r, None, bill_rate_from_market(market))
    close = market.eod["close"]
    tgt = r.targets.reindex(columns=market.symbols).fillna(0.0)
    unfilled = ((r.positions - tgt).abs() * close).sum(axis=1) / (tgt.abs() * close).sum(axis=1).replace(0, np.nan)
    row = stats_row(d["pnl"])
    row.update({
        "sharpe_net_of_financing": m["sharpe_net_of_financing"], "max_dd_usd_k": m["max_drawdown_usd"] / 1e3,
        "avg_gmv_mm": d["gmv"].mean() / 1e6, "max_gmv_mm": d["gmv"].max() / 1e6,
        "days_at_gross_target": int((d["gmv"] >= 0.98 * config.gmv_target).sum()),
        "gmv_breach_days": int(d["gmv_breach"].sum()), "total_costs_k": d["costs"].sum() / 1e3,
        "unfilled_p90_pct": 100 * float(unfilled.quantile(0.9)), "unfilled_max_pct": 100 * float(unfilled.max()),
        "trading_days": m["trading_days"],
    })
    return scale, row, d["pnl"]


def size_portfolio() -> None:
    """The chosen portfolio at several sizes: every sleeve's share times `scale` (scale 1 = 1/5 each)."""
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=len(SIZES)) as pool:
        results = list(pool.map(_run_size, SIZES))
    table = pd.DataFrame({f"{s:g}x": row for s, row, _ in results}).T
    pnl = pd.DataFrame({f"{s:g}x": p for s, _, p in results})
    table.to_csv(OUT / "sizing_portfolio_c.csv")
    pnl.to_csv(OUT / "sizing_portfolio_c_daily_pnl.csv")
    with pd.option_context("display.width", 240, "display.max_columns", 30, "display.float_format", "{:,.2f}".format):
        print(f"{CHOSEN}, sized up:\n", table.T.to_string())
        print("\nPnL by year ($k):\n", (pnl.groupby(pnl.index.year).sum() / 1e3).round(0).T.to_string())


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "select"
    if stage == "run":
        run_candidates(sys.argv[2:] or None)  # e.g. `run ig_hazard_edge_z` runs only that candidate
    elif stage == "engine":
        engine_portfolios(sys.argv[2:] or None)  # e.g. `engine C` runs only portfolio C
    elif stage == "size":
        size_portfolio()
    else:
        select()
