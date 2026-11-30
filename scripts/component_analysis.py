"""Component analysis behind section 3 of docs/combined_portfolio.md.

    python scripts/component_analysis.py

Runs each book on its own through the engine (unmanaged base book, component 1, components 2-4), then
  1. daily PnL correlations: full sample, excluding 2020, on the base book's worst 5% of days, and weekly;
  2. paper combinations of the books' daily PnL, equal dollars against equal risk;
  3. volatility timing applied to each book's own daily PnL (does it help components 2-4?).

Paper calculations work on daily PnL and ignore netting of shared legs and the shared volume cap; the engine
result for the combined book is in scripts/combined_portfolio.py. Sharpe = project formula on PnL / $10MM, every
day included. Writes results/combined/components/*.csv.

Volatility timing on a PnL series: scaled_pnl_t = m_{t-1} x pnl_t, where m_{t-1}, decided at 3:45PM on t-1, uses
the book's own PnL through t-2: sigma = EWMA std (half-life 20), reference = expanding median of sigma (>= 20
values), m = reference / sigma, capped so scaled gross <= $57MM ("both ways") or at 1 ("de-risk only"). Resizing
is charged 0.5bp per $ of gross resized.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "audit"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from combined_portfolio import hy_raw_edge, ig_carry_rolldown, loans_vs_hyg, lookup, market  # noqa: E402
from src.backtester import Backtester  # noqa: E402
from src.config import BacktestConfig  # noqa: E402
from src.performance import max_drawdown, sharpe_ratio  # noqa: E402
from src.strategies.hedged_credit import HedgedCreditBase  # noqa: E402
from src.strategies.vol_managed import VolManagedCredit  # noqa: E402

OUT = ROOT / "results" / "combined" / "components"
CAP, GMV_TARGET, RESIZE_COST = 1e7, 57e6, 0.5e-4
COMPONENTS = ["vol_managed", "loans_vs_hyg_20d", "hy_raw_edge_60d", "ig_carry_rolldown_20d"]


def run_books() -> dict[str, pd.DataFrame]:
    books = {
        "credit_base": HedgedCreditBase(),
        "vol_managed": VolManagedCredit(),
        "loans_vs_hyg_20d": lookup("loans20", loans_vs_hyg(20)),
        "hy_raw_edge_60d": lookup("hy60", hy_raw_edge(60)),
        "ig_carry_rolldown_20d": lookup("ig20", ig_carry_rolldown(20)),
    }
    daily = {}
    for name, strategy in books.items():
        daily[name] = Backtester(market, strategy, BacktestConfig(), record_orders=False).run().daily
        print("done", name, flush=True)
    return daily


def period_stats(pnl: pd.Series) -> dict:
    s, idx = pnl.fillna(0.0), pnl.index
    return {
        "sharpe": sharpe_ratio(s / CAP), "excl_2020": sharpe_ratio(s[idx.year != 2020] / CAP),
        "2020_22": sharpe_ratio(s[idx.year <= 2022] / CAP), "2023_26": sharpe_ratio(s[idx.year >= 2023] / CAP),
        "max_dd_pct": 100 * max_drawdown(s, CAP)[1],
        "mar_2020_pnl_k": s[(idx >= "2020-03-01") & (idx < "2020-04-01")].sum() / 1e3,
        "ann_pnl_k": 252 * s.mean() / 1e3,
    }


def vol_timed(d: pd.DataFrame, mode: str, halflife: float = 20, ref_min: int = 20) -> tuple[pd.Series, pd.Series]:
    active = d["gmv"].shift(1) > 0
    pnl = d["pnl"].where(active)
    sigma = pnl.ewm(halflife=halflife, min_periods=10).std()
    ref = sigma.expanding(min_periods=ref_min).median()
    m = (ref / sigma).where(sigma > 0)  # indexed by the last PnL date it uses
    cap = GMV_TARGET / d["gmv"].where(d["gmv"] > 0)
    m = np.minimum(m, cap if mode == "both" else 1.0).fillna(1.0)
    m_used = m.shift(2).fillna(1.0)  # pnl_t is scaled by m decided at t-1, which uses PnL through t-2
    extra = (m_used.diff().abs() * d["gmv"].shift(1)).fillna(0.0) * RESIZE_COST
    return d["pnl"] * m_used - extra, m_used


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    daily = run_books()
    P = pd.DataFrame({k: v["pnl"] for k, v in daily.items()})
    P.to_csv(OUT / "book_daily_pnl.csv")
    idx = P.index
    Pa = P.where(P.ne(0).cumsum().gt(0))  # each book from its first non-zero PnL day
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", "{:,.2f}".format)

    # 1. correlations
    worst = P["credit_base"].nsmallest(int(0.05 * len(P))).index
    corr = {
        "full_sample": Pa.corr(), "excl_2020": Pa[idx.year != 2020].corr(),
        "base_book_worst_5pct_days": Pa.loc[worst].corr(), "weekly": Pa.resample("W").sum(min_count=1).corr(),
    }
    for label, c in corr.items():
        print(f"\nDaily PnL correlation, {label}:\n", c.round(2).to_string())
        c.to_csv(OUT / f"correlation_{label}.csv")

    # 2. paper combinations
    def equal_risk(cols):
        vol = Pa[cols].rolling(60, min_periods=20).std().shift(2)  # known at the decision for day t
        w = (1 / vol).where(vol > 0)
        return (w.div(w.sum(axis=1), axis=0) * P[cols]).sum(axis=1, min_count=1)

    rows = {f"alone: {c}": period_stats(P[c]) for c in P}
    for label, cols in {"components 1-4": COMPONENTS, "components 2-4": COMPONENTS[1:]}.items():
        rows[f"equal dollars: {label}"] = period_stats(P[cols].mean(axis=1))
        rows[f"equal risk: {label}"] = period_stats(equal_risk(cols))
    combos = pd.DataFrame(rows).T
    print("\nPaper combinations:\n", combos.to_string())
    combos.to_csv(OUT / "paper_combinations.csv")

    # 3. volatility timing on each book's own PnL
    rows = {}
    for name in ["credit_base"] + COMPONENTS[1:]:
        d = daily[name]
        rows[(name, "as is")] = period_stats(d["pnl"])
        for mode, label in (("both", "vol timed, both ways"), ("derisk", "vol timed, de-risk only")):
            pnl, m = vol_timed(d, mode)
            rows[(name, label)] = {**period_stats(pnl), "avg_multiplier": float(m.mean())}
    timed = pd.DataFrame(rows).T
    print("\nVolatility timing on each book's PnL (credit_base row: check against the engine result before seeding, "
          "0.62):\n", timed.to_string())
    timed.to_csv(OUT / "vol_timing_on_components.csv")
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
