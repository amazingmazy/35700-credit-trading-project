"""Regenerate and check the trading universe (docs/universe.md).

    python scripts/universe_report.py

Prints the funnel (213 -> 46 -> 40), the tradable ETFs by bucket, every ETF excluded by the screen with the
metric that failed, and the sensitivity of the count to each threshold. Writes results/universe/screen.csv
(per-ETF metrics; not committed, since it holds statistics of the supplied data). The four course parquet
files must be in data/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data_quality as dq  # noqa: E402
from src.data_loader import DataLoader  # noqa: E402
from src.research.universe import bucket_of  # noqa: E402

OUT = ROOT / "results" / "universe"


def main() -> pd.DataFrame:
    market = DataLoader(ROOT / "data").load(universe_rule="screened")
    q = market.quality
    s = q.screen.copy()
    tick = market.tickers()
    s.insert(0, "ticker", tick.reindex(s.index))
    s.insert(1, "bucket", bucket_of(s["ticker"]).to_numpy())

    print(f"Symbology ETFs                          : {len(s)}")
    print(f"Complete corporate-action records (46)  : {int(s['complete_corp_actions'].sum())}")
    print(f"Tradable after the full screen (40)     : {int(s['tradable'].sum())}")
    print("\nExcluded by first failed check:")
    print(s["excluded_by"].replace("", "tradable").value_counts().to_string())

    t = s[s["tradable"].astype(bool)]
    print("\nTradable ETFs by bucket:")
    for b, g in t.groupby("bucket"):
        print(f"  {b:10s} ({len(g):2d}): {', '.join(sorted(g['ticker']))}")

    dropped = s[s["complete_corp_actions"].astype(bool) & ~s["tradable"].astype(bool)]
    cols = ["ticker", "excluded_by", "median_dollar_volume", "cov_close", "cov_3pm", "cov_yield", "cov_duration", "cov_dv01"]
    print("\nComplete corporate-action records but excluded by the screen:")
    print(dropped[cols].assign(median_dollar_volume=lambda x: x["median_dollar_volume"].astype(float) / 1e6)
          .rename(columns={"median_dollar_volume": "median_$vol_MM"}).round(3).to_string(index=False))

    # Sensitivity: number tradable if one threshold moves, the others fixed.
    base = s[s["complete_corp_actions"].astype(bool) & s["data_to_end"].astype(bool)]
    vol = base["median_dollar_volume"].astype(float)
    price = base[["cov_close", "cov_volume", "cov_3pm"]].astype(float).min(axis=1)
    ana = base[["cov_yield", "cov_duration", "cov_dv01"]].astype(float).min(axis=1)
    rows = []
    for name, grid, metric in (("min $ volume ($MM)", (1, 2.5, 5, 10, 20), vol / 1e6),
                               ("min price coverage", (0.95, 0.98, 0.99, 0.995), price),
                               ("min analytics coverage", (0.75, 0.90, 0.95, 0.98, 0.99), ana)):
        for v in grid:
            ok = (vol >= dq.MIN_DOLLAR_VOLUME) & (price >= dq.MIN_PRICE_COVERAGE) & (ana >= dq.MIN_ANALYTICS_COVERAGE)
            if name.startswith("min $"):
                ok = (vol >= v * 1e6) & (price >= dq.MIN_PRICE_COVERAGE) & (ana >= dq.MIN_ANALYTICS_COVERAGE)
            elif name.startswith("min price"):
                ok = (vol >= dq.MIN_DOLLAR_VOLUME) & (price >= v) & (ana >= dq.MIN_ANALYTICS_COVERAGE)
            else:
                ok = (vol >= dq.MIN_DOLLAR_VOLUME) & (price >= dq.MIN_PRICE_COVERAGE) & (ana >= v)
            rows.append({"threshold": name, "value": v, "n_tradable": int(ok.sum())})
    print("\nSensitivity (one threshold varied, others at their defaults):")
    print(pd.DataFrame(rows).to_string(index=False))

    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "screen.csv")
    print(f"\nPer-ETF table written to {OUT / 'screen.csv'}")
    return s


if __name__ == "__main__":
    main()
