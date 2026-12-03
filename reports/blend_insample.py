"""Stage 3 of the in-sample optimisation: rank stage-1/2 runs, then blend core + overlay daily PnL.

Sharpe = project definition (all 1,699 days, rf = 0, ddof 1, sqrt(252)).
For each (core, overlay) pair the overlay weight w maximises Sharpe(core + w x overlay), using the
two-asset tangency solution. The best blends are then re-run end to end (optimize_insample.py confirm).
"""
from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.performance import max_drawdown, sharpe_ratio  # noqa: E402

OPT = ROOT / "results" / ("opt_screened" if "--screened" in sys.argv else "opt")
C0 = 10e6


def load_all() -> dict[str, dict]:
    return {p.stem: pickle.load(open(p, "rb")) for p in sorted(OPT.glob("*.pkl"))}


def summary(runs: dict[str, dict]) -> pd.DataFrame:
    rows = {}
    for n, r in runs.items():
        d = r["daily"]
        dd_usd, dd_pct = max_drawdown(d["pnl"], C0)
        rows[n] = {"kind": r["kind"], "sharpe": sharpe_ratio(d["pnl"] / C0), "pnl $K": d["pnl"].sum() / 1e3,
                   "ann vol": math.sqrt(252) * (d["pnl"] / C0).std(), "max DD %": dd_pct,
                   "first trade": d.index[d["traded_shares"] > 0][0].date() if (d["traded_shares"] > 0).any() else None,
                   "avg GMV $MM": d["gmv"].mean() / 1e6, "max GMV $MM": d["gmv"].max() / 1e6}
    return pd.DataFrame(rows).T.sort_values("sharpe", ascending=False)


def best_weight(a: pd.Series, b: pd.Series) -> tuple[float, float, float]:
    """Overlay weight w >= 0 maximising Sharpe(a + w b); returns (w, sharpe, corr)."""
    X = np.column_stack([a.to_numpy(), b.to_numpy()])
    mu, S = X.mean(0), np.cov(X.T)
    z = np.linalg.solve(S, mu)
    w = max(z[1] / z[0], 0.0) if z[0] > 0 else 0.0
    return w, sharpe_ratio((a + w * b) / C0), float(np.corrcoef(X.T)[0, 1])


def main(top: int = 6):
    runs = load_all()
    S = summary(runs)
    pd.set_option("display.width", 250)
    for kind in ("core", "overlay", "combo"):
        sub = S[S["kind"] == kind]
        if len(sub):
            print(f"\n=== {kind}: top {top} of {len(sub)} by Sharpe ===")
            print(sub.head(top).round(3).to_string())
    cores = S[S["kind"] == "core"].head(top).index
    ovs = S[S["kind"] == "overlay"].head(top).index
    rows = []
    for c in cores:
        a = runs[c]["daily"]["pnl"]
        for o in ovs:
            b = runs[o]["daily"]["pnl"].reindex(a.index).fillna(0.0)
            w, sr, rho = best_weight(a, b)
            rows.append({"core": c, "overlay": o, "w_overlay": w, "blend sharpe": sr, "corr": rho,
                         "core sharpe": S.loc[c, "sharpe"], "overlay sharpe": S.loc[o, "sharpe"]})
    B = pd.DataFrame(rows).sort_values("blend sharpe", ascending=False)
    print(f"\n=== best blends (approximate: additive PnL, before gross/volume interaction) ===")
    print(B.head(10).round(3).to_string(index=False))
    return S, B


if __name__ == "__main__":
    main()
