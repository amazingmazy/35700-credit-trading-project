"""Evidence for defending the in-sample optimisation on the 40-ETF universe (reports/optimization_defense.md).

Reads results/opt_screened (stage 1 core grid, stage 2 overlay grid) and results/universe40 (confirmed final run).
Prints: the search space, marginal effect of every parameter, the neighbourhood of the chosen point, sub-period
rank stability, blend-weight sensitivity, and the Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).

    python reports/defend_optimization.py
"""
from __future__ import annotations

import math
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.performance import sharpe_ratio  # noqa: E402

OPT = ROOT / "results" / "opt_screened"
FINAL = ROOT / "results" / "universe40" / "insample40_s0.5.pkl"
C0 = 1e7
CHOSEN_CORE = "core_f0.25_vd63_t1.0_s50"
CHOSEN_OV = "ov_pw126_k1_e1.75"
SPLIT = "2023-01-01"


def daily(name: str) -> pd.Series:
    with open(OPT / f"{name}.pkl", "rb") as f:
        return pickle.load(f)["daily"]["pnl"]


def sr(p: pd.Series) -> float:
    return sharpe_ratio(p / C0)


def parse(name: str) -> dict:
    if name.startswith("core_"):
        m = re.match(r"core_f([\d.]+)_vd(\d+)_t([\d.]+)_s(\d+)", name)
        return {"DV01 kept (f)": float(m[1]), "window (days)": int(m[2]), "value tilt": float(m[3]),
                "spread floor (bp)": int(m[4])}
    m = re.match(r"ov_pw(\d+)_k(\d+)_(e[\d.]+|AL3pm)", name)
    return {"PCA window": int(m[1]), "factors": int(m[2]),
            "entry / exit rule": m[3].replace("e", "entry ") + (", exit at mean" if m[3].startswith("e") else "")
            .replace("AL3pm", "entry 1.25, A&L exit, 3PM update")}


def main():
    names = sorted(p.stem for p in OPT.glob("*.pkl") if p.stem.startswith(("core_", "ov_")))
    P = {n: daily(n) for n in names}
    rows = []
    for n, p in P.items():
        rows.append({"name": n, "kind": "core" if n.startswith("core") else "overlay", **parse(n),
                     "Sharpe": sr(p), "Sharpe 2020-22": sr(p[p.index < SPLIT]), "Sharpe 2023-26": sr(p[p.index >= SPLIT]),
                     "Sharpe ex-2020": sr(p[p.index.year != 2020])})
    R = pd.DataFrame(rows).set_index("name")
    out = []

    for kind, params in (("core", ["DV01 kept (f)", "window (days)", "value tilt", "spread floor (bp)"]),
                         ("overlay", ["PCA window", "factors", "entry / exit rule"])):
        sub = R[R["kind"] == kind]
        out.append(f"\n=== {kind}: {len(sub)} configurations; Sharpe range {sub['Sharpe'].min():.2f} .. {sub['Sharpe'].max():.2f}")
        for prm in params:
            g = sub.groupby(prm)[["Sharpe", "Sharpe ex-2020"]].agg(["mean", "max"]).round(2)
            out.append(f"\n-- {prm}\n{g.to_string()}")
        # sub-period rank stability
        r1, r2 = sub["Sharpe 2020-22"].rank(ascending=False), sub["Sharpe 2023-26"].rank(ascending=False)
        chosen = CHOSEN_CORE if kind == "core" else CHOSEN_OV
        out.append(f"\nrank correlation of configs, 2020-22 vs 2023-26: {r1.corr(r2, method='spearman'):.2f}; "
                   f"chosen config rank {int(r1[chosen])}/{len(sub)} in 2020-22, {int(r2[chosen])}/{len(sub)} in 2023-26")
        top = sub.sort_values("Sharpe", ascending=False).head(8)
        out.append(top[params + ["Sharpe", "Sharpe 2020-22", "Sharpe 2023-26", "Sharpe ex-2020"]].round(2).to_string())

    # neighbourhood of the chosen core: change one parameter at a time
    base = parse(CHOSEN_CORE)
    core = R[R["kind"] == "core"]
    nb = []
    for prm in base:
        others = [k for k in base if k != prm]
        m = core
        for k in others:
            m = m[m[k] == base[k]]
        for v, s in m.set_index(prm)["Sharpe"].items():
            nb.append({"parameter changed": prm, "value": v, "Sharpe": round(s, 2), "chosen": v == base[prm]})
    out.append("\n=== chosen core, one parameter changed at a time\n" + pd.DataFrame(nb).to_string(index=False))

    # blend weight sensitivity (paper) and the confirmed engine run
    a, b = P[CHOSEN_CORE], P[CHOSEN_OV].reindex(P[CHOSEN_CORE].index).fillna(0.0)
    ws = [0, 0.5, 1, 1.5, 2, 2.5, 3, 4]
    out.append("\n=== overlay weight w in core + w x overlay (paper blend)\n" +
               pd.Series({w: round(sr(a + w * b), 3) for w in ws}, name="Sharpe").to_string())
    with open(FINAL, "rb") as f:
        fin = pickle.load(f)["daily"]["pnl"]
    out.append(f"\nconfirmed engine run (scale 0.5): Sharpe {sr(fin):.3f}, 2020-22 {sr(fin[fin.index < SPLIT]):.2f}, "
               f"2023-26 {sr(fin[fin.index >= SPLIT]):.2f}, ex-2020 {sr(fin[fin.index.year != 2020]):.2f}")

    # Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014), in daily units
    T = len(fin)
    r = fin / C0
    sr_d = r.mean() / r.std(ddof=1)
    trial_sr_d = np.array([P[n].mean() / P[n].std(ddof=1) for n in names if P[n].std() > 0])
    var_sr = trial_sr_d.var(ddof=1)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    emc = 0.5772156649
    out.append("\n=== Deflated Sharpe Ratio of the final strategy")
    for n_trials in (70, 100, 200):
        sr0 = math.sqrt(var_sr) * ((1 - emc) * norm.ppf(1 - 1 / n_trials) + emc * norm.ppf(1 - 1 / (n_trials * math.e)))
        z = (sr_d - sr0) * math.sqrt(T - 1) / math.sqrt(1 - g3 * sr_d + (g4 - 1) / 4 * sr_d ** 2)
        out.append(f"N = {n_trials:3d} trials: hurdle Sharpe {sr0 * math.sqrt(252):.2f} (annualised), "
                   f"DSR = P(true Sharpe > 0 after selection) = {norm.cdf(z):.3f}")
    psr = norm.cdf(sr_d * math.sqrt(T - 1) / math.sqrt(1 - g3 * sr_d + (g4 - 1) / 4 * sr_d ** 2))
    out.append(f"(no selection correction, PSR vs 0: {psr:.4f}; daily skew {g3:.2f}, kurtosis {g4:.1f}; "
               f"cross-trial sd of annualised Sharpe {math.sqrt(var_sr) * math.sqrt(252):.2f})")
    # same for ex-2020
    rx = r[r.index.year != 2020]
    sx = rx.mean() / rx.std(ddof=1)
    sr0 = math.sqrt(var_sr) * ((1 - emc) * norm.ppf(1 - 1 / 70) + emc * norm.ppf(1 - 1 / (70 * math.e)))
    zx = (sx - sr0) * math.sqrt(len(rx) - 1) / math.sqrt(1 - skew(rx) * sx + (kurtosis(rx, fisher=False) - 1) / 4 * sx ** 2)
    out.append(f"ex-2020 only, N = 70: Sharpe {sx * math.sqrt(252):.2f}, DSR = {norm.cdf(zx):.3f}")
    text = "\n".join(out)
    (ROOT / "results" / "opt_screened_defense.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
