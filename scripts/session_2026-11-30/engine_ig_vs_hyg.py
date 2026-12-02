"""The loans-vs-HYG pair rule applied to each investment-grade fund against HYG (not run before 2026-11-30).

Signal for a fund: trailing 120-day z-score of log(fund g-spread / HYG g-spread), lagged one day, carried forward up
to 10 days, clipped at +/-3 and divided by 3. Position: that amount in the fund, the opposite in HYG, both with the
duration-matched Treasury hedge. (For BKLN this equals the audit scripts' pair_position: recovery rates cancel.)

Usage: python engine_ig_vs_hyg.py <repo root> <output dir>
"""
import math
import pathlib
import sys

REPO, S = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2])
sys.path.insert(0, str(REPO / "scripts" / "audit"))
from common import *  # noqa: E402,F401,F403


def ratio_position(leg):
    lr = np.log(gs[leg].where(gs[leg] > 0) / gs["HYG"].where(gs["HYG"] > 0))
    return stats.trailing_z(lr, 120, 40).shift(1).ffill(limit=CARRY_DAYS).clip(-3, 3) / 3.0


chk = (ratio_position("BKLN") - pair_position("BKLN")).abs().max()
print("BKLN: largest difference between the spread-ratio position and the hazard-ratio position:", float(chk))

# what the ratio looks like for each kind of fund
desc = {}
for leg in ["BKLN", "SRLN"] + [t for t in hy if t != "HYG"] + ig:
    lr = np.log(gs[leg].where(gs[leg] > 0) / gs["HYG"]).dropna()
    phi = lr.autocorr(1)
    dev = lr - lr.rolling(120, min_periods=40).mean()
    desc[leg] = {"group": groups[leg], "median_ratio": float(np.exp(lr.median())), "sd_log_ratio": float(lr.std()),
                 "sd_dev_from_120d_mean": float(dev.std()), "half_life_days_of_dev": float(-math.log(2) / math.log(dev.dropna().autocorr(1))),
                 "corr_spread_chg_1d": float(gs[leg].diff().corr(gs["HYG"].diff())), "corr_spread_chg_20d": float(gs[leg].diff(20).corr(gs["HYG"].diff(20))),
                 "duration": float(dur[leg].median()), "cap_mm": float(cap_mm[leg])}
desc = pd.DataFrame(desc).T
desc.to_csv(S / "ratio_to_hyg_description.csv")
print(desc.to_string(float_format=lambda v: f"{v:.2f}"))

rows, pnls = {}, {}
for leg in ig:
    pos = ratio_position(leg)
    first = pos.dropna().index.min()
    pos = pos.fillna(0.0)
    for h in (1, 5, 20, 60):
        w = pd.DataFrame({leg: pos.rolling(h, min_periods=1).mean() if h > 1 else pos})
        w["HYG"] = -w[leg]
        full = with_hedge(w, H)
        m, _, res = run_engine("x", full, 0.95 / full.abs().sum(axis=1).max())
        d = res.daily
        r = d["pnl"] / 1e7
        gross_pnl = d["pnl"] + d["costs"]
        rows[(leg, h)] = {"statement": m["sharpe_project"], "before_costs": stats.sharpe(gross_pnl / 1e7), "net_fin": m["sharpe_net_fin"],
                          "t": m["sharpe_project"] * math.sqrt(len(d) / 252), "ex2020": stats.sharpe(r[d.index.year > 2020]),
                          "pnl_k": m["ann_pnl_k"], "costs_k": m["ann_costs_k"], "avg_gmv": m["avg_gmv_mm"], "maxdd_pct": m["maxdd_pct"],
                          "p90_unfilled": m["p90_unfilled"], "breach": m["breach_days"]}
        pnls[f"{leg} vs HYG | {h}d"] = d["pnl"]
        print("done:", leg, h, flush=True)
out = pd.DataFrame(rows).T
out.index.names = ["fund", "hold_d"]
out.to_csv(S / "engine_ig_vs_hyg.csv")
pd.DataFrame(pnls).to_csv(S / "engine_ig_vs_hyg_pnl.csv")
print(out.round(2).to_string())
print("\nStatement's Sharpe by hold")
print(out["statement"].unstack().round(2).to_string())
print("\nBefore costs, by hold")
print(out["before_costs"].unstack().round(2).to_string())
