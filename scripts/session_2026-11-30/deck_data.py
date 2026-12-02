"""Data behind the six slide diagrams. Run with the project's conda env:
    python deck_data.py <repo root> <output json>
"""
import json
import pathlib
import sys

REPO = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO / "scripts" / "audit"))
from common import *  # noqa: E402,F401,F403

D = {}


def clean(s):
    return [None if not np.isfinite(v) else round(float(v), 4) for v in s]


# 1. loans vs HYG: trailing-120d z of log(loan hazard / HYG hazard) for BKLN, as known at the decision
gap = hazard.log_hazard_gap(gs["BKLN"], gs["HYG"], RECOVERY[groups["BKLN"]], RECOVERY["HY"])
z = stats.trailing_z(gap, 120, 40).shift(1).ffill(limit=CARRY_DAYS).dropna()
D["loan_z"] = {"dates": [str(d.date()) for d in z.index], "z": clean(z), "ratio": clean((gs["BKLN"] / gs["HYG"]).reindex(z.index))}

# 2 and 5. IG curve on one date
fit_ig = signals.hazard_edge_fit(p, ig, 3.0, 3)
ok = fit_ig.edges[ig].notna().all(axis=1) & ttm[ig].notna().all(axis=1)
date = ok[ok].index[-1]
grid = np.linspace(1.0, 25.0, 121)
curve = hazard.ns_loadings(grid, fit_ig.lam, fit_ig.n_terms) @ fit_ig.theta.loc[date].to_numpy()
roll_ig = signals.rolldown_pct(fit_ig, ttm[ig], dur[ig], per_bp=True)
sig_carry = ((gs[ig] / 100 + roll_ig) / dur[ig])
w_carry, f_carry = carried_weights(sig_carry.shift(1), ig)
w_carry_d = per_gross((w_carry / dlag[ig]).fillna(0.0)).loc[f_carry:]
w_gap, f_gap = carried_weights(fit_ig.edges.shift(1), ig)
D["ig"] = {
    "date": str(date.date()), "tickers": ig, "ttm": clean(ttm.loc[date, ig]), "gspread": clean(gs.loc[date, ig]),
    "fitted": clean(fit_ig.fitted.loc[date, ig]), "edge": clean(fit_ig.edges.loc[date, ig]),
    "grid": clean(grid), "curve": clean(curve), "duration": clean(dur.loc[date, ig]),
    "carry_signal": clean(sig_carry.loc[date, ig]), "roll_pct": clean(roll_ig.loc[date, ig]),
    "carry_mean_w": clean(w_carry_d.mean()), "carry_share_long": clean((w_carry_d > 0).mean()),
    "gap_mean_w": clean(w_gap.loc[f_gap:].mean()), "gap_share_long": clean((w_gap.loc[f_gap:] > 0).mean()),
    "rmse": round(float(fit_ig.rmse.loc[date]), 2),
}

# 3. HY curve gap: average weight and share of days long
fit_hy = signals.hazard_edge_fit(p, hy, 1.0, 2)
w_hy, f_hy = carried_weights(fit_hy.edges.shift(1), hy)
w_hy = w_hy.loc[f_hy:]
D["hy"] = {"tickers": hy, "mean_w": clean(w_hy.mean()), "share_long": clean((w_hy > 0).mean()), "mean_edge": clean(fit_hy.edges[hy].mean())}

# 4. NAV basis in bp, with its trailing 60-day mean and sd (what the z-score is measured against)
basis = signals.nav_basis_bp(p.close, p.nav)
D["nav"] = {}
for t in ("HYG", "LQD", "JNK", "BKLN"):
    b = basis[t].dropna().iloc[-380:]
    m, s = b.rolling(60, min_periods=30).mean(), b.rolling(60, min_periods=30).std()
    D["nav"][t] = {"dates": [str(d.date()) for d in b.index], "basis": clean(b), "mean": clean(m), "sd": clean(s)}

pathlib.Path(sys.argv[2]).write_text(json.dumps(D), encoding="utf-8")
print("IG date", date.date(), "rmse", D["ig"]["rmse"])
print(pd.DataFrame({k: D["ig"][k] for k in ("ttm", "gspread", "fitted", "edge", "duration", "carry_signal", "carry_mean_w", "carry_share_long", "gap_mean_w", "gap_share_long")}, index=ig).round(3).to_string())
print(pd.DataFrame({k: D["hy"][k] for k in ("mean_w", "share_long", "mean_edge")}, index=hy).round(3).to_string())
print("loan z: n", len(z), "min", round(z.min(), 2), "max", round(z.max(), 2), "share > 0", round((z > 0).mean(), 2))
for t, v in D["nav"].items():
    b = pd.Series(v["basis"])
    print("nav", t, "n", len(b), "mean bp", round(b.mean(), 1), "sd", round(b.std(), 1), "min", round(b.min(), 1), "max", round(b.max(), 1))
