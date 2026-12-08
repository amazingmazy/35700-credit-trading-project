"""Slide 2 diagram, hazard-rate version: market spreads against the hazard model on one day.

    python hazard_curve_chart.py <repo root> <IG|HY> <lambda> <output dir> [recovery]

Same arguments as hazard_curve_fit.py (it is imported for the pricing functions). Style and size follow
scripts/session_2026-11-30/build_deck.py, figure 2, so the picture drops into the same placeholder.

What is drawn, for the last date on which every fund has a fit:
  * black line   : model spread, at each maturity, of a bond with the funds' median coupon priced on the fitted
                   hazard curve (model yield minus the Treasury yield at that maturity);
  * dots         : each fund's market g-spread, blue if it is cheap to the model (buy), red if rich (sell);
  * vertical bar : from the fund's market spread to ITS OWN model spread, i.e. the model yield of a bond with the
                   fund's coupon and maturity minus the Treasury yield. Its length is the traded gap.
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import hazard_curve_fit as hf  # noqa: E402  (reads the same argv; loads the market through scripts/audit/common.py)
from hazard_curve_fit import *  # noqa: E402,F401,F403

OUTDIR = pathlib.Path(sys.argv[4])
BUY, SELL, INK, MUTED = "#2F7FB5", "#A4343A", "#1A1A1A", "#595959"
FS, W, H = 14, 5.38, 4.43
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans"], "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})

tickers = ig if hf.BUCKET == "IG" else hy
lam, rec = hf.LAM, hf.REC
edges, theta, rmse = hf.fit_panel(tickers, lam)
ok = edges.notna().all(axis=1)
date = ok[ok].index[-1]
th = theta.loc[date].to_numpy(dtype=float)
c = (p.a("avgcpn").loc[date, tickers] / 100).to_numpy(dtype=float)
y = (ylds.loc[date, tickers] / 100).to_numpy(dtype=float)
T = ttm.loc[date, tickers].to_numpy(dtype=float)
s = gs.loc[date, tickers].to_numpy(dtype=float)
rf_pt = y - s / 1e4
order = np.argsort(T)
xk, yk = np.r_[0.25, T[order]], np.r_[bill[date], rf_pt[order]]
keep = np.r_[True, np.diff(xk) > 1e-9]
_x, _y = xk[keep], yk[keep]
_slope = (_y[-1] - _y[-4]) / (_x[-1] - _x[-4])  # beyond the longest fund the Treasury curve continues at its last slope (display only)


def rf_at(t):
    t = np.asarray(t, dtype=float)
    return np.interp(t, _x, _y) + np.where(t > _x[-1], (t - _x[-1]) * _slope, 0.0)




def price(coupon, maturity, th_, yld=None):
    """Model price (yld None) or price at a flat yield, for one bond."""
    t, cf, valid = hf.cash_flows(np.array([maturity]), np.array([coupon]))
    if yld is not None:
        return float(np.where(valid, cf * (1 + yld / 2) ** (-2 * t), 0.0).sum())
    df = (1 + rf_at(t) / 2) ** (-2 * t)
    return float(hf.model_price(th_, lam, t, cf, valid, df, rec)[0])


# each fund: model yield of ITS bond, as a spread over the Treasury yield at its maturity
model_spread = np.array([(brentq(lambda q: price(c[j], T[j], th, q) - price(c[j], T[j], th), 1e-4, 0.5) - rf_pt[j]) * 1e4 for j in range(len(tickers))])
gap = s - model_spread                                    # bp, positive = market spread wider than the model = cheap
# model curve: the model spread of a bond carrying the funds' median coupon, at each maturity. A fund's own model
# spread differs from this line only through its own coupon (lecture 5: the loss on default depends on the price).
c_med = float(np.median(c))
grid = np.arange(1.0, 25.01, 0.5)  # whole coupon periods only: with a short first period the price here has no accrued
par = np.array([(brentq(lambda q: price(c_med, m, th, q) - price(c_med, m, th), 1e-4, 0.5) - rf_at(m)) * 1e4 for m in grid])

tab = pd.DataFrame({"avgttm": T, "coupon_pct": 100 * c, "market_spread": s, "model_spread": model_spread, "gap_bp": gap,
                    "edge_per_dv01_bp": edges.loc[date, tickers].to_numpy(), "curve_at_T": np.interp(T, grid, par)}, index=tickers).sort_values("avgttm")
print("date", date.date(), "lambda", lam, "recovery", rec, "fit error bp %.2f" % rmse.loc[date], "theta bp", np.round(th * 1e4, 1).tolist())
print(tab.round(2).to_string())
print("median coupon used for the line: %.2f%%" % (100 * c_med))
print("average hazard, bp, at 1/3/5/10/25y:", np.round(1e4 * hf.avg_hazard(np.array([1, 3, 5, 10, 25.0]), th, lam), 0).tolist())

day = pd.Timestamp(date).strftime("%d %b %Y").lstrip("0")
fig, ax = plt.subplots(figsize=(W, H), dpi=220)
fig.subplots_adjust(left=0.17, right=0.97, top=0.96, bottom=0.17)
ax.plot(grid, par, color=INK, lw=2, zorder=2)
for xi, yi, mi, gi in zip(T, s, model_spread, gap):
    ax.plot([xi, xi], [mi, yi], color=BUY if gi > 0 else SELL, lw=2, zorder=1)
ax.scatter(T, s, s=80, c=[BUY if v > 0 else SELL for v in gap], edgecolor="white", linewidth=1.5, zorder=3)
LABELS = (("SPIB", -0.7, "right"), ("SCHJ", 0.7, "left"), ("SCHI", 0.7, "left")) if hf.BUCKET == "IG" else ()
for name, dx, ha in LABELS:
    if name not in tickers:  # SCHJ is not in the 40-fund universe
        continue
    i = tickers.index(name)
    ax.text(T[i] + dx, s[i], name, ha=ha, va="center", color=INK)
if hf.BUCKET == "IG":
    ax.set_xlim(0, 25); ax.set_ylim(20, 125); ax.set_xticks([0, 5, 10, 15, 20, 25]); ax.set_yticks([25, 50, 75, 100, 125])
ax.set_xlabel("Maturity (years)")
ax.set_ylabel("Spread (bp)")
t = ["Cheap to model: buy", "Rich to model: sell", "Hazard-model curve"]
ax.legend([Line2D([], [], marker="o", ls="", color=BUY, ms=9), Line2D([], [], marker="o", ls="", color=SELL, ms=9), Line2D([], [], color=INK, lw=2)],
          t, loc="lower right", title=day, title_fontsize=FS, alignment="left", handletextpad=0.5, labelspacing=0.35, borderaxespad=0.2)
OUTDIR.mkdir(parents=True, exist_ok=True)
out = OUTDIR / f"fig2_hazard_{hf.BUCKET}_lam{lam:g}.png"
fig.savefig(out, dpi=220)
tab.to_csv(OUTDIR / f"fig2_hazard_{hf.BUCKET}_lam{lam:g}_data.csv")
print("written", out)
