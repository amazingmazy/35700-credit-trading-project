"""Hazard-rate version of the IG (or HY) curve gap: fit a Nelson-Siegel hazard curve through synthetic bonds.

The deck's curve gap fits g-spread against maturity directly. Lecture 5 points out that this ignores the coupon:
with the same hazard rate and recovery, a premium bond loses more on default than a discount bond, so their
spreads differ. This script follows the lecture 4/5 calibration instead:

  1. One synthetic bond per fund: coupon = avgcpn (semi-annual), maturity = avgttm, price = the price its yield
     implies. Cash flows at T, T - 0.5, ... (no accrued; the same cash flows are used for market and model price).
  2. Discount curve: Treasury yield at each maturity = fund yield - g-spread (the data's own definition of the
     g-spread), linearly interpolated in maturity across the funds, anchored at the T-bill rate at 0.25y. Used as
     a zero curve with semi-annual compounding (approximation: these are par-type yields).
  3. Hazard curve: Nelson-Siegel AVERAGE hazard H(t) = th1 + th2 f1(t/lam) + th3 (f1(t/lam) - exp(-t/lam)),
     survival probability SP(t) = exp(-t H(t))  (lecture 5).
  4. Model price (lecture 4, bond pricing in the hazard rate model, recovery of face R):
         P = sum_i CF_i DF(t_i) SP(t_i)  +  R sum_i DF(t_i) (SP(t_{i-1}) - SP(t_i))
  5. Calibration, one curve per day across the funds: choose th to minimise sum_j w_j e_j^2, where
         e_j = (P_model_j - P_market_j) / (P_market_j x duration_j)   in bp
     is the price error per unit of DV01 (so it reads as a spread: positive = the fund is cheap to the curve),
     and w_j = sqrt(60d median $ volume) / duration, the weights of the spread fit (liquidity over DV01).
  6. Edge = e_j, dated at the close it is observed on. Lag one day before trading.

Usage: python hazard_curve_fit.py <repo root> <IG|HY> <lambda> <output dir> [recovery] [par]
With "par" every fund gets a coupon equal to its yield (price 100): the same machinery with the coupon effect
switched off, to measure how much the coupons change the edges.
Writes edges_<bucket>_lam<lambda>.csv, theta_..., rmse_... to the output dir.
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

REPO, BUCKET, LAM, OUTDIR = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2], float(sys.argv[3]), pathlib.Path(sys.argv[4])
sys.path.insert(0, str(REPO / "scripts" / "audit"))
from common import *  # noqa: E402,F401,F403

PAR = len(sys.argv) > 6 and sys.argv[6] == "par"
import os
NTERMS = int(os.environ.get("HAZ_NTERMS", "3"))  # 2 = level and slope only (third Nelson-Siegel term fixed at 0), as in the HY spread fit
REC = float(sys.argv[5]) if len(sys.argv) > 5 else 0.40  # recovery of face (senior unsecured, lecture 4); set after the import, which defines RECOVERY


def avg_hazard(t: np.ndarray, th: np.ndarray, lam: float) -> np.ndarray:
    """Nelson-Siegel average hazard H(t), decimal per year. H(0) is the limit th1 + th2."""
    x = np.maximum(t, 1e-9) / lam
    f1 = (1.0 - np.exp(-x)) / x
    return th[0] + th[1] * f1 + th[2] * (f1 - np.exp(-x))


def cash_flows(T: np.ndarray, cpn: np.ndarray):
    """times[j, k] = T_j - 0.5 k (valid while > 0) and the cash flow per 1 of face at each time."""
    K = int(np.ceil(2 * np.nanmax(T))) + 1
    t = T[:, None] - 0.5 * np.arange(K)[None, :]
    valid = t > 1e-6
    cf = np.where(valid, cpn[:, None] / 2.0, 0.0)
    cf[:, 0] += 1.0
    return np.where(valid, t, 0.0), cf, valid


def model_price(th, lam, t, cf, valid, df, recovery):
    sp = np.exp(-np.clip(t * avg_hazard(t, th, lam), -5.0, 50.0))
    tp = np.maximum(t - 0.5, 0.0)
    sp_prev = np.exp(-np.clip(tp * avg_hazard(tp, th, lam), -5.0, 50.0))
    pv = cf * df * sp + recovery * df * (sp_prev - sp)
    return np.where(valid, pv, 0.0).sum(axis=1)


def fit_panel(tickers, lam, recovery=None):
    recovery = REC if recovery is None else recovery
    cpn, yld, T, D, s = p.a("avgcpn")[tickers] / 100, ylds[tickers] / 100, ttm[tickers], dur[tickers], gs[tickers]
    if PAR:
        cpn = yld.copy()
    W = signals.liquidity_weights(p, tickers)
    rf_pt = yld - s / 1e4                                   # Treasury yield at each fund's maturity
    edges = pd.DataFrame(np.nan, index=yld.index, columns=tickers)
    theta = pd.DataFrame(np.nan, index=yld.index, columns=["th1", "th2", "th3"])
    rmse = pd.Series(np.nan, index=yld.index)
    th0 = None
    for i, date in enumerate(yld.index):
        c, y, Ti, Di, wi, rfi = (x.iloc[i].to_numpy(dtype=float) for x in (cpn, yld, T, D, W, rf_pt))
        m = np.isfinite(c) & np.isfinite(y) & np.isfinite(Ti) & np.isfinite(Di) & np.isfinite(wi) & np.isfinite(rfi) & (Ti > 0.55) & (wi > 0) & (Di > 0) & (y > 0)
        b = bill.get(date, np.nan)
        if m.sum() < 6 or not np.isfinite(b):
            continue
        t, cf, valid = cash_flows(Ti[m], c[m])
        order = np.argsort(Ti[m])
        xk, yk = np.r_[0.25, Ti[m][order]], np.r_[b, rfi[m][order]]
        keep = np.r_[True, np.diff(xk) > 1e-9]
        rf = np.interp(t, xk[keep], yk[keep])
        df = (1.0 + rf / 2.0) ** (-2.0 * t)
        p_mkt = np.where(valid, cf * (1.0 + y[m][:, None] / 2.0) ** (-2.0 * t), 0.0).sum(axis=1)
        w = wi[m] / wi[m].mean()
        sw = np.sqrt(w)

        def resid_full(th):
            return sw * (model_price(th, lam, t, cf, valid, df, recovery) - p_mkt) / (p_mkt * Di[m]) * 1e4

        def resid(th):
            return resid_full(np.r_[th, np.zeros(3 - len(th))])

        start = th0 if th0 is not None else np.array([np.average(s.iloc[i].to_numpy()[m], weights=w) / 1e4 / (1 - recovery), 0.0, 0.0])[:NTERMS]
        sol = least_squares(resid, start, method="lm", x_scale=0.01, max_nfev=200)
        if not sol.success and th0 is not None:
            sol = least_squares(resid, np.r_[start[0], np.zeros(NTERMS - 1)], method="lm", x_scale=0.01, max_nfev=400)
        e = resid(sol.x) / sw
        edges.iloc[i, np.flatnonzero(m)] = e
        theta.iloc[i] = np.r_[sol.x, np.zeros(3 - NTERMS)]
        rmse.iloc[i] = float(np.sqrt(np.average(e ** 2, weights=w)))
        th0 = sol.x
    return edges, theta, rmse


if __name__ == "__main__":
    tickers = ig if BUCKET == "IG" else hy
    edges, theta, rmse = fit_panel(tickers, LAM)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tag = f"{BUCKET}_lam{LAM:g}_R{REC:g}" + ("_par" if PAR else "") + ("" if NTERMS == 3 else f"_n{NTERMS}")
    edges.to_csv(OUTDIR / f"hazard_edges_{tag}.csv")
    theta.to_csv(OUTDIR / f"hazard_theta_{tag}.csv")
    rmse.to_csv(OUTDIR / f"hazard_rmse_{tag}.csv")
    print(f"{tag}: fitted {int(rmse.notna().sum())} of {len(rmse)} days; median weighted RMSE {rmse.median():.2f} bp; "
          f"90th pct {rmse.quantile(0.9):.2f} bp; theta medians (bp) {(theta.median() * 1e4).round(1).tolist()}")
