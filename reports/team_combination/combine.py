"""Causal sleeve-combination methods on standalone engine PnL (paper level: linear in sleeve PnL, no netting).

Every method decides weights on rebalance date t from sleeve PnL strictly before t, holds them until the next
rebalance. Weights multiply each sleeve's native daily PnL (its own engine run at its own sizing).

Two scalings per method:
  raw : weights normalised to sum to N (equal weight = 1 each = the plain sum of the native books)
  vt  : weights rescaled so the ex-ante portfolio vol (same covariance estimate) equals a constant target

Usage: python combine.py <sleeve pkl dir> <credit_rv results dir> <out dir>
"""
import pathlib
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore")
SL, RV, OUT = (pathlib.Path(a) for a in sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
CAP = 1e7
REB = 5         # rebalance weekly, and whenever a sleeve goes live
WIN = 252       # rolling estimation window (one year)
MINOBS = 63     # a sleeve needs one quarter of live PnL before it gets weight
TARGET_VOL = 600 / np.sqrt(252)  # bp of capital per day (6% a year)


def load(path):
    return pickle.load(open(path, "rb"))["daily"]["pnl"] / CAP


R = {
    "C_core": load(RV / "core_only.pkl"), "C_overlay": load(RV / "overlay_only.pkl"),
    "T_volmgd": load(SL / "T_volmgd.pkl"),
    "M_loans60": load(SL / "M_loans60.pkl"), "M_loans20": load(SL / "M_loans20.pkl"),
    "M_hyedge60": load(SL / "M_hyedge60.pkl"), "M_igcarry20": load(SL / "M_igcarry20.pkl"),
    "M_iggap20": load(SL / "M_iggap20.pkl"), "M_nav60": load(SL / "M_nav60.pkl"),
}
EXTRA = {"T_base": load(SL / "T_base.pkl"), "T_comboA": load(SL / "T_comboA.pkl"), "C_credit_rv": load(RV / "credit_rv.pkl")}
R = pd.DataFrame(R).fillna(0.0)
EXTRA = pd.DataFrame(EXTRA).reindex(R.index).fillna(0.0)


def sharpe(x):
    x = pd.Series(x).dropna()
    return np.sqrt(252) * x.mean() / x.std(ddof=1) if x.std() > 0 else np.nan


def stats(r):
    i = r.index
    cum = r.cumsum()
    return {
        "sharpe": sharpe(r), "ex2020": sharpe(r[i.year != 2020]), "2020_22": sharpe(r[i.year <= 2022]),
        "2023_26": sharpe(r[i.year >= 2023]), "vol_pct": r.std() * np.sqrt(252) * 100,
        "maxdd_vol_units": (cum.cummax() - cum).max() / (r.std() * np.sqrt(252)),
        "mar2020_vol_units": r[(i >= "2020-03-01") & (i < "2020-04-01")].sum() / (r.std() * np.sqrt(252)),
        "y2022_vol_units": r[i.year == 2022].sum() / (r.std() * np.sqrt(252)),
    }


# ----------------------------------------------------------------------------- weighting rules
def lw_cov(x):
    """Ledoit-Wolf covariance, in (bp of capital)^2 so optimisers are well scaled (weights are scale-free)."""
    return LedoitWolf().fit(x.to_numpy() * 1e4).covariance_


def ivol(x, S):
    return 1.0 / np.sqrt(np.diag(S))


def erc(x, S):
    n = S.shape[0]
    f = lambda w: ((w * (S @ w)) / (w @ S @ w) - 1.0 / n) @ ((w * (S @ w)) / (w @ S @ w) - 1.0 / n)  # noqa: E731
    w0 = ivol(x, S) / ivol(x, S).sum()
    r = minimize(f, w0, bounds=[(1e-6, None)] * n, method="L-BFGS-B", options={"ftol": 1e-14})
    return r.x


def hrp(x, S):
    sd = np.sqrt(np.diag(S))
    C = S / np.outer(sd, sd)
    D = np.sqrt(np.clip((1 - C) / 2, 0, None))
    order = list(leaves_list(linkage(squareform(D, checks=False), "single")))
    w = np.ones(len(sd))
    clusters = [order]
    while clusters:
        clusters = [c[j:k] for c in clusters for j, k in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for a, b in zip(clusters[::2], clusters[1::2]):
            def cvar(c):
                sub = S[np.ix_(c, c)]
                iv = 1 / np.diag(sub)
                iv /= iv.sum()
                return iv @ sub @ iv
            va, vb = cvar(a), cvar(b)
            alpha = 1 - va / (va + vb)
            w[a] *= alpha
            w[b] *= 1 - alpha
    return w


def minvar(x, S):
    n = S.shape[0]
    r = minimize(lambda w: w @ S @ w, np.ones(n) / n, bounds=[(0, None)] * n,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP")
    return r.x


def _mu_shrunk(xfull, k=0.5):
    """Expanding mean of each sleeve's Sharpe, shrunk halfway to the cross-sleeve average (James-Stein style)."""
    sr = xfull.mean() / xfull.std(ddof=1)
    sr = (1 - k) * sr + k * sr.mean()
    return (sr * xfull.std(ddof=1)).to_numpy() * 1e4  # bp, same units as the covariance


def maxsharpe(x, S, xfull, corr_shrink=0.0, k=0.5):
    """Long-only max-Sharpe with shrunk means; corr_shrink > 0 is Enhanced Portfolio Optimization (PBL 2021)."""
    mu = _mu_shrunk(xfull, k)
    sd = np.sqrt(np.diag(S))
    C = (1 - corr_shrink) * S / np.outer(sd, sd) + corr_shrink * np.eye(len(sd))
    S2 = C * np.outer(sd, sd)
    n = len(mu)
    r = minimize(lambda w: -(w @ mu) / np.sqrt(w @ S2 @ w), np.ones(n) / n, bounds=[(0, None)] * n,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP")
    return np.clip(r.x, 0, None)


def diag_mv(x, S, xfull):
    mu = np.clip(_mu_shrunk(xfull), 0, None)
    return mu / np.diag(S)


METHODS = {
    "equal (Tanvi)": lambda x, S, xf: np.ones(S.shape[0]),
    "inverse vol": lambda x, S, xf: ivol(x, S),
    "ERC risk parity": lambda x, S, xf: erc(x, S),
    "HRP": lambda x, S, xf: hrp(x, S),
    "min variance": lambda x, S, xf: minvar(x, S),
    "diag MV (SR/vol)": diag_mv,
    "max Sharpe, shrunk mu": lambda x, S, xf: maxsharpe(x, S, xf),
    "EPO (corr shrink 0.5)": lambda x, S, xf: maxsharpe(x, S, xf, corr_shrink=0.5),
    "Tu-Zhou (ERC + max Sharpe)/2": None,  # built from the two
    "ERC + sleeve momentum": None,
}


def run(cols, scaling):
    X = R[cols]
    live = (X != 0).cumsum()
    W = {m: pd.DataFrame(np.nan, index=X.index, columns=cols) for m in METHODS}
    dates = X.index
    prev_live = None
    for t in range(1, len(dates)):
        live_now = tuple(c for c in cols if live[c].iloc[t - 1] > 0)
        if not (t % REB == 0 or live_now != prev_live):
            continue
        prev_live = live_now
        past = X.iloc[:t]
        ok = [c for c in cols if live[c].iloc[t - 1] >= MINOBS]
        young = [c for c in live_now if c not in ok]
        if len(ok) == 0:
            # nothing has a quarter of history yet: every method falls back to equal weight on live sleeves
            for m in METHODS:
                if young:
                    W[m].iloc[t] = 0.0
                    W[m].iloc[t, [cols.index(c) for c in young]] = 1.0
            continue
        win = past[ok].iloc[-WIN:]
        win = win.loc[(win != 0).any(axis=1)]
        xfull = past[ok].loc[past[ok].ne(0).all(axis=1)] if len(ok) > 1 else past[ok]
        S = lw_cov(win) if len(ok) > 1 else np.atleast_2d(win.var().to_numpy() * 1e8)
        ws = {}
        for m, f in METHODS.items():
            if f is not None:
                ws[m] = np.ones(1) if len(ok) == 1 else np.asarray(f(win, S, xfull), float)
        a = ws["ERC risk parity"] / ws["ERC risk parity"].sum()
        b = ws["max Sharpe, shrunk mu"] / max(ws["max Sharpe, shrunk mu"].sum(), 1e-12)
        ws["Tu-Zhou (ERC + max Sharpe)/2"] = 0.5 * a + 0.5 * b
        mom = (past[ok].iloc[-252:].sum() > 0).to_numpy().astype(float)
        if len(ok) == 1:
            ws = {m: np.ones(1) for m in METHODS}
        ws["ERC + sleeve momentum"] =ws["ERC risk parity"] * np.where(mom > 0, 1.0, 0.5)
        for m, w in ws.items():
            w = np.clip(w, 0, None)
            if w.sum() <= 0:
                continue
            if scaling == "raw":
                w = w / w.sum() * len(ok)
            else:
                w = w * TARGET_VOL / np.sqrt(w @ S @ w)
            W[m].iloc[t] = 0.0
            W[m].iloc[t, [cols.index(c) for c in ok]] = w
            if young:  # a sleeve with under a quarter of history gets the average weight of the others
                W[m].iloc[t, [cols.index(c) for c in young]] = w.mean()
    out, wts = {}, {}
    for m in METHODS:
        w = W[m].ffill().fillna(0.0)
        r = (w.shift(1).fillna(0.0) * X).sum(axis=1)  # weight set at t from data < t applies from t+1's PnL
        out[m] = r
        wts[m] = w
    return out, wts


SETS = {
    "Tanvi 4 (vol-mgd, loans20, HY edge, IG carry)": ["T_volmgd", "M_loans20", "M_hyedge60", "M_igcarry20"],
    "Michael 5 (loans60, HY edge, IG carry, IG gap, NAV)": ["M_loans60", "M_hyedge60", "M_igcarry20", "M_iggap20", "M_nav60"],
    "Ours 2 (core, overlay)": ["C_core", "C_overlay"],
    "Team 8 (all distinct sleeves)": ["C_core", "C_overlay", "T_volmgd", "M_loans60", "M_hyedge60", "M_igcarry20",
                                      "M_iggap20", "M_nav60"],
    "Team 7 (drop vol-mgd)": ["C_core", "C_overlay", "M_loans60", "M_hyedge60", "M_igcarry20", "M_iggap20", "M_nav60"],
}

if __name__ == "__main__":
    # standalone sleeves
    alls = pd.concat([R, EXTRA], axis=1)
    sl = pd.DataFrame({c: stats(alls[c]) for c in alls}).T
    sl["mar2020_k"] = alls[(alls.index >= "2020-03-01") & (alls.index < "2020-04-01")].sum() * CAP / 1e3
    sl["y2022_k"] = alls[alls.index.year == 2022].sum() * CAP / 1e3
    sl["ann_pnl_k"] = alls.mean() * 252 * CAP / 1e3
    sl.to_csv(OUT / "sleeves.csv")
    print(sl.round(2).to_string())
    corr_all = R.loc[R.index.year != 2020].corr()
    corr_2020 = R.loc[R.index.year == 2020].corr()
    corr_all.to_csv(OUT / "corr_ex2020.csv")
    corr_2020.to_csv(OUT / "corr_2020.csv")
    print("\nDaily PnL correlation, excl. 2020\n", corr_all.round(2).to_string())
    print("\nDaily PnL correlation, 2020\n", corr_2020.round(2).to_string())
    wk = R.resample("W").sum()
    print("\nWeekly PnL correlation, full sample\n", wk.corr().round(2).to_string())
    yearly = alls.groupby(alls.index.year).apply(lambda d: d.apply(sharpe)).T
    yearly.to_csv(OUT / "sleeves_by_year.csv")
    print("\nSharpe by year\n", yearly.round(2).to_string())

    rows, keep = [], {}
    for sname, cols in SETS.items():
        for scaling in ("raw", "vt"):
            out, wts = run(cols, scaling)
            for m, r in out.items():
                rows.append({"set": sname, "scaling": scaling, "method": m, **stats(r)})
                keep[(sname, scaling, m)] = (r, wts[m])
        # full-sample oracle MV (look-ahead upper bound, NOT a strategy)
        X = R[cols]
        mu, S = X.mean().to_numpy(), X.cov().to_numpy()
        n = len(cols)
        o = minimize(lambda w: -(w @ mu) / np.sqrt(w @ S @ w), np.ones(n) / n, bounds=[(0, None)] * n,
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP").x
        rows.append({"set": sname, "scaling": "oracle", "method": "full-sample max Sharpe (look-ahead)",
                     **stats((X * o).sum(axis=1)), "weights": dict(zip(cols, np.round(o / o.max(), 2)))})
        print("done", sname, flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "methods.csv", index=False)
    pickle.dump(keep, open(OUT / "methods.pkl", "wb"))
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 120):
        print(tab.drop(columns=["weights"]).round(2).to_string())
        print(tab.loc[tab.scaling == "oracle", ["set", "sharpe", "weights"]].to_string())
