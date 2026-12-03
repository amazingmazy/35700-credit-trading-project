"""What to add on top of Tanvi's vol-managed book, and how to size it.

Sleeves (all artifact-free: each may trade once 20 days of history exist, windows expand to full length)
  base       Tanvi's vol-managed credit (EarlyVolMgd, artifact_free.py)
  overlay    our residual-reversion overlay, PCA / residual windows expanding from 40 days (126 / 60 at full length)
  core       our value core, rate-neutral (floaters hedged at 0.25y) -- included to test redundancy with the base
  Michael    loans vs HYG (20d, 60d hold), HY curve edge, IG carry, IG curve gap, NAV discount (start Jan 31, 2020)

Combination (paper level: weights x each sleeve's native daily PnL; no netting across sleeves)
  * Weights are decided weekly (and when a sleeve goes live) from sleeve PnL strictly before the decision date
    (252-day window, Ledoit-Wolf covariance; a sleeve needs 20 days of PnL before it gets weight).
  * Every method is then scaled to the same gross budget: sum_k w_k x (nominal gross of sleeve k) = $57MM, the
    engine's gross target. Nominal gross = the expanding median of the sleeve's own gross up to t-1, so a sleeve's
    own exposure timing (Tanvi's vol multiplier) passes through instead of being scaled back up.
  * Kelly variants maximise mu'w - 0.5 w'Sigma w subject to that gross budget (long-only).

Usage: python combo_on_base.py <repo root> <out dir>
"""
import logging
import pathlib
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore")
REPO, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
sys.path.insert(0, str(REPO))
logging.disable(logging.WARNING)

CAP, G = 1e7, 57e6
REB, WIN, MINOBS, GWIN = 5, 252, 20, 63
SR_PRIOR = 0.5  # per-sleeve annual Sharpe prior for the Kelly-with-prior variants (chosen a priori, below every estimate)

# ----------------------------------------------------------------------------- sleeves
cache = OUT / "overlay_early.pkl"
if not cache.exists():
    from src.backtester import Backtester
    from src.config import BacktestConfig
    from src.data_loader import DataLoader
    from src.strategies.residual_reversion import ResidualReversion

    class EarlyOverlay(ResidualReversion):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.full_w, self.full_l = self.pca_window, self.resid_window
            self.warmup = 41

        def _compute(self, ctx):
            n = ctx.n_history
            self.pca_window = max(40, min(self.full_w, n))
            self.resid_window = min(self.full_l, self.pca_window)
            return super()._compute(ctx)

    md = DataLoader(REPO / "data").load()
    ov = EarlyOverlay(pca_window=126, resid_window=60, n_factors=1, entry=1.25, exit_long=0.0, exit_short=0.0,
                      use_3pm=False, hedge_tolerance=None, min_trade_usd=0.0, rebalance_band=0.0)
    res = Backtester(md, ov, BacktestConfig(), record_orders=False).run()
    pickle.dump({"daily": res.daily}, open(cache, "wb"))
    print("overlay early: first trade", res.daily.index[res.daily.gmv > 0][0].date(), flush=True)

af = pickle.load(open(OUT / "artifact_free_runs.pkl", "rb"))
D = {"base": af["volmgd"]["daily"], "core": af["core_neutral"]["daily"],
     "overlay": pickle.load(open(cache, "rb"))["daily"]}
for k in ["M_loans20", "M_loans60", "M_hyedge60", "M_igcarry20", "M_iggap20", "M_nav60"]:
    D[k.replace("M_", "")] = pickle.load(open(OUT / f"{k}.pkl", "rb"))["daily"]
idx = D["base"].index
R = pd.DataFrame({k: d["pnl"].reindex(idx).fillna(0) / CAP for k, d in D.items()})
GM = pd.DataFrame({k: d["gmv"].reindex(idx).fillna(0) for k, d in D.items()})
LIVE = (GM > 0).cummax()


def sharpe(x):
    x = pd.Series(x)
    return np.sqrt(252) * x.mean() / x.std() if x.std() > 0 else np.nan


# ----------------------------------------------------------------------------- weighting rules
def lw(x):
    return LedoitWolf().fit(x.to_numpy() * 1e4).covariance_  # (bp of capital)^2


def risk_budget(S, b):
    b = np.asarray(b, float) / np.sum(b)
    def f(w):
        rc = w * (S @ w) / (w @ S @ w)
        return ((rc - b) ** 2).sum()
    w0 = 1 / np.sqrt(np.diag(S))
    r = minimize(f, w0 / w0.sum(), bounds=[(1e-8, None)] * len(b), method="L-BFGS-B", options={"ftol": 1e-15})
    return r.x


def hrp(S):
    sd = np.sqrt(np.diag(S))
    C = S / np.outer(sd, sd)
    Dm = np.sqrt(np.clip((1 - C) / 2, 0, None))
    order = list(leaves_list(linkage(squareform(Dm, checks=False), "single")))
    w = np.ones(len(sd))
    clusters = [order]
    while clusters:
        clusters = [c[j:k] for c in clusters for j, k in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for a, b in zip(clusters[::2], clusters[1::2]):
            def cv(c):
                s = S[np.ix_(c, c)]
                iv = 1 / np.diag(s)
                iv /= iv.sum()
                return iv @ s @ iv
            va, vb = cv(a), cv(b)
            w[a] *= 1 - va / (va + vb)
            w[b] *= va / (va + vb)
    return w


def minvar(S):
    n = S.shape[0]
    r = minimize(lambda w: w @ S @ w, np.ones(n) / n, bounds=[(0, None)] * n,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP")
    return np.clip(r.x, 0, None)


def mv_long(mu, S):
    """argmax mu'w / sqrt(w'Sw), w >= 0 (scale fixed later)."""
    n = len(mu)
    r = minimize(lambda w: -(w @ mu) / np.sqrt(w @ S @ w + 1e-18), np.ones(n) / n, bounds=[(0, None)] * n,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP")
    return np.clip(r.x, 0, None)


def kelly_capped(mu, S, g):
    """argmax mu'w - 0.5 w'Sw  s.t.  g'w <= 1, w >= 0. mu, S in annual return units (fractions of capital);
    g = nominal gross per unit weight / G. Returns (w, binding, fraction of the unconstrained long-only Kelly)."""
    from scipy.optimize import nnls
    n = len(mu)
    L = np.linalg.cholesky(S + 1e-12 * np.eye(n))
    wu, _ = nnls(L.T, np.linalg.solve(L, mu))          # unconstrained long-only Kelly: min 0.5 w'Sw - mu'w, w >= 0
    if g @ wu <= 1:
        return wu, False, 1.0
    obj = lambda w: -1e4 * (w @ mu - 0.5 * w @ S @ w)  # noqa: E731
    jac = lambda w: -1e4 * (mu - S @ w)  # noqa: E731
    w0 = wu / (g @ wu)
    r = minimize(obj, w0, jac=jac, bounds=[(0, None)] * n, constraints=[{"type": "ineq", "fun": lambda w: 1 - g @ w,
                 "jac": lambda w: -g}], method="SLSQP", options={"maxiter": 1000, "ftol": 1e-12})
    w = np.clip(r.x, 0, None)
    return w, bool(g @ w > 0.999), float((g @ w) / (g @ wu))


def shrunk_sr(x, k):
    sr = x.mean() / x.std(ddof=1)
    return (1 - k) * sr + k * sr.mean()


def methods(win, xfull, gbar, base_i):
    """All rules -> dict of raw long-only weights (scale is set afterwards by the gross budget)."""
    S = lw(win)
    sd = np.sqrt(np.diag(S))
    n = len(sd)
    Sa = S / 1e8 * 252                               # annual return units
    sda = np.sqrt(np.diag(Sa))
    g = gbar / G
    out = {
        "equal gross (Tanvi)": 1 / gbar,
        "inverse vol": 1 / sd,
        "ERC": risk_budget(S, np.ones(n)),
        "HRP": hrp(S),
        "min variance": minvar(S),
        "max diversification (SR prior)": mv_long(sd, S),
        "EPO 0.5 (shrunk mean)": None,
    }
    b = np.ones(n) * 0.5 / max(n - 1, 1)
    b[base_i] = 0.5
    out["base 50% risk, rest ERC"] = risk_budget(S, b) if n > 1 else np.ones(1)
    gb = 0.5 / max(n - 1, 1) / gbar
    gb[base_i] = 0.5 / gbar[base_i]
    out["base 50% gross, rest equal"] = gb
    srs = shrunk_sr(xfull, 0.5).to_numpy()
    C = S / np.outer(sd, sd)
    S_epo = (0.5 * C + 0.5 * np.eye(n)) * np.outer(sd, sd)
    out["EPO 0.5 (shrunk mean)"] = mv_long(np.clip(srs, 0, None) * sd + 1e-12, S_epo)
    diag = {}
    mu_plug = win.mean().to_numpy() * 252
    for lab, mu in [("Kelly, plug-in mean", mu_plug),
                    ("Kelly, mean shrunk 50%", srs * np.sqrt(252) * sda),
                    (f"Kelly, Sharpe prior {SR_PRIOR}", np.full(n, SR_PRIOR) * sda)]:
        w, bind, frac = kelly_capped(mu, Sa, g)
        out[lab] = w
        diag[lab] = (bind, frac)
    return out, diag


SETS = {
    "base only": ["base"],
    "base + overlay": ["base", "overlay"],
    "base + overlay + loans60": ["base", "overlay", "loans60"],
    "Combo A sleeves": ["base", "loans20", "hyedge60", "igcarry20"],
    "base + overlay + all Michael (loans60)": ["base", "overlay", "loans60", "hyedge60", "igcarry20", "iggap20", "nav60"],
    "base + overlay + Michael ex-NAV": ["base", "overlay", "loans60", "hyedge60", "igcarry20", "iggap20"],
    "same + our core":["base", "overlay", "loans60", "hyedge60", "igcarry20", "iggap20", "nav60", "core"],
}


def combine(cols):
    X, Gm, L = R[cols], GM[cols], LIVE[cols]
    dates = X.index
    W, KD = {}, []
    prev_live, last = None, None
    for t in range(1, len(dates)):
        live_now = tuple(c for c in cols if L[c].iloc[t - 1])
        if not (t % REB == 0 or live_now != prev_live) or not live_now:
            if last is not None:
                W[dates[t]] = last
            continue
        prev_live = live_now
        nobs = (X.iloc[:t][list(live_now)] != 0).sum()
        ok = [c for c in live_now if nobs[c] >= MINOBS]
        gbar = Gm.iloc[:t].replace(0, np.nan).median()
        if not ok:                                           # nothing has 20 days of PnL: equal gross on live sleeves
            w = {c: 1 / gbar[c] for c in live_now if gbar[c] > 0}
            s = sum(w[c] * gbar[c] for c in w) / G
            last = {m: {c: v / s for c, v in w.items()} for m in METHOD_NAMES}
            W[dates[t]] = last
            continue
        past = X.iloc[:t][ok]
        win = past.iloc[-WIN:]
        win = win.loc[(win != 0).any(axis=1)]
        xfull = past.loc[past.ne(0).all(axis=1)] if len(ok) > 1 else past
        base_i = ok.index("base") if "base" in ok else 0
        if len(ok) == 1:
            raw = {m: np.ones(1) for m in METHOD_NAMES}
        else:
            raw, diag = methods(win, xfull, gbar[ok].to_numpy(), base_i)
            KD.append({"date": dates[t], **{f"{k}|binding": v[0] for k, v in diag.items()},
                       **{f"{k}|kelly_frac": v[1] for k, v in diag.items()}})
        last = {}
        for m in METHOD_NAMES:
            w = np.clip(np.asarray(raw[m], float), 0, None)
            gross = w @ gbar[ok].to_numpy()
            if gross <= 0:
                continue
            w = w * G / gross
            last[m] = dict(zip(ok, w))
        W[dates[t]] = last
    pnl, wts = {}, {}
    for m in METHOD_NAMES:
        wm = pd.DataFrame({d: v.get(m, {}) for d, v in W.items()}).T.reindex(dates).ffill().fillna(0.0)
        wm = wm.reindex(columns=cols).fillna(0.0)
        wts[m] = wm
        pnl[m] = (wm.shift(1).fillna(0.0) * X).sum(axis=1)  # weights decided before t earn t's PnL
    return pd.DataFrame(pnl), wts, pd.DataFrame(KD)


METHOD_NAMES = ["equal gross (Tanvi)", "base 50% gross, rest equal", "inverse vol", "ERC", "base 50% risk, rest ERC",
                "HRP", "min variance", "max diversification (SR prior)", "EPO 0.5 (shrunk mean)",
                "Kelly, plug-in mean", "Kelly, mean shrunk 50%", f"Kelly, Sharpe prior {SR_PRIOR}"]
WINDOWS = {"full": (idx[0], idx[-1]), "from 2020-04-03": (pd.Timestamp("2020-04-03"), idx[-1]),
           "ex-2020": None}


def stats(x):
    out = {}
    for w, ab in WINDOWS.items():
        y = x[x.index.year != 2020] if ab is None else x[ab[0]:ab[1]]
        out[f"SR {w}"] = sharpe(y)
    c = x.cumsum()
    out.update({"ret %/yr": x.mean() * 25200, "vol %": x.std() * np.sqrt(252) * 100,
                "maxDD %": (c.cummax() - c).max() * 100, "crash %": x["2020-02-20":"2020-03-23"].sum() * 100,
                "2022 %": x["2022"].sum() * 100})
    return out


# ----------------------------------------------------------------------------- 1. inclusion: each candidate vs the base
rows = []
for k in [c for c in R if c != "base"]:
    for w, ab in WINDOWS.items():
        m = (R.index.year != 2020) if ab is None else (R.index >= ab[0]) & (R.index <= ab[1])
        y, b = R[k][m], R["base"][m]
        X = np.column_stack([np.ones(m.sum()), b])
        coef, *_ = np.linalg.lstsq(X, y.to_numpy(), rcond=None)
        e = y.to_numpy() - X @ coef
        s2 = e @ e / (len(e) - 2)
        ir = coef[0] / np.sqrt(s2) * np.sqrt(252)
        t = coef[0] / np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
        sb = sharpe(b)
        rows.append({"candidate": k, "window": w, "SR alone": sharpe(y), "corr w/ base": np.corrcoef(y, b)[0, 1],
                     "corr weekly": y.resample("W").sum().corr(b.resample("W").sum()),
                     "appraisal IR vs base": ir, "t(alpha)": t, "SR base": sb,
                     "SR best mix (in-sample)": np.sqrt(sb ** 2 + max(ir, 0) ** 2),
                     "avg gross $MM": GM[k][GM[k] > 0].mean() / 1e6, "vol %": y.std() * np.sqrt(252) * 100})
T_incl = pd.DataFrame(rows)
T_incl.to_csv(OUT / "cb_inclusion.csv", index=False)

# ----------------------------------------------------------------------------- 2. combinations
res, allw, kd_all = [], {}, {}
for sname, cols in SETS.items():
    P, Wd, KD = combine(cols)
    allw[sname] = Wd
    kd_all[sname] = KD
    for m in METHOD_NAMES:
        res.append({"set": sname, "method": m, **stats(P[m]),
                    "avg gross used $MM": (Wd[m] * GM[cols]).sum(axis=1)["2020-04-03":].mean() / 1e6,
                    **{f"w_{c}": Wd[m][c]["2020-04-03":].mean() for c in cols}})
    # in-sample oracle (full-sample max Sharpe, gross-budget scaled) for reference only
    Xo = R[cols].loc["2020-02-03":]
    if len(cols) > 1:
        wo = mv_long(Xo.mean().to_numpy() * 1e4, lw(Xo))
        res.append({"set": sname, "method": "ORACLE full-sample max Sharpe (not tradable)",
                    "SR full": sharpe(R[cols] @ wo)})
T = pd.DataFrame(res)
T.to_csv(OUT / "cb_methods.csv", index=False)
pickle.dump({"weights": allw, "kelly": kd_all}, open(OUT / "cb_weights.pkl", "wb"))

# ----------------------------------------------------------------------------- 3. Kelly diagnostic for the base itself
b = R["base"]["2020-04-03":]
kelly_lev = b.mean() / b.var()  # growth-optimal multiple of the base book (continuous-time Kelly)
gross_room = G / GM["base"]["2020-04-03":].mean()

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 40)
print("==== INCLUSION (each candidate vs the base)")
print(T_incl.round(2).to_string(index=False))
print("\n==== METHODS")
cols_show = ["set", "method", "SR full", "SR from 2020-04-03", "SR ex-2020", "ret %/yr", "vol %", "maxDD %", "crash %",
             "2022 %", "avg gross used $MM"]
print(T[cols_show].round(2).to_string(index=False))
print("\n==== AVERAGE WEIGHTS (x native sleeve), main set")
main = "base + overlay + all Michael (loans60)"
print(T[T.set == main][["method"] + [c for c in T.columns if c.startswith("w_")]].round(2).to_string(index=False))
for s, KD in kd_all.items():
    if len(KD):
        fr = KD[[c for c in KD.columns if c.endswith("kelly_frac")]].mean().round(3).to_dict()
        bd = KD[[c for c in KD.columns if c.endswith("binding")]].mean().round(2).to_dict()
        print(f"\nKelly under the gross cap, {s}: mean fraction of unconstrained Kelly {fr}; share of dates binding {bd}")
print(f"\nBase alone: full-Kelly multiple of the book = {kelly_lev:.1f}x; room under $57MM gross = {gross_room:.2f}x "
      f"-> the gross cap allows about {gross_room / kelly_lev:.2f} of full Kelly")
