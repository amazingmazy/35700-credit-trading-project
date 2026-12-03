"""Rebalancing rules for Tanvi's vol-managed credit book (early-start version).

Every rule changes only WHEN / HOW MUCH the book trades toward the unchanged target book; the target (8 credit ETFs
at inverse vol, Treasury-hedged, gross = 0.6 x gmv_target x vol multiplier) is identical in every run.

Rules (all point in time; sigma_t and sigma_ref are the vol timer's own EWMA vol through T-1 and the median of its
earlier values, exactly what sets the exposure multiplier):
  band       : trade fully to target iff L1(new - cur)/gross(new) >= b                       (current: b = 0.10)
  volband    : as band with b_t = b0 * (sigma_t / sigma_ref)^k, clipped to [b0/4, 4 b0]
  calendar   : trade fully to target on the first trading day of each week / month, hold otherwise
  volcal     : trade fully when days since last trade >= n_t = clip(round(n0 * (sigma_ref/sigma_t)^k), 1, 21)
  edge       : band b, but trade only part of the way: land at L1 distance b*keep from target (Davis-Norman /
               Leland: trade to the boundary of the no-trade region, not to its centre)
  partial    : Garleanu-Pedersen partial adjustment, w_T = cur + a (target - cur) every day
  teband     : trade fully iff the annualised tracking error of (target - cur), with 60-day trailing covariance
               of the ETFs' total returns, exceeds tau % of capital (deviation measured in risk, not weights)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategies import VolManagedCredit
from src.strategies.hedged_credit import l1_change

MIN_HIST = 20


class EarlyVolMgd(VolManagedCredit):
    """Tanvi's book with its 40-day risk window expanding from MIN_HIST days (copied from artifact_free.py)."""

    def __init__(self, **kw):
        super().__init__(min_history=MIN_HIST, **kw)
        self.full_rw = self.risk_window
        self.warmup = MIN_HIST

    def target_book(self, ctx):
        n = len(self.hedged_history(ctx))
        self.risk_window = max(MIN_HIST, min(self.full_rw, n))
        return super().target_book(ctx)


class RebalVolMgd(EarlyVolMgd):
    def __init__(self, rule: str = "band", **p):
        super().__init__(band=0.0)  # the base class band is bypassed; generate_targets is replaced below
        self.rule, self.p = rule, p
        self.diag: list[dict] = []
        self.last_trade_i = -10**9

    # ---- point-in-time vol state from the vol timer (populated by target_book on this same date)
    def vol_ratio(self) -> tuple[float, float, float]:
        h = self.vol_timer.history
        if not h:
            return np.nan, np.nan, 1.0
        today = max(h)
        past = [s for d, s in h.items() if d < today]
        sig = h[today]
        if len(past) < self.vol_timer.ref_min_obs or not np.isfinite(sig):
            return sig, np.nan, 1.0
        ref = float(np.nanmedian(past))
        return sig, ref, sig / ref if ref > 0 else 1.0

    def te_pct(self, ctx, d: pd.Series) -> float:
        tr = ctx.history("total_return", 60)[d.index].fillna(0.0)
        cov = tr.cov().to_numpy()
        x = d.to_numpy() * ctx.config.gmv_target
        return float(np.sqrt(max(x @ cov @ x, 0.0) * 252) / ctx.config.initial_capital * 100)

    def generate_targets(self, ctx):
        new_w = self.target_weights(ctx)
        cur_w = (ctx.positions * ctx.price / ctx.config.gmv_target).fillna(0.0)
        cur_w = cur_w[cur_w != 0]
        sig, ref, ratio = self.vol_ratio()
        i, p, r = ctx.n_history, self.p, self.rule
        hold = pd.Series(np.nan, index=ctx.symbols)
        rec = {"date": ctx.date, "sigma": sig, "sigma_ref": ref, "ratio": ratio, "mult": self.last_multiplier}
        if not len(new_w):
            self.diag.append({**rec, "trade": False})
            return hold
        if not len(cur_w):  # first entry: always trade fully
            self.last_trade_i = i
            self.diag.append({**rec, "trade": True, "l1": np.inf})
            return ctx.weights_to_shares(new_w)
        l1 = l1_change(new_w, cur_w)
        rec["l1"] = l1
        out = None
        if r == "band":
            rec["thr"] = p["b"]
            trade = l1 >= p["b"]
        elif r == "volband":
            b = p["b0"] * ratio ** p["k"] if np.isfinite(ratio) else p["b0"]
            b = float(np.clip(b, p["b0"] / 4, p["b0"] * 4))
            rec["thr"] = b
            trade = l1 >= b
        elif r == "calendar":
            prev = ctx._market.dates[i - 1] if i > 0 else ctx.date
            if p["freq"] == "W":
                trade = ctx.date.isocalendar()[:2] != prev.isocalendar()[:2]
            else:
                trade = (ctx.date.year, ctx.date.month) != (prev.year, prev.month)
        elif r == "volcal":
            n = int(np.clip(round(p["n0"] * (1.0 / ratio) ** p["k"]), 1, 21)) if np.isfinite(ratio) else p["n0"]
            rec["thr"] = n
            trade = i - self.last_trade_i >= n
        elif r == "edge":
            b = p["b"]
            trade = l1 >= b
            if trade:
                idx = new_w.index.union(cur_w.index)
                a, c = new_w.reindex(idx).fillna(0.0), cur_w.reindex(idx).fillna(0.0)
                frac = 1.0 - p["keep"] * b / l1  # land at distance keep*b of the target
                w = c + frac * (a - c)
                out = ctx.weights_to_shares(w[w != 0])
        elif r == "partial":
            idx = new_w.index.union(cur_w.index)
            a, c = new_w.reindex(idx).fillna(0.0), cur_w.reindex(idx).fillna(0.0)
            w = c + p["a"] * (a - c)
            trade = True
            out = ctx.weights_to_shares(w[w != 0])
        elif r == "teband":
            idx = new_w.index.union(cur_w.index)
            d = new_w.reindex(idx).fillna(0.0) - cur_w.reindex(idx).fillna(0.0)
            te = self.te_pct(ctx, d)
            rec["te"] = te
            trade = te >= p["tau"]
        else:
            raise ValueError(r)
        rec["trade"] = bool(trade)
        self.diag.append(rec)
        if not trade:
            return hold
        self.last_trade_i = i
        return out if out is not None else ctx.weights_to_shares(new_w)


CONFIGS: dict[str, tuple[str, str, dict]] = {
    # name: (group, rule, params)
    "band_0": ("fixed band", "band", {"b": 0.0}),
    "band_2.5": ("fixed band", "band", {"b": 0.025}),
    "band_5": ("fixed band", "band", {"b": 0.05}),
    "band_10 (current)": ("fixed band", "band", {"b": 0.10}),
    "band_20": ("fixed band", "band", {"b": 0.20}),
    "cal_weekly": ("calendar", "calendar", {"freq": "W"}),
    "cal_monthly": ("calendar", "calendar", {"freq": "M"}),
    "volband_k-1": ("vol band", "volband", {"b0": 0.10, "k": -1.0}),
    "volband_k-0.5": ("vol band", "volband", {"b0": 0.10, "k": -0.5}),
    "volband_k+0.5": ("vol band", "volband", {"b0": 0.10, "k": 0.5}),
    "volband_k+1": ("vol band", "volband", {"b0": 0.10, "k": 1.0}),
    "volband5_k-1": ("vol band", "volband", {"b0": 0.05, "k": -1.0}),
    "volband5_k+1": ("vol band", "volband", {"b0": 0.05, "k": 1.0}),
    "volcal_k+1 (faster in high vol)": ("vol calendar", "volcal", {"n0": 5, "k": 1.0}),
    "volcal_k-1 (slower in high vol)": ("vol calendar", "volcal", {"n0": 5, "k": -1.0}),
    "edge_10 (trade to half-band)": ("cost-aware", "edge", {"b": 0.10, "keep": 0.5}),
    "edge_5 (trade to half-band)": ("cost-aware", "edge", {"b": 0.05, "keep": 0.5}),
    "partial_a0.25 (G-P)": ("cost-aware", "partial", {"a": 0.25}),
    "partial_a0.5 (G-P)": ("cost-aware", "partial", {"a": 0.5}),
    "teband_0.5%": ("cost-aware", "teband", {"tau": 0.5}),
    "teband_1%": ("cost-aware", "teband", {"tau": 1.0}),
}
