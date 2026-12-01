"""Factor-residual mean reversion (Avellaneda & Lee, 2010), adapted to credit ETFs.

Each day T at 3:45PM:
  1. Universe: ETFs with a full PCA window of history, median $ volume >= min_adv, a usable
     DV01, and enough volatility for the residual to matter.
  2. Factors: top `n_factors` principal components of the correlation matrix of daily total
     returns over the last `pca_window` days, used as eigenportfolios (weights v_i / sigma_i).
  3. Residuals: regress each ETF's returns on the factor returns over the last `resid_window`
     days. The cumulative residual X is fitted as an AR(1) (discrete Ornstein-Uhlenbeck) process,
     and names that revert too slowly (1/kappa > max_reversion_days) are skipped.
  4. s-score = (X_now - mean) / equilibrium std. If use_3pm, X_now includes today's partial residual,
     measured from the T-1 close to the T 3PM price (both known at 3:45PM).
  5. Trading rule (A&L thresholds): open long when s < -entry, open short when s > entry,
     close a long when s > -exit_long, close a short when s < exit_short.
  6. Sizing: equal $ per name, capped at max_name_frac of the gross target and at max_adv_frac
     of the name's median $ volume (so the 3% participation cap can fill it in a few days).
  7. Hedge: a fixed basket, one liquid ETF per segment (rates belly/long end, IG, HY, EM, munis),
     offsets the book's exposure to every factor and its DV01 (minimum-norm solution), so PnL comes
     mainly from the residuals. Hedge ETFs are not traded as alpha names. With hedge_tickers=None
     the hedge is the `n_hedge` most liquid names instead (the v0 design).
  8. No-trade band: an existing position on the same side is only resized when the change exceeds
     both min_trade_usd and rebalance_band x its current $ value.
  9. Stable hedge (hedge_tolerance set): keep the previous hedge unless the alpha positions changed
     or the book's exposure to some factor/DV01 drifted beyond hedge_tolerance x the alpha book's gross
     exposure to it. With None (default) the hedge is re-solved every day.

Information used at T (no look-ahead): ctx.history / ctx.eod_row (EOD rows <= T-1), ctx.price
(3PM snapshot of T), ctx.known_corp_actions (declared <= T, supplied rows only) and ctx.positions.
The strategy never touches ctx._market. tests/test_lookahead.py checks this by scrambling
future data and confirming the decisions do not change.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.context import DecisionContext
from src.strategies.base import Strategy, register


@register("residual_reversion")
class ResidualReversion(Strategy):
    def __init__(
        self,
        pca_window: int = 252,
        resid_window: int = 60,
        n_factors: int = 3,
        entry: float = 1.25,
        exit_long: float = 0.50,
        exit_short: float = 0.75,
        max_reversion_days: float = 30.0,
        min_adv: float = 10e6,
        adv_days: int = 60,
        min_vol: float = 0.02,
        max_name_frac: float = 0.02,
        max_adv_frac: float = 0.10,
        hedge_tickers: tuple[str, ...] | None = ("IEF", "TLT", "LQD", "HYG", "EMB", "MUB"),
        n_hedge: int = 10,
        min_trade_usd: float = 250_000.0,
        rebalance_band: float = 0.20,
        use_3pm: bool = True,
        max_partial_move: float = 0.25,
        hedge_tolerance: float | None = None,
    ):
        self.pca_window = pca_window
        self.resid_window = resid_window
        self.n_factors = n_factors
        self.entry = entry
        self.exit_long = exit_long
        self.exit_short = exit_short
        self.max_reversion_days = max_reversion_days
        self.min_adv = min_adv
        self.adv_days = adv_days
        self.min_vol = min_vol
        self.max_name_frac = max_name_frac
        self.max_adv_frac = max_adv_frac
        self.hedge_tickers = hedge_tickers
        self.n_hedge = n_hedge
        self.min_trade_usd = min_trade_usd
        self.rebalance_band = rebalance_band
        self.use_3pm = use_3pm
        self.max_partial_move = max_partial_move
        self.hedge_tolerance = hedge_tolerance
        self._hedge: pd.Series | None = None
        self.warmup = pca_window + 1  # total_return row 0 is NaN

        self._state: dict[str, int] = {}  # +1 long / -1 short, driven only by past s-scores
        self._cache: dict[pd.Timestamp, dict] = {}
        self.diagnostics: list[dict] = []

    def __repr__(self) -> str:
        return (f"ResidualReversion(k={self.n_factors}, pca={self.pca_window}, resid={self.resid_window}, "
                f"entry={self.entry}, use_3pm={self.use_3pm})")

    # ------------------------------------------------------------------ model
    def _partial_return(self, ctx: DecisionContext) -> pd.Series:
        """Total return from the T-1 close to the T 3PM price, using supplied corp actions going ex on T."""
        prev = ctx.eod_row("close", lag=1)
        px = ctx.price
        ca = ctx.known_corp_actions()
        if "inferred" in ca:
            ca = ca[~ca["inferred"].astype(bool)]
        today = ca[ca["trade_date"] == ctx.date]
        split = pd.Series(1.0, index=ctx.symbols)
        div = pd.Series(0.0, index=ctx.symbols)
        for row in today.itertuples():
            if row.kind == "split" and row.dividend_amount > 0:
                split[row.symbol] *= row.dividend_amount
            elif row.kind == "cash" and np.isfinite(row.dividend_amount):
                div[row.symbol] += row.dividend_amount
        r = split * (px + div) / prev - 1.0
        return r.where(r.abs() <= self.max_partial_move)  # e.g. an unrecorded split today -> unknown

    def _compute(self, ctx: DecisionContext) -> dict | None:
        if ctx.date in self._cache:
            return self._cache[ctx.date]
        W, L = self.pca_window, self.resid_window
        R = ctx.history("total_return", W)
        if len(R) < W:
            return None

        # --- point-in-time eligibility (all inputs <= T-1, plus T 3PM price inside universe()) ---
        close_h = ctx.history("close", self.adv_days)
        adv = (close_h * ctx.history("volume", self.adv_days)).median()
        risk_h = ctx.history("dv01", 5).ffill().iloc[-1] / ctx.history("close", 5).ffill().iloc[-1]
        vol = R.iloc[-L:].std() * math.sqrt(252)
        elig = ctx.universe(W)
        mask = (
            (R[elig].notna().mean() >= 0.95)
            & (adv.reindex(elig) >= self.min_adv)
            & np.isfinite(risk_h.reindex(elig))
            & (vol.reindex(elig) >= self.min_vol)
        )
        names = elig[mask.to_numpy()]
        if len(names) < max(20, 3 * self.n_factors):
            return None

        Rn = R[names].fillna(0.0).to_numpy()
        mu, sd = Rn.mean(0), Rn.std(0, ddof=1)
        Z = (Rn - mu) / sd
        corr = Z.T @ Z / (W - 1)
        evals, evecs = np.linalg.eigh(corr)
        top = np.argsort(evals)[::-1][: self.n_factors]
        Q = evecs[:, top] / sd[:, None]                     # eigenportfolio weights
        F = Rn @ Q                                           # W x k factor returns

        # --- residual regression over the last L days ---
        XL = np.column_stack([np.ones(L), F[-L:]])
        coef, *_ = np.linalg.lstsq(XL, Rn[-L:], rcond=None)
        beta = coef[1:].T                                    # n x k
        resid = Rn[-L:] - XL @ coef
        X = resid.cumsum(axis=0)

        # --- AR(1) / OU fit of the cumulative residual ---
        x0, x1 = X[:-1], X[1:]
        x0m, x1m = x0.mean(0), x1.mean(0)
        b = ((x0 - x0m) * (x1 - x1m)).sum(0) / ((x0 - x0m) ** 2).sum(0)
        a = x1m - b * x0m
        zeta = x1 - a - b * x0
        with np.errstate(invalid="ignore", divide="ignore"):
            tau = -1.0 / np.log(b)                           # mean-reversion time in days
            m = a / (1 - b)
            s_eq = np.sqrt(zeta.var(0, ddof=1) / (1 - b ** 2))
        ok = (b > 0) & (b < 1) & (tau <= self.max_reversion_days) & np.isfinite(s_eq) & (s_eq > 0)

        x_now = X[-1].copy()
        partial_ok = np.ones(len(names), dtype=bool)
        if self.use_3pm:
            rp = self._partial_return(ctx).reindex(names).to_numpy()
            partial_ok = np.isfinite(rp)
            fp = np.nan_to_num(rp) @ Q
            x_now = x_now + np.where(partial_ok, np.nan_to_num(rp) - beta @ fp, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = (x_now - m) / s_eq

        out = {
            "names": names,
            "s": pd.Series(np.where(ok, s, np.nan), index=names),
            "tradable_today": pd.Series(partial_ok, index=names),
            "beta": pd.DataFrame(beta, index=names),
            "risk": risk_h.reindex(names),
            "adv": adv.reindex(names),
            "explained": float(evals[top].sum() / evals.sum()),
        }
        self._cache = {ctx.date: out}  # keep only today's
        return out

    # ------------------------------------------------------------------ interface
    def signal(self, ctx: DecisionContext) -> pd.Series | None:
        out = self._compute(ctx)
        return None if out is None else -out["s"].dropna()  # high = expected to outperform

    def generate_targets(self, ctx: DecisionContext) -> pd.Series:
        out = self._compute(ctx)
        if out is None:
            return pd.Series(np.nan, index=ctx.symbols)      # hold whatever we have
        s, names, live = out["s"], out["names"], out["tradable_today"]
        if self.hedge_tickers is None:
            hedge = out["adv"].nlargest(self.n_hedge).index
        else:
            if getattr(self, "_hedge_syms", None) is None:          # ticker lookups are static: do them once
                self._hedge_syms = pd.Index([ctx.symbol_for(t) for t in self.hedge_tickers])
            hedge = self._hedge_syms.intersection(names)
            s = s.drop(hedge)                                # hedge ETFs are never alpha names

        # --- update the long/short state with A&L hysteresis ---
        prev_state = dict(self._state)
        new_state: dict[str, int] = {}
        for sym in s.index:
            prev = self._state.get(sym, 0)
            if not live[sym]:                                # no clean 3PM return today: keep state
                if prev:
                    new_state[sym] = prev
                continue
            z = s[sym]
            if not np.isfinite(z):                           # failed the OU fit: exit
                continue
            if prev == 0:
                st = 1 if z < -self.entry else (-1 if z > self.entry else 0)
            elif prev == 1:
                st = 0 if z > -self.exit_long else 1
            else:
                st = 0 if z < self.exit_short else -1
            if st:
                new_state[sym] = st
        self._state = new_state                              # names that left the universe are dropped

        # --- alpha book in $ ---
        G = ctx.config.gmv_target
        cap = np.minimum(self.max_name_frac * G, self.max_adv_frac * out["adv"])
        d = pd.Series({k: v * cap[k] for k, v in new_state.items()}, dtype=float).reindex(names).fillna(0.0)

        # --- factor + DV01 hedge with the most liquid names ---
        A = pd.concat([out["beta"], out["risk"].rename("dv01")], axis=1)
        expo = A.T @ d
        AH = A.loc[hedge].to_numpy()
        resolve = self.hedge_tolerance is None or self._hedge is None or new_state != prev_state
        if not resolve:
            h_old = self._hedge.reindex(hedge).fillna(0.0).to_numpy()
            drift = np.abs(expo.to_numpy() + AH.T @ h_old)
            scale = A.abs().T.to_numpy() @ d.abs().to_numpy() + 1e-9
            resolve = bool((drift > self.hedge_tolerance * scale).any())
        if resolve:
            h = -AH @ np.linalg.pinv(AH.T @ AH, rcond=1e-10) @ expo.to_numpy()
        else:
            h = h_old
        self._hedge = pd.Series(h, index=hedge)
        dollars = d.add(pd.Series(h, index=hedge), fill_value=0.0)
        gross = dollars.abs().sum()
        if gross > G:
            dollars *= G / gross

        self.diagnostics.append({
            "date": ctx.date, "n_universe": len(names), "n_long": sum(v > 0 for v in new_state.values()),
            "n_short": sum(v < 0 for v in new_state.values()), "alpha_gross": float(d.abs().sum()),
            "hedge_gross": float(np.abs(h).sum()), "explained_var": out["explained"],
        })

        # --- shares; skip tiny rebalances; hold names we cannot trade cleanly today ---
        w = dollars / G
        targets = ctx.weights_to_shares(w)
        px = ctx.price
        cur = ctx.positions
        delta_usd = (targets - cur).abs() * px
        same_side = (np.sign(targets) == np.sign(cur)) & (cur != 0)
        small = same_side & ((delta_usd < self.min_trade_usd) | (delta_usd < self.rebalance_band * (cur * px).abs()))
        hold = small | ctx.positions.index.isin(live.index[~live.to_numpy()])
        return targets.where(~hold, np.nan)
