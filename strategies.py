"""The six strategies and the TeamBook that sizes them into one book."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from data import DecisionContext, MarketData
from signals import (HEDGE_ANCHORS, RECOVERY, Panels, calc_hedged_return, calc_log_hazard_gap, calc_rolldown_pct,
                     calc_trailing_zscore, calibrate_spread_curve, get_tickers_in_bucket)

MIN_HIST = 20  # days of history before the hedged credit book may trade
CARRY_DAYS = 10  # a missing signal is carried forward for at most this many days
PRECOMPUTED_STRATEGIES = ("loans60", "hyedge60", "igcarry20", "iggap20")
STRATEGY_LABELS = {
    "vol_managed": "Vol-managed credit",
    "overlay": "Residual-reversion overlay",
    "loans60": "Loans vs HYG (60d)",
    "hyedge60": "HY spread carry (60d)",
    "igcarry20": "IG carry (20d)",
    "iggap20": "IG curve gap, hazard model (20d)",
}


class Strategy(ABC):
    """generate_targets returns the desired book in shares by symbol: omitted = flat, NaN = keep the position."""

    name: str = "base"
    warmup: int = 0  # days with no trading at the start

    @abstractmethod
    def generate_targets(self, ctx: DecisionContext) -> pd.Series:
        ...


def calc_l1_change(new: pd.Series, current: pd.Series) -> float:
    """Sum |new - current| over the union of names, relative to sum |new| (inf if new is empty)."""
    idx = new.index.union(current.index)
    a, b = new.reindex(idx).fillna(0.0), current.reindex(idx).fillna(0.0)
    gross = float(a.abs().sum())
    return float((a - b).abs().sum()) / gross if gross > 0 else np.inf


def calc_targets_with_band(ctx: DecisionContext, new_w: pd.Series, band: float) -> pd.Series:
    """Share targets for weights `new_w`; all NaN (hold) when the book is within `band` of the current one."""
    cur_w = (ctx.positions * ctx.price / ctx.config.gmv_target).fillna(0.0)
    cur_w = cur_w[cur_w != 0]
    if len(cur_w) and len(new_w) and calc_l1_change(new_w, cur_w) < band:
        return pd.Series(np.nan, index=ctx.symbols)
    return ctx.calc_shares_from_weights(new_w)


# --------------------------------------------------------------------------- rates-hedged credit book
CREDIT_TICKERS: tuple[str, ...] = ("HYG", "JNK", "USHY", "BKLN", "SRLN", "LQD", "VCIT", "EMB")
DURATION_OVERRIDE: dict[str, float] = {"BKLN": 0.25, "SRLN": 0.25}  # loans reset about quarterly


def calc_treasury_hedge(credit_dollars: pd.Series, duration: pd.Series, anchor_duration: pd.Series) -> pd.Series:
    """Treasury ETF dollars, split between the two anchors bracketing each fund's duration, that offset its DV01."""
    anchors = anchor_duration.dropna().sort_values()
    out = pd.Series(0.0, index=anchors.index)
    if anchors.empty:
        return out
    names, durs = anchors.index.to_numpy(), anchors.to_numpy()
    for tkr, dollars in credit_dollars.items():
        d = duration.get(tkr, np.nan)
        if not np.isfinite(d) or d <= 0 or dollars == 0:
            continue
        dv = dollars * d  # $ x years: the rates risk to offset
        if d <= durs[0]:
            out[names[0]] -= dv / durs[0]
        elif d >= durs[-1]:
            out[names[-1]] -= dv / durs[-1]
        else:
            j = int(np.searchsorted(durs, d))  # durs[j-1] < d <= durs[j]
            lam = (durs[j] - d) / (durs[j] - durs[j - 1])
            out[names[j - 1]] -= dv * lam / durs[j - 1]
            out[names[j]] -= dv * (1 - lam) / durs[j]
    return out


class HedgedCreditBase(Strategy):
    """Long credit ETFs weighted by 1 / trailing volatility, rates-hedged with Treasury ETFs."""

    name = "credit_base"

    def __init__(
        self,
        credit: tuple[str, ...] = CREDIT_TICKERS,
        anchors: tuple[str, ...] = HEDGE_ANCHORS,
        risk_window: int = 40,
        base_gross: float = 0.6,
        band: float = 0.10,
        min_history: int = 40,
        duration_override: dict[str, float] | None = None,
        lookback: int = 260,
    ):
        if not 0 < base_gross <= 1:
            raise ValueError("base_gross must be in (0, 1]")
        self.credit = tuple(credit)
        self.anchors = tuple(anchors)
        self.risk_window = risk_window
        self.base_gross = base_gross
        self.band = band
        self.min_history = min_history
        self.duration_override = DURATION_OVERRIDE if duration_override is None else duration_override
        self.lookback = lookback  # rows of history kept for the hedged-return window
        self.warmup = max(min_history, risk_window)
        self._sym: dict[str, str] | None = None
        self._hr = pd.DataFrame()  # cache: hedged returns by date

    def _get_symbols(self, ctx: DecisionContext) -> dict[str, str]:
        if self._sym is None:
            sym = {}
            for t in self.credit + self.anchors:
                try:
                    sym[t] = ctx.get_symbol(t)
                except KeyError:
                    continue
            self._sym = sym
        return self._sym

    def _get_panel(self, ctx: DecisionContext, field: str, lookback: int) -> pd.DataFrame:
        sym = self._get_symbols(ctx)
        h = ctx.get_history(field, lookback)
        cols = {t: s for t, s in sym.items() if s in h.columns}
        out = h[list(cols.values())]
        out.columns = list(cols.keys())
        return out

    def get_durations(self, ctx: DecisionContext, lookback: int) -> pd.DataFrame:
        dur = self._get_panel(ctx, "duration", lookback)
        for t, d in self.duration_override.items():
            if t in dur.columns:
                dur[t] = d
        return dur

    def calc_hedged_history(self, ctx: DecisionContext) -> pd.DataFrame:
        """Hedged returns of the credit funds for the last `lookback` dates before T; only new dates are computed."""
        ret = self._get_panel(ctx, "total_return", self.lookback)
        dur = self.get_durations(ctx, self.lookback + 30).ffill()
        credit = [t for t in self.credit if t in ret.columns]
        anchors = [t for t in self.anchors if t in ret.columns]
        new_dates = ret.index.difference(self._hr.index)
        if len(new_dates) and credit and anchors:
            cols = credit + anchors
            # calc_hedged_return lags durations one row, so the window starts one row before the first new date
            pos = dur.index.get_loc(new_dates[0])
            window = dur.index[max(0, pos - 1):]
            fresh = calc_hedged_return(ret.reindex(window)[cols], dur.reindex(window)[cols], anchors=tuple(anchors))
            fresh = fresh.loc[new_dates, credit]
            self._hr = fresh if self._hr.empty else pd.concat([self._hr, fresh]).sort_index()
            self._hr = self._hr.iloc[-(self.lookback + 5):]
        return self._hr.loc[self._hr.index < ctx.date].reindex(columns=credit)

    def calc_credit_weights(self, ctx: DecisionContext, hr: pd.DataFrame) -> pd.Series:
        """Credit dollars per $1 of credit gross: proportional to 1 / trailing hedged-return volatility."""
        sym = self._get_symbols(ctx)
        uni = set(ctx.get_universe(self.min_history))
        live = [t for t in hr.columns if sym.get(t) in uni]
        vol = hr[live].iloc[-self.risk_window:].std(ddof=1)
        vol = vol[(vol > 0) & np.isfinite(vol)]
        if vol.empty:
            return pd.Series(dtype=float)
        inv = 1.0 / vol
        return inv / inv.sum()

    def calc_base_book(self, ctx: DecisionContext, hr: pd.DataFrame) -> pd.Series:
        """Credit + hedge weights by ticker, scaled to sum |w| = 1."""
        w = self.calc_credit_weights(ctx, hr)
        if w.empty:
            return w
        sym = self._get_symbols(ctx)
        uni = set(ctx.get_universe(self.min_history))
        anchors = [t for t in self.anchors if sym.get(t) in uni]
        dur = self.get_durations(ctx, 30).ffill().iloc[-1]
        hedge = calc_treasury_hedge(w, dur, dur.reindex(anchors))
        book = pd.concat([w, hedge]).groupby(level=0).sum()
        book = book[book != 0]
        return book / book.abs().sum()

    def calc_exposure_multiplier(self, ctx: DecisionContext, hr: pd.DataFrame, credit_w: pd.Series) -> float:
        return 1.0

    def calc_target_book(self, ctx: DecisionContext) -> pd.Series:
        """Weights by ticker as fractions of config.gmv_target (sum |w| <= 1)."""
        hr = self.calc_hedged_history(ctx)
        if len(hr) < self.risk_window:
            return pd.Series(dtype=float)
        book = self.calc_base_book(ctx, hr)
        if book.empty:
            return book
        credit_w = self.calc_credit_weights(ctx, hr)
        m = float(self.calc_exposure_multiplier(ctx, hr, credit_w))
        gross = min(1.0, max(0.0, self.base_gross * m))
        return book * gross

    def calc_target_weights(self, ctx: DecisionContext) -> pd.Series:
        """The target book by symbol, before the rebalance band; this is what TeamBook reads."""
        sym = self._get_symbols(ctx)
        return pd.Series({sym[t]: w for t, w in self.calc_target_book(ctx).items()}, dtype=float)

    def generate_targets(self, ctx: DecisionContext) -> pd.Series:
        return calc_targets_with_band(ctx, self.calc_target_weights(ctx), self.band)


# --------------------------------------------------------------------------- volatility-managed credit
def calc_basket_returns(hr: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Daily return of the weighted basket; rows with any missing leg are dropped."""
    cols = [c for c in weights.index if c in hr.columns]
    sub = hr[cols].dropna()
    return sub @ weights[cols]


def calc_vol_multiplier(sigma: float, sigma_ref: float, cap: float) -> float:
    """sigma_ref / sigma clipped to [0, cap]; 1 when either input is missing or not positive."""
    if not (np.isfinite(sigma) and np.isfinite(sigma_ref)) or sigma <= 0 or sigma_ref <= 0:
        return 1.0
    return float(np.clip(sigma_ref / sigma, 0.0, cap))


class VolTimer:
    """Keeps the running record of EWMA volatility and turns today's value into a multiplier."""

    def __init__(
        self, halflife: float = 20.0, ref_min_obs: int = 20, cap: float = np.inf, seed_from_history: bool = True,
        min_obs: int = 10,
    ):
        self.halflife = halflife
        self.ref_min_obs = ref_min_obs
        self.cap = cap
        self.seed_from_history = seed_from_history
        self.min_obs = min_obs
        self.history: dict = {}  # last return date in the estimate -> sigma

    def calc_multiplier(self, date: pd.Timestamp, hr: pd.DataFrame, credit_w: pd.Series) -> float:
        r = calc_basket_returns(hr, credit_w)
        if len(r) < self.min_obs:
            return 1.0
        sig = r.ewm(halflife=self.halflife, min_periods=self.min_obs).std().dropna()
        if sig.empty:
            return 1.0
        today, sigma = sig.index[-1], float(sig.iloc[-1])
        if self.seed_from_history:
            for d, s in sig.iloc[:-1].items():
                self.history.setdefault(d, float(s))
        # reference = median of sigma over earlier dates only
        past = pd.Series([s for d, s in self.history.items() if d < today], dtype=float).dropna()
        self.history.setdefault(today, sigma)
        if len(past) < self.ref_min_obs:
            return 1.0
        return calc_vol_multiplier(sigma, float(past.median()), self.cap)


class VolManagedCredit(HedgedCreditBase):
    """Hedged credit book scaled by (running median volatility / current volatility)."""

    name = "credit_vol_managed"

    def __init__(
        self, halflife: float = 20.0, ref_min_obs: int = 20, cap: float | None = None, seed_from_history: bool = True,
        **base_kwargs,
    ):
        super().__init__(**base_kwargs)
        cap = 1.0 / self.base_gross if cap is None else cap
        self.vol_timer = VolTimer(halflife, ref_min_obs, cap, seed_from_history)

    def calc_exposure_multiplier(self, ctx: DecisionContext, hr: pd.DataFrame, credit_w: pd.Series) -> float:
        return self.vol_timer.calc_multiplier(ctx.date, hr, credit_w)


class EarlyStart:
    """Mixin: the risk window expands from MIN_HIST days to its full length, so the book trades from day 20."""

    def __init__(self):
        super().__init__(min_history=MIN_HIST)
        self.full_rw = self.risk_window
        self.warmup = MIN_HIST

    def calc_target_book(self, ctx):
        n = len(self.calc_hedged_history(ctx))
        self.risk_window = max(MIN_HIST, min(self.full_rw, n))
        return super().calc_target_book(ctx)


class EarlyVolManaged(EarlyStart, VolManagedCredit):
    """The vol-managed book with the early start."""


class EarlyBase(EarlyStart, HedgedCreditBase):
    """The unscaled hedged credit book with the early start (benchmark only)."""


# --------------------------------------------------------------------------- residual-reversion overlay
class ResidualReversion(Strategy):
    """Mean reversion of PCA-factor residuals (Avellaneda & Lee, 2010), hedged to factor and DV01 neutrality."""

    name = "residual_reversion"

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
        hedge_tickers: tuple[str, ...] = ("IEF", "TLT", "LQD", "HYG", "EMB", "MUB"),
        min_trade_usd: float = 250_000.0,
        rebalance_band: float = 0.20,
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
        self.min_trade_usd = min_trade_usd
        self.rebalance_band = rebalance_band
        self.warmup = pca_window + 1  # total_return row 0 is NaN
        self._hedge_syms: pd.Index | None = None
        self._state: dict[str, int] = {}  # +1 long / -1 short, driven only by past s-scores

    def _get_eligible_names(self, ctx: DecisionContext, R: pd.DataFrame):
        """Names with history, liquidity, a usable DV01 and enough volatility, from inputs through T-1."""
        adv = (ctx.get_history("close", self.adv_days) * ctx.get_history("volume", self.adv_days)).median()
        risk_h = ctx.get_history("dv01", 5).ffill().iloc[-1] / ctx.get_history("close", 5).ffill().iloc[-1]
        vol = R.iloc[-self.resid_window:].std() * math.sqrt(252)
        elig = ctx.get_universe(self.pca_window)
        mask = (
            (R[elig].notna().mean() >= 0.95)
            & (adv.reindex(elig) >= self.min_adv)
            & np.isfinite(risk_h.reindex(elig))
            & (vol.reindex(elig) >= self.min_vol)
        )
        names = elig[mask.to_numpy()]
        return names, adv.reindex(names), risk_h.reindex(names)

    def _calc_residual_scores(self, ctx: DecisionContext) -> dict | None:
        W, L = self.pca_window, self.resid_window
        R = ctx.get_history("total_return", W)
        if len(R) < W:
            return None
        names, adv, risk = self._get_eligible_names(ctx, R)
        if len(names) < max(20, 3 * self.n_factors):
            return None

        # factors: top principal components of the return correlation matrix, as eigenportfolios
        Rn = R[names].fillna(0.0).to_numpy()
        mu, sd = Rn.mean(0), Rn.std(0, ddof=1)
        Z = (Rn - mu) / sd
        corr = Z.T @ Z / (W - 1)
        evals, evecs = np.linalg.eigh(corr)
        top = np.argsort(evals)[::-1][: self.n_factors]
        Q = evecs[:, top] / sd[:, None]
        F = Rn @ Q

        # residuals of each ETF on the factors over the last L days, accumulated
        XL = np.column_stack([np.ones(L), F[-L:]])
        coef, *_ = np.linalg.lstsq(XL, Rn[-L:], rcond=None)
        beta = coef[1:].T
        X = (Rn[-L:] - XL @ coef).cumsum(axis=0)

        # AR(1) fit of the cumulative residual; s-score = distance from its mean in equilibrium std
        x0, x1 = X[:-1], X[1:]
        x0m, x1m = x0.mean(0), x1.mean(0)
        b = ((x0 - x0m) * (x1 - x1m)).sum(0) / ((x0 - x0m) ** 2).sum(0)
        a = x1m - b * x0m
        zeta = x1 - a - b * x0
        with np.errstate(invalid="ignore", divide="ignore"):
            tau = -1.0 / np.log(b)  # mean-reversion time in days
            m = a / (1 - b)
            s_eq = np.sqrt(zeta.var(0, ddof=1) / (1 - b ** 2))
            s = (X[-1] - m) / s_eq
        ok = (b > 0) & (b < 1) & (tau <= self.max_reversion_days) & np.isfinite(s_eq) & (s_eq > 0)
        return {
            "names": names,
            "s": pd.Series(np.where(ok, s, np.nan), index=names),
            "beta": pd.DataFrame(beta, index=names),
            "risk": risk,
            "adv": adv,
        }

    def _update_state(self, s: pd.Series) -> dict[str, int]:
        """Open long below -entry, short above +entry; close a long above -exit_long, a short below exit_short."""
        new_state: dict[str, int] = {}
        for sym in s.index:
            prev = self._state.get(sym, 0)
            z = s[sym]
            if not np.isfinite(z):  # failed the AR(1) fit: exit
                continue
            if prev == 0:
                st = 1 if z < -self.entry else (-1 if z > self.entry else 0)
            elif prev == 1:
                st = 0 if z > -self.exit_long else 1
            else:
                st = 0 if z < self.exit_short else -1
            if st:
                new_state[sym] = st
        self._state = new_state
        return new_state

    def generate_targets(self, ctx: DecisionContext) -> pd.Series:
        out = self._calc_residual_scores(ctx)
        if out is None:
            return pd.Series(np.nan, index=ctx.symbols)  # hold whatever we have
        names = out["names"]
        if self._hedge_syms is None:
            self._hedge_syms = pd.Index([ctx.get_symbol(t) for t in self.hedge_tickers])
        hedge = self._hedge_syms.intersection(names)
        new_state = self._update_state(out["s"].drop(hedge))  # hedge ETFs are never alpha names

        # alpha book: equal $ per name, capped by a share of gross and of the name's median $ volume
        G = ctx.config.gmv_target
        cap = np.minimum(self.max_name_frac * G, self.max_adv_frac * out["adv"])
        d = pd.Series({k: v * cap[k] for k, v in new_state.items()}, dtype=float).reindex(names).fillna(0.0)

        # hedge: minimum-norm position in the hedge ETFs that offsets every factor exposure and the DV01
        A = pd.concat([out["beta"], out["risk"].rename("dv01")], axis=1)
        expo = A.T @ d
        AH = A.loc[hedge].to_numpy()
        h = -AH @ np.linalg.pinv(AH.T @ AH, rcond=1e-10) @ expo.to_numpy()
        dollars = d.add(pd.Series(h, index=hedge), fill_value=0.0)
        gross = dollars.abs().sum()
        if gross > G:
            dollars *= G / gross

        # skip small resizes of an existing position on the same side
        targets = ctx.calc_shares_from_weights(dollars / G)
        px = ctx.price
        cur = ctx.positions
        delta_usd = (targets - cur).abs() * px
        same_side = (np.sign(targets) == np.sign(cur)) & (cur != 0)
        small = same_side & ((delta_usd < self.min_trade_usd) | (delta_usd < self.rebalance_band * (cur * px).abs()))
        return targets.where(~small, np.nan)


class EarlyOverlay(ResidualReversion):
    """Residual reversion with PCA / residual windows expanding from 40 days."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.full_w, self.full_l = self.pca_window, self.resid_window
        self.warmup = 41

    def _calc_residual_scores(self, ctx):
        n = ctx.n_history
        self.pca_window = max(40, min(self.full_w, n))
        self.resid_window = min(self.full_l, self.pca_window)
        return super()._calc_residual_scores(ctx)


class OverlayStrategy:
    """The overlay as weights of the gross target; a NaN (hold) target keeps the strategy's own last weight."""

    def __init__(self):
        self.strategy = EarlyOverlay(pca_window=126, resid_window=60, n_factors=1, entry=1.25, exit_long=0.0,
                                     exit_short=0.0, min_trade_usd=0.0, rebalance_band=0.0)
        self.warmup = self.strategy.warmup
        self._prev: pd.Series | None = None

    def calc_target_weights(self, ctx: DecisionContext) -> pd.Series:
        w = self.strategy.generate_targets(ctx) * ctx.price / ctx.config.gmv_target
        if self._prev is not None:
            w = w.fillna(self._prev.reindex(w.index))
        self._prev = w.fillna(0.0)
        return self._prev


# --------------------------------------------------------------------------- precomputed books
class PrecomputedStrategy:
    """Hands precomputed weights (symbol columns) to the book; row T must be known at the day-T decision."""

    warmup = 0

    def __init__(self, weights: pd.DataFrame):
        self.W = weights

    def calc_target_weights(self, ctx: DecisionContext) -> pd.Series:
        return self.W.loc[ctx.date] if ctx.date in self.W.index else pd.Series(dtype=float)


def calc_anchor_dollars(dur: pd.DataFrame, anch: list[str]) -> np.ndarray:
    """[date, ticker, anchor]: $ of each Treasury anchor shorted per $1 of the fund; row T uses T-1 durations."""
    dl = dur.ffill().shift(1)
    xa, di = dl[anch].to_numpy(), dl.to_numpy()
    out = np.full(di.shape + (len(anch),), np.nan)
    for i in range(len(dl)):
        if np.isfinite(xa[i]).all():
            o = np.argsort(xa[i])
            xs = xa[i][o]
            for k in range(len(anch)):
                e = np.zeros(len(anch))
                e[k] = 1.0
                out[i][:, o[k]] = di[i] * np.interp(di[i], xs, e) / xs[k]
    return out


def calc_unit_gross_weights(w: pd.DataFrame) -> pd.DataFrame:
    g = w.abs().sum(axis=1)
    return w.div(g.where(g > 0), axis=0).fillna(0.0)


def calc_carried_rank_weights(sig: pd.DataFrame, cols: list[str], min_obs: int = 5):
    """Zero-sum rank weights with sum |w| = 1, and the first date with a book."""
    s = sig[cols].ffill(limit=CARRY_DAYS)  # carry the signal, then re-rank every fund
    r = s.rank(axis=1)
    r = r.sub(r.mean(axis=1), axis=0)
    w = r.div(r.abs().sum(axis=1).where(s.notna().sum(axis=1) >= min_obs), axis=0)
    first = w.dropna(how="all").index.min()
    w = w.where(w.notna().any(axis=1)).ffill()  # too few funds: keep the whole previous book
    return w.fillna(0.0), first


def create_precomputed_strategy_weights(
    market: MarketData, panels: Panels, ig_hazard_edges_df: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Daily target weights (symbol columns, fund legs plus Treasury hedge legs) of the four precomputed books."""
    dur, gs, ttm = panels.get_analytic("duration"), panels.get_analytic("gspread"), panels.get_analytic("avgttm")
    anch = list(HEDGE_ANCHORS)
    hy, ig = get_tickers_in_bucket(panels.tickers, "HY"), get_tickers_in_bucket(panels.tickers, "IG")
    tick_idx = {t: i for i, t in enumerate(dur.columns)}
    dlag = dur.ffill().shift(1)
    H = calc_anchor_dollars(dur, anch)

    def add_treasury_hedge(w):
        Hn = np.nan_to_num(H[:, [tick_idx[c] for c in w.columns], :])
        hp = pd.DataFrame(-(w.to_numpy()[:, :, None] * Hn).sum(axis=1), index=w.index, columns=anch)
        return pd.concat([w, hp], axis=1)

    def calc_cross_sectional_weights(sig, cols, h, per_dur=False):
        """Cross-sectional book: rank weights averaged over the last h days (signals in `sig` are already lagged)."""
        w0, first = calc_carried_rank_weights(sig, cols)
        w = w0.rolling(h, min_periods=1).mean()
        if per_dur:
            w = (w / dlag[cols]).fillna(0.0)
        w = calc_unit_gross_weights(w)
        w.loc[w.index < first] = 0.0
        return add_treasury_hedge(w)

    def calc_pair_position(leg):
        """Position in (leg - HYG): z-score of the log implied-hazard gap, lagged a day, clipped at +/-3, over 3."""
        gap = calc_log_hazard_gap(gs[leg], gs["HYG"], RECOVERY[panels.bucket[leg]], RECOVERY["HY"])
        return calc_trailing_zscore(gap, 120, 40).shift(1).ffill(limit=CARRY_DAYS).clip(-3, 3) / 3.0

    def calc_loan_pair_weights(h):
        w = pd.DataFrame({leg: calc_pair_position(leg).fillna(0.0).rolling(h, min_periods=1).mean()
                          for leg in ("BKLN", "SRLN")})
        w["HYG"] = -w.sum(axis=1)
        return add_treasury_hedge(w)

    fit_ig = calibrate_spread_curve(panels, ig, 3.0, 3)
    roll_ig = calc_rolldown_pct(fit_ig, ttm[ig], dur[ig])
    books = {
        "loans60": calc_loan_pair_weights(60),
        "hyedge60": calc_cross_sectional_weights(calibrate_spread_curve(panels, hy, 1.0, 2).edges.shift(1), hy, 60),
        "igcarry20": calc_cross_sectional_weights(((gs[ig] / 100 + roll_ig) / dur[ig]).shift(1), ig, 20, per_dur=True),
        "iggap20": calc_cross_sectional_weights(ig_hazard_edges_df.shift(1), ig, 20),
    }
    return {b: w.rename(columns={t: market.get_symbol(t) for t in w.columns}) for b, w in books.items()}


# --------------------------------------------------------------------------- the book
class TeamBook(Strategy):
    """Equal-gross, net-scaled sum of the strategies, traded as one book with one no-trade band."""

    name = "team_book"

    def __init__(self, strategies: dict, net_target: float = 54e6, reweight_days: int = 5, scale_window: int = 20,
                 max_scale: float = 2.0, band: float = 0.10, min_live_days: int = 20):
        self.strategies = strategies  # name -> object with calc_target_weights(ctx)
        self.names = tuple(strategies)
        self.net_target, self.reweight_days = net_target, reweight_days
        self.scale_window, self.max_scale = scale_window, max_scale
        self.band, self.min_live_days = band, min_live_days
        self._gross_hist: dict[str, list[float]] = {k: [] for k in self.names}
        self._net_hist: list[float] = []
        self._mult = pd.Series(0.0, index=list(self.names))
        self._live: tuple = ()
        self.diagnostics: list[dict] = []
        self.weight_history: dict[pd.Timestamp, pd.DataFrame] = {}  # date -> symbols x strategies (sized weights)

    def calc_strategy_weights(self, ctx: DecisionContext) -> pd.DataFrame:
        G = ctx.config.gmv_target
        native = {}
        for k, s in self.strategies.items():  # every strategy runs every day: they keep state
            w = pd.Series(dtype=float) if ctx.n_history < int(getattr(s, "warmup", 0)) else s.calc_target_weights(ctx)
            native[k] = pd.Series(w, dtype=float).reindex(ctx.symbols).fillna(0.0)

        # equal gross across strategies that have held positions on min_live_days days (all started ones until then)
        started = tuple(k for k in self.names if self._gross_hist[k])
        live = tuple(k for k in started if len(self._gross_hist[k]) >= self.min_live_days) or started
        if live and (live != self._live or ctx.n_history % self.reweight_days == 0):
            g = pd.Series({k: np.median(self._gross_hist[k]) for k in live})
            self._mult = (1.0 / len(live) / g).reindex(list(self.names)).fillna(0.0)
            self._live = live
        unscaled = pd.DataFrame({k: native[k] * self._mult[k] for k in self.names}, index=ctx.symbols)

        # net scaling: use the gross that netting frees, judged on the previous days only
        recent = [x for x in self._net_hist[-self.scale_window:] if x > 0]
        scale = 1.0
        if len(recent) >= 5:
            scale = min(self.max_scale, self.net_target / G / np.mean(recent))

        for k in self.names:
            gk = float(native[k].abs().sum())
            if gk > 0:
                self._gross_hist[k].append(gk)
        net = float(unscaled.sum(axis=1).abs().sum())
        if net > 0:
            self._net_hist.append(net)

        sw = unscaled * scale
        self.weight_history[ctx.date] = sw.loc[(sw != 0).any(axis=1)]
        self.diagnostics.append({
            "date": ctx.date, "scale": scale, "gross_pre_net": float(sw.abs().sum().sum() * G),
            "gross_net": float(sw.sum(axis=1).abs().sum() * G),
            **{f"mult_{k}": float(self._mult[k] * scale) for k in self.names},
            **{f"gross_{k}": float(sw[k].abs().sum() * G) for k in self.names},
        })
        return sw

    def generate_targets(self, ctx: DecisionContext) -> pd.Series:
        total = self.calc_strategy_weights(ctx).sum(axis=1)  # shared legs net before trading
        return calc_targets_with_band(ctx, total[total != 0], self.band)

    def get_diagnostics_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.diagnostics).set_index("date")
