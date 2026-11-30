"""Rates-hedged credit book: the shared base for the volatility-managed strategy and a sleeve of the combined book.

Base book at decision date T (all inputs are EOD data through T-1):
  * Long a basket of liquid credit ETFs, risk-weighted: dollars proportional to 1 / trailing volatility of
    each fund's rates-hedged return, so each fund contributes about the same risk.
  * Each credit position is hedged with a short in the two Treasury ETFs whose durations bracket the fund's
    duration (flat beyond the shortest and longest anchor), so the book carries credit spread risk, not
    rates risk. `treasury_hedge` is the position version of `src.research.panels.rates_return`; the audit
    scripts compute the same positions in `scripts/audit/common.py::anchor_dollars`, which cannot be imported
    from `src` (it loads all the data on import). Hedged returns come from `src.research.panels.hedged_return`.
  * Gross (credit + hedge legs) = `base_gross` x exposure_multiplier(ctx) x config.gmv_target, capped at 1x.
    The base class uses a multiplier of 1; the timing strategies override `exposure_multiplier`.
  * Rebalance band: if the new book differs from the current one by less than `band` (L1 distance relative
    to the new book's gross), every target is NaN, which the engine reads as "hold". This keeps turnover
    and commission down.

The hedged book has roughly zero net dollars, so the project-formula Sharpe and the Sharpe net of financing
are close for every strategy built on it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.context import DecisionContext
from src.research.panels import hedged_return
from src.research.universe import HEDGE_ANCHORS
from src.strategies.base import Strategy, register

# Liquid credit ETFs with complete corporate-action records (docs/data_gap.md) and options/spread data.
CREDIT_TICKERS: tuple[str, ...] = ("HYG", "JNK", "USHY", "BKLN", "SRLN", "LQD", "VCIT", "EMB")
# Floating-rate loan funds: the duration field (~3.6) is not their rates duration. A loan resets about
# quarterly, so the rates hedge uses 0.25 years (the results audit, section 2.3, shows both choices).
DURATION_OVERRIDE: dict[str, float] = {"BKLN": 0.25, "SRLN": 0.25}

def treasury_hedge(credit_dollars: pd.Series, duration: pd.Series, anchor_duration: pd.Series) -> pd.Series:
    """Treasury ETF dollars that offset the rates risk of `credit_dollars` (indexed by ticker).

    A fund of duration D between anchors a and b (D_a <= D <= D_b) is hedged with
    -$ x D x lam / D_a in a and -$ x D x (1 - lam) / D_b in b, lam = (D_b - D) / (D_b - D_a),
    so the hedge DV01 equals the fund's DV01. Beyond the anchor range the nearest anchor takes all of it.
    Funds with a missing duration get no hedge.
    """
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


def l1_change(new: pd.Series, current: pd.Series) -> float:
    """Sum |new - current| over the union of names, relative to sum |new| (inf if new is empty)."""
    idx = new.index.union(current.index)
    a, b = new.reindex(idx).fillna(0.0), current.reindex(idx).fillna(0.0)
    gross = float(a.abs().sum())
    return float((a - b).abs().sum()) / gross if gross > 0 else np.inf

@register("credit_base")
class HedgedCreditBase(Strategy):
    """Risk-weighted long credit basket, rates-hedged with Treasury ETFs. No timing (multiplier = 1)."""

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
        self._hr = pd.DataFrame()  # cache: hedged returns by date (rows never change once computed)
        self.last_multiplier = 1.0

    def _symbols(self, ctx: DecisionContext) -> dict[str, str]:
        if self._sym is None:
            sym = {}
            for t in self.credit + self.anchors:
                try:
                    sym[t] = ctx.symbol_for(t)
                except KeyError:
                    continue
            self._sym = sym
        return self._sym

    def _panel(self, ctx: DecisionContext, field: str, lookback: int) -> pd.DataFrame:
        sym = self._symbols(ctx)
        h = ctx.history(field, lookback)
        cols = {t: s for t, s in sym.items() if s in h.columns}
        out = h[list(cols.values())]
        out.columns = list(cols.keys())
        return out

    def durations(self, ctx: DecisionContext, lookback: int) -> pd.DataFrame:
        dur = self._panel(ctx, "duration", lookback)
        for t, d in self.duration_override.items():
            if t in dur.columns:
                dur[t] = d
        return dur

    def hedged_history(self, ctx: DecisionContext) -> pd.DataFrame:
        """Hedged returns of the credit funds for the last `lookback` dates before T (cached by date).

        Uses the research library's `hedged_return` (same interpolation as the audit). It lags durations one
        row inside the window it is given, so the window starts one row before the first new date (taken from
        the longer duration history; that row's own output is discarded). Only new dates are computed.
        """
        ret = self._panel(ctx, "total_return", self.lookback)
        dur = self.durations(ctx, self.lookback + 30).ffill()
        credit = [t for t in self.credit if t in ret.columns]
        anchors = [t for t in self.anchors if t in ret.columns]
        new_dates = ret.index.difference(self._hr.index)
        if len(new_dates) and credit and anchors:
            cols = credit + anchors
            pos = dur.index.get_loc(new_dates[0])
            window = dur.index[max(0, pos - 1):]
            fresh = hedged_return(ret.reindex(window)[cols], dur.reindex(window)[cols], anchors=tuple(anchors))
            fresh = fresh.loc[new_dates, credit]
            self._hr = fresh if self._hr.empty else pd.concat([self._hr, fresh]).sort_index()
            self._hr = self._hr.iloc[-(self.lookback + 5):]
        return self._hr.loc[self._hr.index < ctx.date].reindex(columns=credit)

    def credit_weights(self, ctx: DecisionContext, hr: pd.DataFrame) -> pd.Series:
        """Credit dollars per $1 of credit gross: proportional to 1 / trailing hedged-return volatility."""
        sym = self._symbols(ctx)
        uni = set(ctx.universe(self.min_history))
        live = [t for t in hr.columns if sym.get(t) in uni]
        vol = hr[live].iloc[-self.risk_window:].std(ddof=1)
        vol = vol[(vol > 0) & np.isfinite(vol)]
        if vol.empty:
            return pd.Series(dtype=float)
        inv = 1.0 / vol
        return inv / inv.sum()

    def base_book(self, ctx: DecisionContext, hr: pd.DataFrame) -> pd.Series:
        """Credit + hedge weights by ticker, scaled to sum |w| = 1."""
        w = self.credit_weights(ctx, hr)
        if w.empty:
            return w
        sym = self._symbols(ctx)
        uni = set(ctx.universe(self.min_history))
        anchors = [t for t in self.anchors if sym.get(t) in uni]
        dur = self.durations(ctx, 30).ffill().iloc[-1]
        hedge = treasury_hedge(w, dur, dur.reindex(anchors))
        book = pd.concat([w, hedge]).groupby(level=0).sum()
        book = book[book != 0]
        return book / book.abs().sum()

    def exposure_multiplier(self, ctx: DecisionContext, hr: pd.DataFrame, credit_w: pd.Series) -> float:
        """Scale on the base gross. Overridden by the timing strategies."""
        return 1.0

    def target_book(self, ctx: DecisionContext) -> pd.Series:
        """Weights by ticker as fractions of config.gmv_target (sum |w| <= 1)."""
        hr = self.hedged_history(ctx)
        if len(hr) < self.risk_window:
            return pd.Series(dtype=float)
        book = self.base_book(ctx, hr)
        if book.empty:
            return book
        credit_w = self.credit_weights(ctx, hr)
        m = float(self.exposure_multiplier(ctx, hr, credit_w))
        self.last_multiplier = m
        gross = min(1.0, max(0.0, self.base_gross * m))
        return book * gross

    def target_weights(self, ctx: DecisionContext) -> pd.Series:
        """The target book by symbol, as fractions of config.gmv_target, before the rebalance band.
        This is what `CombinedBook` reads when the strategy is used as a sleeve."""
        sym = self._symbols(ctx)
        return pd.Series({sym[t]: w for t, w in self.target_book(ctx).items()}, dtype=float)

    def generate_targets(self, ctx: DecisionContext) -> pd.Series:
        new_w = self.target_weights(ctx)
        price = ctx.price
        cur_w = (ctx.positions * price / ctx.config.gmv_target).fillna(0.0)
        cur_w = cur_w[cur_w != 0]
        if len(cur_w) and len(new_w) and l1_change(new_w, cur_w) < self.band:
            return pd.Series(np.nan, index=ctx.symbols)  # inside the band: hold everything
        return ctx.weights_to_shares(new_w)
