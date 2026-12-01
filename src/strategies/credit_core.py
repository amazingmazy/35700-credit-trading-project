"""Value-tilted credit core + duration dial + residual-reversion overlay, and the final `credit_rv` strategy.

Final strategy (registered as "credit_rv", docs/credit_rv_strategy.md): the core fully DV01-hedged plus the
1-factor overlay, combined by EqualRiskBook (overlay sized to the core's trailing one-quarter volatility).
The components below are also registered on their own for comparison.

Design (reports/lit_review_duration_timing.md, parameters fixed before any backtest):

  CORE (ValueCreditCore), rebalanced on the first trading day of each month
    * Universe: credit ETFs whose own spread (yield minus the Treasury curve at the same duration)
      is >= 50bp, with duration 1-15y, 60-day median $ volume >= $10MM, 252 days of history, and
      not a local-currency EM fund.
    * Value = own spread / volatility of the rate-hedged return (spread per unit of credit risk),
      in the spirit of Correia, Richardson & Tuna (2012) and Israel, Palhares & Richardson (2018).
    * Weights: equal weight x (1 + 0.5 x value score in [-1, 1]), capped at 8% per name and 10% of
      the name's 60-day median $ volume.

  DURATION DIAL (DurationDial), same monthly schedule; mode="dial" or a fixed hedge fraction
    * trend = mean of sign(excess return of long Treasuries over T-bills) over 21/63/126/252 days
      (Moskowitz, Ooi & Pedersen 2012; Durham 2015)
    * carry = clip((long Treasury yield - T-bill yield) / 1%, -1, 1)
      (Koijen et al. 2018; Fama & Bliss 1987)
    * value = clip((TIPS real yield - 1%) / 1%, -1, 1)
      (Cieslak & Povala 2015; Brooks & Moskowitz 2017)
    * dial = mean(trend, carry, value). The core keeps a fraction f = 0.5 + 0.5 x dial of its DV01;
      the rest is hedged by shorting the two Treasury ETFs that bracket the core's duration.

  OVERLAY: ResidualReversion with the walk-forward-selected settings and a stable hedge.

Treasury curve points are medians across fund families in each maturity bucket, because single
ETFs have bad yield prints (e.g. SCHO 10.1% in Oct 2023).

All inputs come from the DecisionContext (EOD rows <= T-1, 3PM prices of T, static symbology).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.context import DecisionContext
from src.strategies.base import Strategy, register
from src.strategies.residual_reversion import ResidualReversion

TSY_BUCKETS: dict[str, tuple[str, ...]] = {
    "cash": ("BIL", "SGOV", "SHV", "GBIL"),
    "short": ("SHY", "VGSH", "SCHO", "SPTS"),
    "inter": ("IEI", "VGIT", "SCHR", "SPTI"),
    "ten": ("IEF",),
    "long": ("TLT", "VGLT", "SPTL", "SCHQ"),
}
TIPS = ("TIP", "SCHP", "SPIP")
HEDGE_TICKERS = ("SHY", "IEI", "IEF", "TLT")
EXCLUDE_NAME_WORDS = ("LOCAL", "CCY")

OVERLAY_DEFAULTS = dict(entry=2.25, exit_long=0.0, exit_short=0.0, use_3pm=False, hedge_tolerance=0.25)


# ---------------------------------------------------------------------------- helpers
_SYMBOL_CACHE: dict[tuple[int, str], tuple[pd.Index, str | None]] = {}


def _symbol(ctx: DecisionContext, ticker: str) -> str | None:
    """Ticker -> symbol, cached per market (static reference data). The cache keeps a reference to the market's
    symbol index and checks identity, so an id reused by a later market can never return a stale symbol."""
    key = (id(ctx.symbols), ticker)
    hit = _SYMBOL_CACHE.get(key)
    if hit is None or hit[0] is not ctx.symbols:
        try:
            sym = ctx.symbol_for(ticker)
        except KeyError:
            sym = None
        hit = (ctx.symbols, sym)
        _SYMBOL_CACHE[key] = hit
    return hit[1]


def symbols_for(ctx: DecisionContext, tickers) -> list[str]:
    return [s for s in (_symbol(ctx, t) for t in tickers) if s is not None]


def treasury_curve(ctx: DecisionContext, lookback: int = 5) -> pd.DataFrame:
    """Bucket -> (duration, yield in %), each the median across funds of their recent medians."""
    y = ctx.history("yield", lookback)
    d = ctx.history("duration", lookback)
    rows = {}
    for bucket, tks in TSY_BUCKETS.items():
        s = symbols_for(ctx, tks)
        yy, dd = y[s].median(), d[s].median()
        ok = yy.notna() & dd.notna()
        if ok.any():
            rows[bucket] = {"duration": float(dd[ok].median()), "yield": float(yy[ok].median())}
    return pd.DataFrame(rows).T.sort_values("duration")


def curve_yield(curve: pd.DataFrame, duration: pd.Series) -> pd.Series:
    """Treasury yield interpolated at each duration (flat beyond the ends)."""
    return pd.Series(np.interp(duration.to_numpy(dtype=float), curve["duration"], curve["yield"]),
                     index=duration.index)


def dv01_per_share(ctx: DecisionContext) -> pd.Series:
    """$ per 1bp per share, from the last valid dv01 (YAS_RISK x dv01_scale), as of T-1."""
    return ctx.history("dv01", 5).ffill().iloc[-1] * ctx.config.dv01_scale


class _Monthly:
    """Recompute on the first call of each calendar month."""

    _month: tuple[int, int] | None = None

    def _new_month(self, ctx: DecisionContext) -> bool:
        key = (ctx.date.year, ctx.date.month)
        if key != self._month:
            self._month = key
            return True
        return False


# ---------------------------------------------------------------------------- core
@register("value_credit_core")
class ValueCreditCore(_Monthly, Strategy):
    def __init__(
        self,
        notional: float = 20e6,
        min_adv: float = 10e6,
        adv_days: int = 60,
        min_spread_bp: float = 50.0,
        dur_range: tuple[float, float] = (1.0, 15.0),
        vol_days: int = 252,
        tilt: float = 0.5,
        max_weight: float = 0.08,
        max_adv_frac: float = 0.10,
    ):
        self.notional = notional
        self.min_adv = min_adv
        self.adv_days = adv_days
        self.min_spread_bp = min_spread_bp
        self.dur_range = dur_range
        self.vol_days = vol_days
        self.tilt = tilt
        self.max_weight = max_weight
        self.max_adv_frac = max_adv_frac
        self.warmup = vol_days + 1
        self._target: pd.Series | None = None
        self.dollars = pd.Series(dtype=float)
        self.diagnostics: list[dict] = []

    def _rebalance(self, ctx: DecisionContext) -> None:
        if ctx.n_history < self.vol_days:                                  # not enough history yet
            self._target = pd.Series(0.0, index=ctx.symbols)
            self._month = None                                            # retry on the next call
            return
        sym = ctx.symbology().set_index("symbol")
        names_ok = ~sym.reindex(ctx.symbols)["name"].fillna("").str.upper().str.contains("|".join(EXCLUDE_NAME_WORDS))
        y = ctx.history("yield", 20).median()
        dur = ctx.history("duration", 20).median()
        curve = treasury_curve(ctx)
        own_spread = (y - curve_yield(curve, dur.fillna(0.0))) * 100.0   # bp
        adv = (ctx.history("close", self.adv_days) * ctx.history("volume", self.adv_days)).median()

        R = ctx.history("total_return", self.vol_days)
        ief = _symbol(ctx, "IEF")
        hedged = R.sub(R[ief].to_numpy()[:, None] * (dur / dur[ief]).to_numpy()[None, :], axis=0)
        hvol = hedged.std() * math.sqrt(252)

        uni = ctx.universe(self.vol_days)
        ok = (
            pd.Series(ctx.symbols.isin(uni), index=ctx.symbols)
            & names_ok.to_numpy()
            & (own_spread >= self.min_spread_bp)
            & dur.between(*self.dur_range)
            & (adv >= self.min_adv)
            & (R.notna().mean() >= 0.9)
            & np.isfinite(hvol) & (hvol > 0)
        )
        names = ctx.symbols[ok.to_numpy()]
        if len(names) < 5:
            self._target = pd.Series(0.0, index=ctx.symbols)
            return
        value = own_spread[names] / (hvol[names] * 1e4)                    # bp of spread per bp of vol
        score = 2.0 * (value.rank(pct=True) - 0.5)                        # rank score in (-1, 1]
        w = (1.0 + self.tilt * score).clip(lower=0.0)
        w /= w.sum()
        for _ in range(20):                                               # cap and renormalise
            over = w > self.max_weight
            if not over.any() or over.all():
                break
            excess = (w[over] - self.max_weight).sum()
            w[over] = self.max_weight
            w[~over] += excess * w[~over] / w[~over].sum()
        dollars = np.minimum(self.notional * w, self.max_adv_frac * adv[names])
        px = ctx.price[names]
        self.dollars = dollars
        self._target = (dollars / px).reindex(ctx.symbols).fillna(0.0)
        self.diagnostics.append({
            "date": ctx.date, "n_names": len(names), "invested": float(dollars.sum()),
            "avg_own_spread_bp": float((own_spread[names] * w).sum()),
            "avg_duration": float((dur[names] * w).sum()),
            "top_value": ",".join(value.nlargest(3).index.map(lambda s: sym.loc[s, "ticker"])),
        })

    def generate_targets(self, ctx: DecisionContext) -> pd.Series:
        if self._new_month(ctx) or self._target is None:
            self._rebalance(ctx)
        return self._target

    def dv01_usd(self, ctx: DecisionContext) -> float:
        """Core DV01 in $ per bp at target holdings (longs positive)."""
        if self._target is None:
            return 0.0
        return float((self._target * dv01_per_share(ctx)).fillna(0.0).sum())


# ---------------------------------------------------------------------------- dial
class DurationDial(_Monthly, Strategy):
    """Shorts Treasury ETFs so the core keeps a fraction f of its DV01.

    mode="dial": f = 0.5 + 0.5 x mean(trend, carry, value). A float mode is a fixed f (1 = unhedged).
    """

    def __init__(self, core: ValueCreditCore, mode: str | float = "dial",
                 trend_windows: tuple[int, ...] = (21, 63, 126, 252),
                 carry_scale: float = 1.0, value_anchor: float = 1.0, value_scale: float = 1.0):
        self.core = core
        self.mode = mode
        self.trend_windows = trend_windows
        self.carry_scale = carry_scale
        self.value_anchor = value_anchor
        self.value_scale = value_scale
        # fixed f needs no signal history, only the core's
        self.warmup = max(trend_windows) + 1 if mode == "dial" else int(getattr(core, "warmup", 0))
        self._target: pd.Series | None = None
        self.diagnostics: list[dict] = []

    def signals(self, ctx: DecisionContext) -> dict:
        W = max(self.trend_windows)
        R = ctx.history("total_return", W)
        long_r = R[symbols_for(ctx, TSY_BUCKETS["long"])].median(axis=1)
        cash_r = R[_symbol(ctx, "BIL")].fillna(0.0)
        signs = []
        for w in self.trend_windows:
            ex = (1 + long_r.iloc[-w:].fillna(0.0)).prod() - (1 + cash_r.iloc[-w:]).prod()
            signs.append(float(np.sign(ex)))
        trend = float(np.mean(signs))
        curve = treasury_curve(ctx)
        carry = float(np.clip((curve.loc["long", "yield"] - curve.loc["cash", "yield"]) / self.carry_scale, -1, 1))
        ry = float(ctx.history("yield", 5)[symbols_for(ctx, TIPS)].median().median())
        value = float(np.clip((ry - self.value_anchor) / self.value_scale, -1, 1))
        return {"trend": trend, "carry": carry, "value": value,
                "term_spread": float(curve.loc["long", "yield"] - curve.loc["cash", "yield"]), "real_yield": ry}

    def _rebalance(self, ctx: DecisionContext) -> None:
        sig = self.signals(ctx) if self.mode == "dial" else {}
        dial = float(np.mean([sig["trend"], sig["carry"], sig["value"]])) if sig else float("nan")
        f = float(np.clip(0.5 + 0.5 * dial, 0.0, 1.0)) if self.mode == "dial" else float(self.mode)

        core_dv01 = self.core.dv01_usd(ctx)
        invested = float(self.core.dollars.sum()) if len(self.core.dollars) else 0.0
        target = pd.Series(0.0, index=ctx.symbols)
        hedge_dv01 = (1.0 - f) * core_dv01
        core_dur = core_dv01 / invested * 1e4 if invested > 0 else float("nan")
        if hedge_dv01 > 0 and np.isfinite(core_dur):
            hs = symbols_for(ctx, HEDGE_TICKERS)
            hdur = ctx.history("duration", 5).median()[hs].sort_values()
            per_share = dv01_per_share(ctx)[hdur.index]
            lo = hdur.index[hdur <= core_dur]
            hi = hdur.index[hdur >= core_dur]
            a = lo[-1] if len(lo) else hdur.index[0]
            b = hi[0] if len(hi) else hdur.index[-1]
            frac_b = 0.0 if a == b else float(np.clip((core_dur - hdur[a]) / (hdur[b] - hdur[a]), 0, 1))
            for s, share in ((a, 1 - frac_b), (b, frac_b)):
                if share > 0 and per_share[s] > 0:
                    target[s] -= hedge_dv01 * share / per_share[s]
        self._target = target
        self.diagnostics.append({"date": ctx.date, **sig, "dial": dial, "f": f, "core_dv01": core_dv01,
                                 "core_duration": core_dur, "hedge_dv01": hedge_dv01})

    def generate_targets(self, ctx: DecisionContext) -> pd.Series:
        if self._new_month(ctx) or self._target is None:
            self._rebalance(ctx)
        return self._target


# ---------------------------------------------------------------------------- composite
class CompositeStrategy(Strategy):
    """Sums the share targets of several components into one book.

    Per component: omitted symbol -> 0, NaN -> that component's previous target. Components run in
    order, so a later one may read an earlier one's state (the dial reads the core). A composite-level
    no-trade band skips same-side resizes smaller than max(min_trade_usd, rebalance_band x position).
    warmup = the shortest component warm-up; components that are not ready yet hold nothing.
    signal() comes from the first component that defines one.
    """

    def __init__(self, components: list[Strategy], min_trade_usd: float = 100_000.0,
                 rebalance_band: float = 0.10, weights: list[float] | None = None):
        self.components = components
        self.weights = weights or [1.0] * len(components)
        self.min_trade_usd = min_trade_usd
        self.rebalance_band = rebalance_band
        # Start as soon as the earliest component can trade; a component without enough history yet
        # returns no positions (the core finds no eligible names, the overlay returns NaN -> 0).
        self.warmup = min(int(getattr(c, "warmup", 0)) for c in components)
        self._last: dict[int, pd.Series] = {}

    def generate_targets(self, ctx: DecisionContext) -> pd.Series:
        total = pd.Series(0.0, index=ctx.symbols)
        for k, comp in enumerate(self.components):
            raw = comp.generate_targets(ctx)
            full = pd.Series(0.0, index=ctx.symbols)
            if raw is not None:
                raw = raw[raw.index.isin(ctx.symbols)]
                full.loc[raw.index] = raw.astype(float)
            prev = self._last.get(k, pd.Series(0.0, index=ctx.symbols))
            full = full.fillna(prev)
            self._last[k] = full
            total += self.weights[k] * full
        cur, px = ctx.positions, ctx.price
        delta_usd = (total - cur).abs() * px
        same_side = (np.sign(total) == np.sign(cur)) & (cur != 0)
        small = same_side & ((delta_usd < self.min_trade_usd) | (delta_usd < self.rebalance_band * (cur * px).abs()))
        return total.where(~small, np.nan)

    def signal(self, ctx: DecisionContext) -> pd.Series | None:
        for comp in self.components:
            if type(comp).signal is not Strategy.signal:
                return comp.signal(ctx)
        return None


@register("credit_core_dial")
class CreditCoreDial(CompositeStrategy):
    """Full design: value-tilted credit core + duration dial + residual-reversion overlay.

    hedge: "dial" or a fixed fraction of core DV01 kept (1.0 = unhedged, 0.0 = fully hedged).
    overlay: add the residual-reversion book (stable hedge, walk-forward-selected settings).
    """

    def __init__(self, notional: float = 20e6, hedge: str | float = "dial", overlay: bool = True,
                 overlay_kwargs: dict | None = None, overlay_weight: float = 1.0,
                 extra_overlays: list[tuple[dict, float]] | None = None, **core_kwargs):
        self.core = ValueCreditCore(notional=notional, **core_kwargs)
        self.dial = DurationDial(self.core, mode=hedge)
        comps: list[Strategy] = [self.core, self.dial]
        weights = [1.0, 1.0]
        self.overlay = None
        if overlay:
            kw = {**OVERLAY_DEFAULTS, "min_trade_usd": 0.0, "rebalance_band": 0.0, **(overlay_kwargs or {})}
            self.overlay = ResidualReversion(**kw)
            comps.append(self.overlay)
            weights.append(overlay_weight)
        self.extra_overlays = []
        for kw_extra, wt in extra_overlays or []:
            kw = {**OVERLAY_DEFAULTS, "min_trade_usd": 0.0, "rebalance_band": 0.0, **kw_extra}
            ov = ResidualReversion(**kw)
            self.extra_overlays.append(ov)
            comps.append(ov)
            weights.append(wt)
        super().__init__(comps, weights=weights)

    def __repr__(self) -> str:
        return f"CreditCoreDial(notional={self.core.notional:,.0f}, hedge={self.dial.mode}, overlay={self.overlay is not None})"


# ---------------------------------------------------------------------------- equal-risk book
class EqualRiskBook(Strategy):
    """Several sleeves traded as one book, each sized to the same trailing risk (equal risk contribution).

    sleeves: list of sleeves; a sleeve is a list of components whose share targets are summed (e.g. the core and
    its Treasury hedge). Sleeve 0 is the anchor and is held at weight 1; sleeve k gets

        w_k = sigma_0 / sigma_k

    where sigma is the standard deviation of the sleeve's own daily PnL at weight 1 over the last `risk_window`
    days. That PnL is simulated from the sleeve's own past targets: the targets decided at T-2 earn the total
    return of T-1 (close T-2 to close T-1), so on day T only data through T-1 is used. Until a sleeve has
    `min_obs` days of PnL, or if its sigma is zero, its weight is 1.

    Capacity: the anchor sleeve keeps priority. If the 3PM gross of the weighted book would exceed
    config.gmv_target, the other sleeves are scaled down (never the anchor) until it fits.

    A component's NaN target means "keep that component's previous target"; omitted symbols are 0. A book-level
    no-trade band skips same-side resizes smaller than max(min_trade_usd, rebalance_band x position).
    """

    def __init__(self, sleeves: list[list[Strategy]], risk_window: int = 63, min_obs: int = 20,
                 min_trade_usd: float = 100_000.0, rebalance_band: float = 0.10):
        if len(sleeves) < 1 or any(len(s) == 0 for s in sleeves):
            raise ValueError("EqualRiskBook needs at least one non-empty sleeve")
        self.sleeves = sleeves
        self.risk_window = risk_window
        self.min_obs = min_obs
        self.min_trade_usd = min_trade_usd
        self.rebalance_band = rebalance_band
        self.warmup = min(int(getattr(c, "warmup", 0)) for s in sleeves for c in s)
        self._last: dict[tuple[int, int], np.ndarray] = {}
        self._targets: list[list[np.ndarray]] = []   # unit-weight sleeve targets decided at the last two dates
        self._pnl: list[list[float]] = [[] for _ in sleeves]
        self.diagnostics: list[dict] = []

    # -------------------------------------------------------------- sleeves
    def _sleeve_targets(self, ctx: DecisionContext) -> list[np.ndarray]:
        n = len(ctx.symbols)
        out = []
        for i, sleeve in enumerate(self.sleeves):
            total = np.zeros(n)
            for j, comp in enumerate(sleeve):
                raw = comp.generate_targets(ctx)
                full = np.zeros(n)
                if raw is not None and len(raw):
                    idx = ctx.symbols.get_indexer(raw.index)
                    ok = idx >= 0
                    full[idx[ok]] = raw.to_numpy(dtype=float)[ok]
                prev = self._last.get((i, j), np.zeros(n))
                full = np.where(np.isnan(full), prev, full)
                self._last[(i, j)] = full
                total += full
            out.append(total)
        return out

    def _record_pnl(self, ctx: DecisionContext) -> None:
        """PnL of each unit-weight sleeve over day T-1, from its targets decided at T-2."""
        if len(self._targets) < 2 or ctx.n_history < 2:
            return
        held = self._targets[-2]
        close = ctx.history("close", 2).iloc[0].to_numpy(dtype=float)               # close of T-2
        ret = ctx.eod_row("total_return", lag=1).fillna(0.0).to_numpy(dtype=float)   # close T-2 -> close T-1
        for k in range(len(self.sleeves)):
            self._pnl[k].append(float(np.nansum(held[k] * close * ret)))

    def weights(self) -> np.ndarray:
        sig = []
        for p in self._pnl:
            x = np.asarray(p[-self.risk_window:], dtype=float)
            sig.append(float(x.std(ddof=1)) if len(x) >= self.min_obs else np.nan)
        w = np.ones(len(self.sleeves))
        for k in range(1, len(self.sleeves)):
            if np.isfinite(sig[0]) and np.isfinite(sig[k]) and sig[k] > 0 and sig[0] > 0:
                w[k] = sig[0] / sig[k]
        self._last_sigma = sig
        return w

    # -------------------------------------------------------------- interface
    def generate_targets(self, ctx: DecisionContext) -> pd.Series:
        self._record_pnl(ctx)
        unit = self._sleeve_targets(ctx)
        self._targets = (self._targets + [unit])[-2:]
        w = self.weights()

        px = np.nan_to_num(ctx.price.to_numpy(dtype=float))
        anchor = unit[0]
        others = np.zeros_like(anchor)
        for k in range(1, len(unit)):
            others += w[k] * unit[k]
        G = ctx.config.gmv_target
        cap_scale = 1.0
        if np.abs(anchor + others) @ px > G and np.abs(others) @ px > 0:
            lo, hi = 0.0, 1.0                                      # largest s with gross(anchor + s * others) <= G
            for _ in range(30):
                mid = (lo + hi) / 2
                if np.abs(anchor + mid * others) @ px <= G:
                    lo = mid
                else:
                    hi = mid
            cap_scale = lo
        total = anchor + cap_scale * others

        self.diagnostics.append({"date": ctx.date, **{f"w{k}": float(w[k]) for k in range(len(w))},
                                 **{f"sigma{k}": s for k, s in enumerate(self._last_sigma)},
                                 "capacity_scale": cap_scale, "gross_3pm": float(np.abs(total) @ px)})

        cur = ctx.positions.to_numpy(dtype=float)
        delta_usd = np.abs(total - cur) * px
        same_side = (np.sign(total) == np.sign(cur)) & (cur != 0)
        small = same_side & ((delta_usd < self.min_trade_usd) | (delta_usd < self.rebalance_band * np.abs(cur * px)))
        return pd.Series(np.where(small, np.nan, total), index=ctx.symbols)

    def signal(self, ctx: DecisionContext) -> pd.Series | None:
        for sleeve in self.sleeves:
            for comp in sleeve:
                if type(comp).signal is not Strategy.signal:
                    return comp.signal(ctx)
        return None


# ---------------------------------------------------------------------------- final strategy
QUARTER = 63  # trading days: the single estimation horizon (docs/credit_rv_strategy.md, section 3)


@register("credit_rv")
class CreditRV(EqualRiskBook):
    """Rates-hedged value credit core + rates-neutral credit mean-reversion overlay, equal-risk weighted.

    * Core: ValueCreditCore, $10MM (1x capital), credit ETFs with own spread >= 50bp, value tilt 1, one-quarter
      volatility window, monthly rebalance; DV01 fully hedged with the bracketing Treasury ETFs.
    * Overlay: ResidualReversion with 1 PCA factor (the rates level; 126-day PCA window), Avellaneda-Lee 60-day
      residual window and entry |s| > 1.25, exit at the mean, no 3PM update.
    * Weighting: the overlay is sized each day so its trailing one-quarter volatility equals the core's.
    """

    def __init__(self, core_notional: float = 10e6, entry: float = 1.25, n_factors: int = 1,
                 risk_window: int = QUARTER):
        self.core = ValueCreditCore(notional=core_notional, vol_days=QUARTER, adv_days=QUARTER, tilt=1.0,
                                    min_spread_bp=50.0)
        self.hedge = DurationDial(self.core, mode=0.0)
        self.overlay = ResidualReversion(pca_window=126, resid_window=60, n_factors=n_factors, entry=entry,
                                         exit_long=0.0, exit_short=0.0, use_3pm=False, hedge_tolerance=None,
                                         min_trade_usd=0.0, rebalance_band=0.0)
        super().__init__([[self.core, self.hedge], [self.overlay]], risk_window=risk_window)

    def __repr__(self) -> str:
        return f"CreditRV(core={self.core.notional:,.0f}, factors={self.overlay.n_factors}, entry={self.overlay.entry})"
