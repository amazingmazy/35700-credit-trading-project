"""TeamBook: the team's committed strategy set, traded as ONE book.

Sleeves
  vol_managed   Tanvi's vol-managed hedged credit (VolManagedCredit). Its 40-day risk window expands from 20 days,
                so it can trade from early February 2020 instead of waiting 40 days.
  overlay       our residual-reversion overlay (ResidualReversion, 1 factor, entry z 1.25). Its PCA / residual
                windows expand from 40 days to 126 / 60.
  loans60       Michael: bank loans (BKLN, SRLN) vs HYG on the implied-hazard gap, 60-day hold.
  hyedge60      Michael: HY curve edge (Nelson-Siegel residual), 60-day hold.
  igcarry20     Michael: IG carry + roll-down per unit duration, 20-day hold.
  iggap20       Michael: IG curve edge, 20-day hold.
  nav60         Michael: NAV discount, within bucket, 60-day hold.
  Every Michael book is duration-hedged with the five Treasury anchors.

Sizing (equal gross, then net-scaled)
  1. Each sleeve returns its own target weights w_k (fractions of the $57MM gross target).
  2. Every `reweight_days` trading days, and whenever a sleeve goes live, each live sleeve gets the same share of
     gross: multiplier m_k = (1 / n_live) / g_k, where g_k is the median of that sleeve's own gross (sum |w_k|) on
     the days before the decision on which it held anything. No returns, vols or correlations are estimated.
     A sleeve is live once it has held positions on `min_live_days` days (a seasoning period, so g_k is not a
     one-day number); before any sleeve is seasoned, every sleeve that has started is used.
  3. The sleeves are summed, so shared legs (HYG, the Treasury hedges) net before trading. Netting leaves about a
     third of the gross budget unused, so the book is scaled by net_target / (average netted gross of the
     unscaled book over the previous `scale_window` days), capped at `max_scale`.
  4. One `band` L1 no-trade band applies to the combined book (CombinedBook). The engine then applies its gross
     check, the 3% volume cap, commissions and distributions.

Michael's books are precomputed once from the market the backtest runs on (pass market=..., main.py does this).
Every row uses data through T-1 only (signals are lagged a day, hedge ratios use T-1 durations);
tests/test_team_book.py checks this by rebuilding the weights from data that is scrambled on T and ends at T. Their research scale constants are dropped: equal-gross sizing divides each
sleeve by its own gross, so a constant scale cancels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.context import DecisionContext
from src.strategies.base import register
from src.strategies.combined import CombinedBook
from src.strategies.residual_reversion import ResidualReversion
from src.strategies.vol_managed import VolManagedCredit

MIN_HIST = 20                 # days of history before the vol-managed book may trade
CARRY_DAYS = 10               # a missing Michael signal is carried forward for at most this many days
MICHAEL_BOOKS = ("loans60", "hyedge60", "igcarry20", "iggap20", "nav60")
SLEEVES = ("vol_managed", "overlay") + MICHAEL_BOOKS


# ============================================================================ sleeves
class EarlyVolManaged(VolManagedCredit):
    """Tanvi's book with its risk window expanding from MIN_HIST days to its full length."""

    def __init__(self, **kw):
        super().__init__(min_history=MIN_HIST, **kw)
        self.full_rw = self.risk_window
        self.warmup = MIN_HIST

    def target_book(self, ctx):
        n = len(self.hedged_history(ctx))
        self.risk_window = max(MIN_HIST, min(self.full_rw, n))
        return super().target_book(ctx)


class EarlyOverlay(ResidualReversion):
    """Residual-reversion overlay with PCA / residual windows expanding from 40 days."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.full_w, self.full_l = self.pca_window, self.resid_window
        self.warmup = 41

    def _compute(self, ctx):
        n = ctx.n_history
        self.pca_window = max(40, min(self.full_w, n))
        self.resid_window = min(self.full_l, self.pca_window)
        return super()._compute(ctx)


class OverlaySleeve:
    """The overlay as a weight sleeve: share targets -> fractions of the gross target. Where the overlay holds a
    name (NaN target: no clean 3PM print), the sleeve keeps its OWN last weight, never the combined book's."""

    def __init__(self, **kw):
        params = dict(pca_window=126, resid_window=60, n_factors=1, entry=1.25, exit_long=0.0, exit_short=0.0,
                      use_3pm=False, hedge_tolerance=None, min_trade_usd=0.0, rebalance_band=0.0)
        params.update(kw)
        self.strategy = EarlyOverlay(**params)
        self.warmup = self.strategy.warmup
        self._prev: pd.Series | None = None

    def target_weights(self, ctx: DecisionContext) -> pd.Series:
        w = self.strategy.generate_targets(ctx) * ctx.price / ctx.config.gmv_target
        if self._prev is not None:
            w = w.fillna(self._prev.reindex(w.index))
        self._prev = w.fillna(0.0)
        return self._prev


class PrecomputedSleeve:
    """Hands precomputed weights (symbol columns) to the book; row T must be known at the day-T decision."""

    warmup = 0

    def __init__(self, weights: pd.DataFrame):
        self.W = weights

    def target_weights(self, ctx: DecisionContext) -> pd.Series:
        return self.W.loc[ctx.date] if ctx.date in self.W.index else pd.Series(dtype=float)


# ============================================================================ Michael's books
def _anchor_dollars(dur: pd.DataFrame, anch: list[str]) -> np.ndarray:
    """[date, ticker, anchor]: $ of each Treasury anchor shorted per $1 of the fund (duration-matched, linear
    interpolation between the two bracketing anchors). Row T uses durations through T-1."""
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


def michael_books(market, books=MICHAEL_BOOKS) -> dict[str, pd.DataFrame]:
    """Michael's books as daily target weights (symbol columns, fund legs plus Treasury hedge legs, $1 of fund gross
    for the cross-sectional books). Same construction as the research scripts (scripts/audit/common.py)."""
    from src.research import hazard, signals, stats
    from src.research.panels import build_panels
    from src.research.universe import HEDGE_ANCHORS, RECOVERY, in_bucket

    p = build_panels(market)
    dur, gs, ttm = p.a("duration"), p.a("gspread"), p.a("avgttm")
    anch = list(HEDGE_ANCHORS)
    hy, ig = in_bucket(p.tickers, "HY"), in_bucket(p.tickers, "IG")
    credit = in_bucket(p.tickers, "IG", "FRN", "HY", "HY-Global", "Loan")
    groups = p.bucket
    tick_idx = {t: i for i, t in enumerate(dur.columns)}
    dlag = dur.ffill().shift(1)
    H = _anchor_dollars(dur, anch)

    def per_gross(w):
        g = w.abs().sum(axis=1)
        return w.div(g.where(g > 0), axis=0).fillna(0.0)

    def carried_weights(sig, cols, grp=None, min_obs=5):
        s = sig[cols].ffill(limit=CARRY_DAYS)
        if grp is not None:
            s = stats.demean_by_group(s, grp[cols])
        r = stats.demean_by_group(s.rank(axis=1), None if grp is None else grp[cols])
        w = r.div(r.abs().sum(axis=1).where(s.notna().sum(axis=1) >= min_obs), axis=0)
        first = w.dropna(how="all").index.min()
        w = w.where(w.notna().any(axis=1)).ffill()          # too few funds: keep the whole previous book
        return w.fillna(0.0), first

    def with_hedge(w):
        Hn = np.nan_to_num(H[:, [tick_idx[c] for c in w.columns], :])
        hp = pd.DataFrame(-(w.to_numpy()[:, :, None] * Hn).sum(axis=1), index=w.index, columns=anch)
        return pd.concat([w, hp], axis=1)

    def xs_book(sig, cols, h, per_dur=False, grp=None):
        cols = [c for c in cols if c in sig.columns]
        w0, first = carried_weights(sig, cols, grp)
        w = w0.rolling(h, min_periods=1).mean() if h > 1 else w0
        if per_dur:
            w = (w / dlag[cols]).fillna(0.0)
        w = per_gross(w)
        w.loc[w.index < first] = 0.0
        return with_hedge(w)

    def pair_position(leg):
        gap = hazard.log_hazard_gap(gs[leg], gs["HYG"], RECOVERY[groups[leg]], RECOVERY["HY"])
        return stats.trailing_z(gap, 120, 40).shift(1).ffill(limit=CARRY_DAYS).clip(-3, 3) / 3.0

    def loans(h):
        w = pd.DataFrame({leg: pair_position(leg).fillna(0.0).rolling(h, min_periods=1).mean() for leg in ("BKLN", "SRLN")})
        w["HYG"] = -w.sum(axis=1)
        return with_hedge(w)

    out = {}
    if any(b in books for b in ("iggap20", "igcarry20")):
        fit_ig = signals.hazard_edge_fit(p, ig, 3.0, 3)
    for b in books:
        if b == "loans60":
            w = loans(60)
        elif b == "hyedge60":
            w = xs_book(signals.hazard_edge_fit(p, hy, 1.0, 2).edges.shift(1), hy, 60)
        elif b == "igcarry20":
            roll_ig = signals.rolldown_pct(fit_ig, ttm[ig], dur[ig], per_bp=True)
            w = xs_book(((gs[ig] / 100 + roll_ig) / dur[ig]).shift(1), ig, 20, per_dur=True)
        elif b == "iggap20":
            w = xs_book(fit_ig.edges.shift(1), ig, 20)
        elif b == "nav60":
            w = xs_book(signals.nav_discount_lagged(p), credit, 60, grp=groups)
        else:
            raise ValueError(f"unknown Michael book {b!r}")
        out[b] = w.rename(columns={t: market.symbol_for(t) for t in w.columns})
    return out


# ============================================================================ the book
@register("team_book")
class TeamBook(CombinedBook):
    """Equal-gross, net-scaled combination of SLEEVES (see module docstring)."""

    needs_market = True   # main.py passes the market: Michael's books are precomputed from it (causal rows)

    def __init__(self, market=None, sleeves: tuple[str, ...] = SLEEVES, net_target: float = 54e6,
                 reweight_days: int = 5, scale_window: int = 20, max_scale: float = 2.0, band: float = 0.10,
                 min_live_days: int = 20, sleeve_objects: dict | None = None):
        """market: the MarketData the book will run on (needed for Michael's books). net_target: netted gross to
        scale to ($), None for no scaling. min_live_days: days a sleeve must have held positions before it gets
        gross. sleeve_objects: optional {name: object with target_weights(ctx)} replacing the built-in sleeves."""
        if sleeve_objects is None:
            unknown = set(sleeves) - set(SLEEVES)
            if unknown:
                raise ValueError(f"unknown sleeves {sorted(unknown)}")
            if market is None and any(b in MICHAEL_BOOKS for b in sleeves):
                raise ValueError("TeamBook needs market=... to build Michael's books")
        else:
            sleeves = tuple(sleeve_objects)
        self.names = tuple(sleeves)
        self.net_target, self.reweight_days = net_target, reweight_days
        self.scale_window, self.max_scale = scale_window, max_scale
        self.band, self.min_live_days = band, min_live_days
        self.sleeves: dict = {}           # built on the first decision (Michael's books need the market)
        self.warmup = 0
        self.last_sleeve_weights = pd.DataFrame()
        self._gross_hist: dict[str, list[float]] = {k: [] for k in self.names}
        self._net_hist: list[float] = []
        self._mult = pd.Series(0.0, index=list(self.names))
        self._live: tuple = ()
        self.diagnostics: list[dict] = []
        self.weight_history: dict[pd.Timestamp, pd.DataFrame] = {}   # date -> symbols x sleeves (sized weights)
        if sleeve_objects is not None:
            self.sleeves = {k: (s, 1.0) for k, s in sleeve_objects.items()}
        else:
            mb = michael_books(market, [b for b in self.names if b in MICHAEL_BOOKS]) if market is not None else {}
            for k in self.names:
                s = EarlyVolManaged() if k == "vol_managed" else OverlaySleeve() if k == "overlay" \
                    else PrecomputedSleeve(mb[k])
                self.sleeves[k] = (s, 1.0)

    def sleeve_weights(self, ctx: DecisionContext) -> pd.DataFrame:
        G = ctx.config.gmv_target
        native = {}
        for k, (s, _) in self.sleeves.items():            # every sleeve runs every day: they keep state
            w = pd.Series(dtype=float) if ctx.n_history < int(getattr(s, "warmup", 0)) else s.target_weights(ctx)
            native[k] = pd.Series(w, dtype=float).reindex(ctx.symbols).fillna(0.0)

        # equal gross across seasoned sleeves (min_live_days of positions before today); until any sleeve is
        # seasoned, across every sleeve that has held something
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
        if self.net_target is not None and len(recent) >= 5:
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

    def diagnostics_frame(self) -> pd.DataFrame:
        """Diagnostics as a frame indexed by date."""
        return pd.DataFrame(self.diagnostics).set_index("date") if self.diagnostics else pd.DataFrame()
