"""CombinedBook: several strategies ("sleeves") traded as ONE book through the engine.

Each day every sleeve returns its target weights (fractions of config.gmv_target, sum |w| <= 1). The book is

    w_T = sum_k  share_k x w_k,T

so legs that several sleeves hold (e.g. HYG, the Treasury hedges) net out before trading. With shares summing to
at most 1 the combined gross stays within the gross target before netting. One rebalance band is applied to the
combined book (the sleeves' own bands are bypassed), then the engine applies the 3% volume cap, costs, corporate
actions and the gross checks to the single book.

A sleeve is any object with `target_weights(ctx) -> pd.Series` indexed by symbol: a WeightStrategy, a
HedgedCreditBase subclass, a lookup of precomputed weights, or any share-target strategy wrapped in SharesSleeve. Every sleeve is called on every decision date
after its own warmup, so stateful sleeves (the volatility timer) keep a complete history.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.context import DecisionContext
from src.strategies.base import Strategy
from src.strategies.hedged_credit import l1_change


class SharesSleeve:
    """Lets a strategy that returns SHARE targets (`generate_targets`) be a CombinedBook sleeve.

    target_weights = target shares x the day-T 3PM price / config.gmv_target, so CombinedBook's conversion back to
    shares (`ctx.weights_to_shares`, same price) returns the strategy's own share targets times the sleeve's share.
    A NaN target ("hold") keeps the sleeve's previous target for that symbol, which is the sleeve's own position,
    not the combined book's. The wrapped strategy must not read ctx.positions for its targets (the combined book's
    positions are not its own); for CompositeStrategy that means min_trade_usd=0 and rebalance_band=0.
    """

    def __init__(self, strategy: Strategy):
        self.strategy = strategy
        self.warmup = int(getattr(strategy, "warmup", 0))
        self._last: pd.Series | None = None

    def target_weights(self, ctx: DecisionContext) -> pd.Series:
        raw = self.strategy.generate_targets(ctx)
        shares = pd.Series(0.0, index=ctx.symbols)  # omitted symbol -> flat
        if raw is not None:
            raw = pd.Series(raw, dtype=float)
            raw = raw[raw.index.isin(ctx.symbols)]
            shares.loc[raw.index] = raw.to_numpy()  # an explicit NaN stays NaN -> hold (filled below)
        if self._last is not None:
            shares = shares.fillna(self._last)
        shares = shares.fillna(0.0)
        self._last = shares
        return (shares * ctx.price / ctx.config.gmv_target).fillna(0.0)

    def __repr__(self) -> str:
        return f"SharesSleeve({self.strategy!r})"


class CombinedBook(Strategy):
    name = "combined_book"

    def __init__(self, sleeves: dict[str, tuple[object, float]], band: float = 0.10, max_total_share: float = 1.0):
        """max_total_share: largest allowed sum of shares. 1.0 (default) keeps the book within the gross target
        even before netting. A larger value sizes the book up when netting keeps its gross well below the target;
        on days the target gross still exceeds config.gmv_target, the engine's risk check scales the whole book
        down (the $60MM cap is never relaxed)."""
        if not sleeves:
            raise ValueError("CombinedBook needs at least one sleeve")
        for label, (sleeve, share) in sleeves.items():
            if not callable(getattr(sleeve, "target_weights", None)):
                raise TypeError(f"sleeve {label!r} has no target_weights(ctx)")
            if share < 0:
                raise ValueError(f"sleeve {label!r} has a negative share")
        total = sum(share for _, share in sleeves.values())
        if total > max_total_share + 1e-12:
            raise ValueError(f"sleeve shares sum to {total:.3f} > max_total_share={max_total_share:g}: "
                             "the book could exceed the gross target before netting")
        self.sleeves = sleeves
        self.band = band
        self.warmup = 0  # each sleeve handles its own warmup (empty weights until ready)
        self.last_sleeve_weights = pd.DataFrame()

    def sleeve_weights(self, ctx: DecisionContext) -> pd.DataFrame:
        """symbols x sleeves: each sleeve's weights times its share (0 where a sleeve holds nothing)."""
        cols = {}
        for label, (sleeve, share) in self.sleeves.items():
            if ctx.n_history < int(getattr(sleeve, "warmup", 0)):
                w = pd.Series(dtype=float)
            else:
                w = sleeve.target_weights(ctx)
            w = pd.Series(w, dtype=float).reindex(ctx.symbols).fillna(0.0)
            cols[label] = w * share
        return pd.DataFrame(cols, index=ctx.symbols)

    def target_weights(self, ctx: DecisionContext) -> pd.Series:
        sw = self.sleeve_weights(ctx)
        self.last_sleeve_weights = sw
        total = sw.sum(axis=1)
        return total[total != 0]

    def generate_targets(self, ctx: DecisionContext) -> pd.Series:
        new_w = self.target_weights(ctx)
        cur_w = (ctx.positions * ctx.price / ctx.config.gmv_target).fillna(0.0)
        cur_w = cur_w[cur_w != 0]
        if len(cur_w) and len(new_w) and l1_change(new_w, cur_w) < self.band:
            return pd.Series(np.nan, index=ctx.symbols)  # inside the band: hold everything
        return ctx.weights_to_shares(new_w)
