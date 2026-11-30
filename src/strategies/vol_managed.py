"""Volatility-managed credit

Credit returns are negatively skewed and their volatility clusters, so risk taken when volatility is high is
poorly paid. The strategy holds the rates-hedged credit book of `hedged_credit.py` and scales its gross by

m_T = clip( sigma_ref_T / sigma_T , 0, cap )

  sigma_T     : EWMA volatility of the base credit basket's hedged daily return,
                using returns through T-1 and the basket weights decided at T.
  sigma_ref_T : median of sigma_t over all earlier dates t (expanding, point in time), seeded on the first
                decision from the hedged-return history before it. Before `ref_min_obs` values exist,
                m_T = 1 (the base book).
  cap         : 1 / base_gross by default, i.e. at most the full gross target.

Because sigma_ref is the strategy's own running median, the multiplier averages about 1 and needs no
target-volatility parameter chosen on the full sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.context import DecisionContext
from src.strategies.base import register
from src.strategies.hedged_credit import HedgedCreditBase


def basket_returns(hr: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Daily return of the weighted basket; rows with any missing leg are dropped."""
    cols = [c for c in weights.index if c in hr.columns]
    sub = hr[cols].dropna()
    return sub @ weights[cols]


def ewma_vol(returns: pd.Series, halflife: float, min_obs: int = 10) -> float:
    """Latest EWMA standard deviation of daily returns (NaN with fewer than `min_obs` returns)."""
    r = returns.dropna()
    if len(r) < min_obs:
        return np.nan
    return float(r.ewm(halflife=halflife, min_periods=min_obs).std().iloc[-1])


def vol_multiplier(sigma: float, sigma_ref: float, cap: float) -> float:
    """sigma_ref / sigma clipped to [0, cap]; 1 when either input is missing or not positive."""
    if not (np.isfinite(sigma) and np.isfinite(sigma_ref)) or sigma <= 0 or sigma_ref <= 0:
        return 1.0
    return float(np.clip(sigma_ref / sigma, 0.0, cap))

class VolTimer:
    """Keeps the running record of sigma and turns today's sigma into a multiplier.
    """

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

    def multiplier(self, date: pd.Timestamp, hr: pd.DataFrame, credit_w: pd.Series) -> float:
        r = basket_returns(hr, credit_w)
        if len(r) < self.min_obs:
            return 1.0
        sig = r.ewm(halflife=self.halflife, min_periods=self.min_obs).std().dropna()
        if sig.empty:
            return 1.0
        today, sigma = sig.index[-1], float(sig.iloc[-1])
        if self.seed_from_history:
            for d, s in sig.iloc[:-1].items():
                self.history.setdefault(d, float(s))
        past = pd.Series([s for d, s in self.history.items() if d < today], dtype=float).dropna()
        self.history.setdefault(today, sigma)
        if len(past) < self.ref_min_obs:
            return 1.0
        return vol_multiplier(sigma, float(past.median()), self.cap)


@register("credit_vol_managed")
class VolManagedCredit(HedgedCreditBase):
    """Hedged credit book scaled by (running median volatility / current volatility)."""

    def __init__(
        self, halflife: float = 20.0, ref_min_obs: int = 20, cap: float | None = None, seed_from_history: bool = True,
        **base_kwargs,
    ):
        super().__init__(**base_kwargs)
        cap = 1.0 / self.base_gross if cap is None else cap
        self.vol_timer = VolTimer(halflife, ref_min_obs, cap, seed_from_history)

    def exposure_multiplier(self, ctx: DecisionContext, hr: pd.DataFrame, credit_w: pd.Series) -> float:
        return self.vol_timer.multiplier(ctx.date, hr, credit_w)
