"""ETF buckets, ticker-labelled panels, the duration-matched Treasury hedge return and the hazard-rate curve fits."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from data import SPREAD_FIELDS, MarketData, clean_analytics, despike

# --------------------------------------------------------------------------- buckets
_GROUPS: dict[str, str] = {  # assigned by hand from the fund names: the symbology file has no category field
    "UST": ("BIL GBIL SGOV SHV TBLL TFLO USFR SHY SCHO SPTS VGSH IEI SCHR SPTI VGIT IEF TLH TLT SCHQ SPTL VGLT "
            "EDV ZROZ GOVT GOVI IBTG IBTH IBTI IBTJ IBTK"),
    "IG": ("IGSB SLQD SPSB VCSH SCHJ QSIG SUSB BSCQ BSCR IBDR IBDS IGIB SPIB VCIT SCHI BSCS BSCT IBDT IBDU IBDV "
           "IGLB SPLB VCLT LKOR LQD USIG SPBO VTC CORP FCOR FLCO GIGB IGEB PFIG QIG QLTA LQDB SKOR SUSC BBCB"),
    "FRN": "FLOT FLRN FLTR VRIG",
    "HY": ("HYG JNK USHY SPHY HYLB SHYG SJNK HYS SHYL ANGL FALN BBHY BSJQ FLHY GHYB HYDB HYDW HYUP HYGV HYXF "
           "PHB PHYL QHY"),
    "HY-Global": "GHYG PGHY IHY EUHY",
    "Loan": "BKLN SRLN",
    "Pref": "FPEI PREF PSK",
}
BUCKET_OF: dict[str, str] = {t: b for b, s in _GROUPS.items() for t in s.split()}
HEDGE_ANCHORS = ("SHY", "IEI", "IEF", "TLH", "TLT")  # Treasury ETFs of the duration-matched rates hedge
RECOVERY = {"Loan": 0.80, "HY": 0.40, "HY-Global": 0.40, "IG": 0.40, "FRN": 0.40, "Pref": 0.0}  # by seniority


def get_buckets(tickers) -> pd.Series:
    """Series ticker -> bucket ("Other" when the ticker is not classified)."""
    idx = pd.Index(tickers)
    return pd.Series([BUCKET_OF.get(t, "Other") for t in idx], index=idx)


def get_tickers_in_bucket(tickers, *buckets: str) -> list[str]:
    """The tickers that belong to any of `buckets`, in their original order."""
    return [t for t in tickers if BUCKET_OF.get(t, "Other") in buckets]


# --------------------------------------------------------------------------- panels
@dataclass
class Panels:
    """Date x ticker panels of the screened ETFs; values dated T are observed at the close of T."""

    tickers: list[str]
    bucket: pd.Series  # ticker -> bucket
    close: pd.DataFrame
    volume: pd.DataFrame
    analytics: dict[str, pd.DataFrame] = field(default_factory=dict)  # cleaned duration, yield, spreads, ...

    def get_analytic(self, name: str) -> pd.DataFrame:
        return self.analytics[name]


def create_panels(market: MarketData) -> Panels:
    keep = ~market.get_excluded_mask()
    symbols = market.symbols[keep]
    tick = market.get_tickers()[symbols]

    def to_ticker_columns(panel: pd.DataFrame) -> pd.DataFrame:
        out = panel[symbols].copy()
        out.columns = pd.Index(tick.to_numpy(), name="ticker")
        return out

    analytics = {k: to_ticker_columns(v) for k, v in clean_analytics(market.eod).items()}
    for f in SPREAD_FIELDS:
        if f in analytics:
            analytics[f] = despike(analytics[f])
    return Panels(
        tickers=list(tick),
        bucket=get_buckets(tick.to_numpy()),
        close=to_ticker_columns(market.eod["close"]),
        volume=to_ticker_columns(market.eod["volume"]),
        analytics=analytics,
    )


# --------------------------------------------------------------------------- Treasury hedge return
def calc_rates_return(ret: pd.DataFrame, duration: pd.DataFrame, anchors=HEDGE_ANCHORS) -> pd.DataFrame:
    """Return of a duration-matched Treasury position for each column of `ret`."""
    dur = duration.reindex(columns=ret.columns).ffill().shift(1)  # durations known the day before
    k = (ret[list(anchors)] / dur[list(anchors)]).to_numpy()  # anchor return per year of duration
    xa, di = dur[list(anchors)].to_numpy(), dur.to_numpy()
    out = np.full(di.shape, np.nan)
    for i in range(len(ret)):
        if np.isfinite(k[i]).all() and np.isfinite(xa[i]).all():
            order = np.argsort(xa[i])
            out[i] = np.interp(di[i], xa[i][order], k[i][order]) * di[i]
    return pd.DataFrame(out, index=ret.index, columns=ret.columns)


def calc_hedged_return(ret: pd.DataFrame, duration: pd.DataFrame, anchors=HEDGE_ANCHORS) -> pd.DataFrame:
    """`ret` minus the duration-matched Treasury return."""
    return ret - calc_rates_return(ret, duration, anchors)


# --------------------------------------------------------------------------- z-score
def calc_trailing_zscore(x: pd.DataFrame | pd.Series, window: int = 120, min_periods: int = 40):
    """(x - trailing mean) / trailing std, where both statistics end the row before the current one."""
    mean = x.rolling(window, min_periods=min_periods).mean().shift(1)
    std = x.rolling(window, min_periods=min_periods).std().shift(1)
    return (x - mean) / std.where(std > 0)


# --------------------------------------------------------------------------- spread curve (Nelson-Siegel in g-spread)
def calc_nelson_siegel_loadings(ttm: np.ndarray, lam: float, n_terms: int = 3) -> np.ndarray:
    """Nelson-Siegel loadings at maturities `ttm` (years): level, slope and (if n_terms = 3) curvature."""
    if n_terms not in (1, 2, 3):
        raise ValueError("n_terms must be 1, 2 or 3")
    x = np.asarray(ttm, dtype=float) / lam
    f1 = (1.0 - np.exp(-x)) / x
    cols = [np.ones_like(x), f1, f1 - np.exp(-x)]
    return np.column_stack(cols[:n_terms])


def calibrate_nelson_siegel(
    values: np.ndarray, ttm: np.ndarray, weights: np.ndarray, lam: float, n_terms: int = 3
) -> np.ndarray:
    """Weighted least-squares Nelson-Siegel coefficients for one cross-section."""
    X = calc_nelson_siegel_loadings(ttm, lam, n_terms)
    sw = np.sqrt(np.asarray(weights, dtype=float))
    theta, *_ = np.linalg.lstsq(X * sw[:, None], np.asarray(values, dtype=float) * sw, rcond=None)
    return theta


@dataclass
class CurveFit:
    edges: pd.DataFrame  # market - fitted, same units as the input values
    fitted: pd.DataFrame
    theta: pd.DataFrame  # coefficients per date
    rmse: pd.Series  # weighted RMSE per date
    lam: float
    n_terms: int

    def calc_slope(self, ttm: pd.DataFrame, step: float = 0.25) -> pd.DataFrame:
        """d(fitted value)/d(maturity) at each ETF's maturity, by a backward difference of `step` years."""
        out = np.full(ttm.shape, np.nan)
        th, t = self.theta.reindex(ttm.index).to_numpy(), ttm.to_numpy(dtype=float)
        for i in range(len(ttm)):
            m = np.isfinite(t[i]) & (t[i] > step + 0.05)
            if not np.isfinite(th[i]).all() or not m.any():
                continue
            hi = calc_nelson_siegel_loadings(t[i][m], self.lam, self.n_terms) @ th[i]
            lo = calc_nelson_siegel_loadings(t[i][m] - step, self.lam, self.n_terms) @ th[i]
            out[i, m] = (hi - lo) / step
        return pd.DataFrame(out, index=ttm.index, columns=ttm.columns)


def calibrate_curve_panel(
    values: pd.DataFrame,
    ttm: pd.DataFrame,
    weights: pd.DataFrame | None = None,
    lam: float = 1.0,
    n_terms: int = 3,
    min_names: int | None = None,
) -> CurveFit:
    """Fit a Nelson-Siegel curve across the columns on every date with at least `min_names` usable columns."""
    cols = values.columns
    ttm = ttm.reindex(index=values.index, columns=cols)
    w = pd.DataFrame(1.0, index=values.index, columns=cols) if weights is None else weights
    w = w.reindex(index=values.index, columns=cols)
    need = n_terms + 3 if min_names is None else min_names
    V, T, W = values.to_numpy(dtype=float), ttm.to_numpy(dtype=float), w.to_numpy(dtype=float)
    fitted = np.full(V.shape, np.nan)
    theta = np.full((len(values), n_terms), np.nan)
    rmse = np.full(len(values), np.nan)
    for i in range(len(values)):
        m = np.isfinite(V[i]) & np.isfinite(T[i]) & np.isfinite(W[i]) & (T[i] > 0.05) & (W[i] > 0)
        if m.sum() < need:
            continue
        wi = W[i][m] / W[i][m].mean()
        th = calibrate_nelson_siegel(V[i][m], T[i][m], wi, lam, n_terms)
        fit = calc_nelson_siegel_loadings(T[i][m], lam, n_terms) @ th
        fitted[i, m], theta[i] = fit, th
        rmse[i] = float(np.sqrt(np.average((V[i][m] - fit) ** 2, weights=wi)))
    fitted = pd.DataFrame(fitted, index=values.index, columns=cols)
    return CurveFit(values - fitted, fitted, pd.DataFrame(theta, index=values.index),
                    pd.Series(rmse, index=values.index), lam, n_terms)


def calc_liquidity_weights(panels: Panels, tickers: list[str]) -> pd.DataFrame:
    """Calibration weights = liquidity / DV01: sqrt(trailing median $ volume) / duration."""
    dollar = (panels.volume * panels.close)[tickers].rolling(60, min_periods=20).median()
    return np.sqrt(dollar) / panels.get_analytic("duration")[tickers]


def calibrate_spread_curve(panels: Panels, tickers: list[str], lam: float = 1.0, n_terms: int = 3) -> CurveFit:
    """Nelson-Siegel fit of g-spread against average maturity across `tickers`, on each close."""
    gspread, ttm = panels.get_analytic("gspread")[tickers], panels.get_analytic("avgttm")[tickers]
    return calibrate_curve_panel(gspread, ttm, calc_liquidity_weights(panels, tickers), lam, n_terms)


def calc_rolldown_pct(curve: CurveFit, ttm: pd.DataFrame, duration: pd.DataFrame) -> pd.DataFrame:
    """Roll-down return in % of price per year: duration x slope of the fitted curve (in bp) at the ETF's maturity."""
    slope = curve.calc_slope(ttm)
    return duration.reindex_like(slope) * slope * 0.01


# --------------------------------------------------------------------------- credit triangle
def calc_implied_hazard(spread_bp: pd.DataFrame | pd.Series | float, recovery: float):
    """Credit triangle: h = s / (1 - R), in the units of the spread."""
    if not 0.0 <= recovery < 1.0:
        raise ValueError("recovery must be in [0, 1)")
    return spread_bp / (1.0 - recovery)


def calc_log_hazard_gap(
    spread_leg_bp: pd.Series, spread_ref_bp: pd.Series, recovery_leg: float, recovery_ref: float
) -> pd.Series:
    """log(h_leg / h_ref); positive when the leg prices a higher hazard than the reference."""
    h_leg, h_ref = calc_implied_hazard(spread_leg_bp, recovery_leg), calc_implied_hazard(spread_ref_bp, recovery_ref)
    return np.log(h_leg.where(h_leg > 0) / h_ref.where(h_ref > 0))


# --------------------------------------------------------------------------- hazard-rate curve through synthetic bonds
def calc_average_hazard(t: np.ndarray, th: np.ndarray, lam: float) -> np.ndarray:
    """Nelson-Siegel average hazard H(t), decimal per year; survival probability is exp(-t H(t))."""
    x = np.maximum(t, 1e-9) / lam
    f1 = (1.0 - np.exp(-x)) / x
    return th[0] + th[1] * f1 + th[2] * (f1 - np.exp(-x))


def create_cash_flows(T: np.ndarray, cpn: np.ndarray):
    """One synthetic bond per fund: times T, T - 0.5, ... (valid while > 0) and the cash flow per 1 of face."""
    K = int(np.ceil(2 * np.nanmax(T))) + 1
    t = T[:, None] - 0.5 * np.arange(K)[None, :]
    valid = t > 1e-6
    cf = np.where(valid, cpn[:, None] / 2.0, 0.0)
    cf[:, 0] += 1.0
    return np.where(valid, t, 0.0), cf, valid


def calc_hazard_model_price(th, lam, t, cf, valid, df, recovery):
    """Risky bond price in the hazard-rate model: survival-weighted cash flows plus recovery of face on default."""
    sp = np.exp(-np.clip(t * calc_average_hazard(t, th, lam), -5.0, 50.0))
    tp = np.maximum(t - 0.5, 0.0)
    sp_prev = np.exp(-np.clip(tp * calc_average_hazard(tp, th, lam), -5.0, 50.0))
    pv = cf * df * sp + recovery * df * (sp_prev - sp)
    return np.where(valid, pv, 0.0).sum(axis=1)


def calibrate_hazard_curve_panel(
    panels: Panels, tickers: list[str], bill: pd.Series, lam: float, recovery: float = 0.40
):
    """Daily hazard curve across `tickers`; returns (price error per unit of DV01 in bp, weighted RMSE per date)."""
    cpn, yld = panels.get_analytic("avgcpn")[tickers] / 100, panels.get_analytic("yield")[tickers] / 100
    T, D = panels.get_analytic("avgttm")[tickers], panels.get_analytic("duration")[tickers]
    s = panels.get_analytic("gspread")[tickers]
    W = calc_liquidity_weights(panels, tickers)
    rf_pt = yld - s / 1e4  # Treasury yield at each fund's maturity
    edges = pd.DataFrame(np.nan, index=yld.index, columns=tickers)
    rmse = pd.Series(np.nan, index=yld.index)
    th0 = None
    for i, date in enumerate(yld.index):
        c, y, Ti, Di, wi, rfi = (x.iloc[i].to_numpy(dtype=float) for x in (cpn, yld, T, D, W, rf_pt))
        m = (np.isfinite(c) & np.isfinite(y) & np.isfinite(Ti) & np.isfinite(Di) & np.isfinite(wi) & np.isfinite(rfi)
             & (Ti > 0.55) & (wi > 0) & (Di > 0) & (y > 0))
        b = bill.get(date, np.nan)
        if m.sum() < 6 or not np.isfinite(b):
            continue
        t, cf, valid = create_cash_flows(Ti[m], c[m])
        # discount curve: Treasury yields interpolated in maturity, anchored at the T-bill rate at 0.25y
        order = np.argsort(Ti[m])
        xk, yk = np.r_[0.25, Ti[m][order]], np.r_[b, rfi[m][order]]
        keep = np.r_[True, np.diff(xk) > 1e-9]
        rf = np.interp(t, xk[keep], yk[keep])
        df = (1.0 + rf / 2.0) ** (-2.0 * t)
        p_mkt = np.where(valid, cf * (1.0 + y[m][:, None] / 2.0) ** (-2.0 * t), 0.0).sum(axis=1)
        w = wi[m] / wi[m].mean()
        sw = np.sqrt(w)

        def calc_residuals(th):
            return sw * (calc_hazard_model_price(th, lam, t, cf, valid, df, recovery) - p_mkt) / (p_mkt * Di[m]) * 1e4

        # start from yesterday's curve; on the first day from a flat hazard of spread / (1 - R)
        start = th0
        if start is None:
            start = np.array([np.average(s.iloc[i].to_numpy()[m], weights=w) / 1e4 / (1 - recovery), 0.0, 0.0])
        sol = least_squares(calc_residuals, start, method="lm", x_scale=0.01, max_nfev=200)
        if not sol.success and th0 is not None:
            sol = least_squares(calc_residuals, np.r_[start[0], np.zeros(2)], method="lm", x_scale=0.01, max_nfev=400)
        e = calc_residuals(sol.x) / sw  # positive = the fund is cheap to the curve
        edges.iloc[i, np.flatnonzero(m)] = e
        rmse.iloc[i] = float(np.sqrt(np.average(e ** 2, weights=w)))
        th0 = sol.x
    return edges, rmse
