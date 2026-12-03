"""Analytics for the committed strategy set (TeamBook). Used by notebooks/team_book.ipynb and
scripts/team_book_report.py.

    runs = run_books(market, cache_dir=path)    # engine runs: TeamBook and Tanvi's book alone
    A = analyze(market, runs)                   # dict of tables and time series

Definitions
  Sharpe (project)      sqrt(252) x mean / sd of daily PnL / $10MM, after commissions, rf = 0, all trading days.
  Gross Sharpe          the same before commissions.
  Net of financing      PnL minus the T-bill rate (SHV yield, lagged a day) on the net $ exposure carried overnight
                        (src.performance.financing_charge). The group's working Sharpe.
  Sleeve PnL            each sleeve's sized target dollars at the day-T decision x the total return of T+1. The
                        sleeves add up to the PnL of the target book; "execution" = engine PnL - that sum (rebalance
                        band, gross scaling, volume cap, commissions).
  Max drawdown          in % of the $10MM starting capital (no compounding, as the project's PnL convention).
"""
from __future__ import annotations

import pathlib
import pickle
import time

import numpy as np
import pandas as pd

from src.backtester import Backtester
from src.config import BacktestConfig
from src.performance import bill_rate_from_market, financing_charge
from src.research.universe import bucket_of
from src.strategies.team_book import SLEEVES, EarlyVolManaged, TeamBook

LABEL = {"vol_managed": "Tanvi vol-managed", "overlay": "Residual-reversion overlay", "loans60": "Loans vs HYG (60d)",
         "hyedge60": "HY curve edge (60d)", "igcarry20": "IG carry (20d)", "iggap20": "IG curve gap (20d)",
         "nav60": "NAV discount (60d)"}
WINDOWS = {"Full sample": ("2020-01-01", None), "From 2020-04-03": ("2020-04-03", None), "Ex-2020": "ex2020",
           "2023 onward": ("2023-01-01", None)}
EPISODES = [("Pre-COVID", "2020-01-02", "2020-02-19"), ("COVID crash", "2020-02-20", "2020-03-23"),
            ("Rebound", "2020-03-24", "2020-06-30"), ("H2 2020", "2020-07-01", "2020-12-31"),
            ("2021", "2021-01-01", "2021-12-31"), ("2022 hikes", "2022-01-01", "2022-12-31"),
            ("SVB stress", "2023-03-08", "2023-03-31"), ("2023", "2023-01-01", "2023-12-31"),
            ("2024", "2024-01-01", "2024-12-31"), ("Tariff shock", "2025-04-02", "2025-04-30"),
            ("2025-26", "2025-01-01", "2026-12-31")]
ROLL = 126  # rolling-correlation window, trading days


# ============================================================================ engine runs
VARIANTS = {  # robustness runs: TeamBook keyword changes against the committed settings
    "No seasoning (sleeves sized from their first day)": {"min_live_days": 1},
    "No net scaling (equal gross, $57MM before netting)": {"net_target": None},
    "Without NAV discount sleeve": {"sleeves": tuple(k for k in SLEEVES if k != "nav60")},
    "5% no-trade band": {"band": 0.05},
}


def run_one(market, name: str, cache_dir=None, rerun: bool = False, config: BacktestConfig | None = None) -> dict:
    """One engine run: "team_book", "tanvi_alone" or a key of VARIANTS. Cached as <cache_dir>/<slug>.pkl."""
    import re
    path = None
    if cache_dir is not None:
        path = pathlib.Path(cache_dir) / (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60] + ".pkl")
        if path.exists() and not rerun:
            return pickle.load(open(path, "rb"))
    t0 = time.time()
    s = EarlyVolManaged() if name == "tanvi_alone" else TeamBook(market=market, **VARIANTS.get(name, {}))
    res = Backtester(market, s, config or BacktestConfig(), record_orders=False, record_targets=True).run()
    run = {"daily": res.daily, "pos": res.positions, "tgt": res.targets,
           "diag": s.diagnostics_frame() if hasattr(s, "diagnostics_frame") else None,
           "wh": getattr(s, "weight_history", None)}
    if path is not None:
        pickle.dump(run, open(path, "wb"))
    print(f"ran {name} in {time.time() - t0:.0f}s", flush=True)
    return run


def run_books(market, cache_dir=None, rerun: bool = False, variants: bool = False,
              config: BacktestConfig | None = None) -> dict:
    """TeamBook and Tanvi's book alone (plus VARIANTS if asked) through the Backtester, cached per run."""
    names = ["team_book", "tanvi_alone"] + (list(VARIANTS) if variants else [])
    return {n: run_one(market, n, cache_dir, rerun, config) for n in names}


def load_runs(cache_dir, variants: bool = True) -> dict:
    """Load saved runs without running anything. Missing runs: python scripts/team_book_report.py."""
    import re
    names = ["team_book", "tanvi_alone"] + (list(VARIANTS) if variants else [])
    out = {}
    for n in names:
        path = pathlib.Path(cache_dir) / (re.sub(r"[^a-z0-9]+", "_", n.lower()).strip("_")[:60] + ".pkl")
        if not path.exists():
            raise FileNotFoundError(f"{path.name} is missing: run `python scripts/team_book_report.py` first")
        out[n] = pickle.load(open(path, "rb"))
    return out


def robustness(market, runs: dict, config: BacktestConfig | None = None) -> pd.DataFrame:
    """Headline statistics of every run in `runs` (committed book first)."""
    cfg = config or BacktestConfig()
    bill = bill_rate_from_market(market)
    rows = {}
    for name, r in runs.items():
        d = r["daily"].reindex(market.dates)
        fin = financing_charge(d["long_mv"] + d["short_mv"], bill, 252).reindex(market.dates).fillna(0.0)
        net = d["pnl"].fillna(0.0) / cfg.initial_capital
        nf = net - fin / cfg.initial_capital
        rows["Committed team book" if name == "team_book" else "Tanvi alone" if name == "tanvi_alone" else name] = {
            "Sharpe (project)": sharpe(net), "Sharpe net of financing": sharpe(nf),
            "Net-fin. Sharpe from 2020-04-03": sharpe(nf["2020-04-03":]),
            "Net-fin. Sharpe ex-2020": sharpe(nf[nf.index.year != 2020]),
            "Return net of financing %/yr": nf.mean() * 25200, "Vol %/yr": net.std() * np.sqrt(252) * 100,
            "Max drawdown %": drawdown(nf).max() * 100, "COVID crash %": nf["2020-02-20":"2020-03-23"].sum() * 100,
            "Avg gross $MM": d["gmv"].mean() / 1e6, "Costs %/yr": d["costs"].mean() * 25200 / cfg.initial_capital,
        }
    return pd.DataFrame(rows).T


# ============================================================================ metric helpers
def sharpe(x) -> float:
    x = pd.Series(x).dropna()
    return float(np.sqrt(252) * x.mean() / x.std()) if len(x) > 2 and x.std() > 0 else np.nan


def drawdown(x: pd.Series) -> pd.Series:
    """Drawdown in fractions of starting capital (positive), V_0 included in the running max."""
    v = 1 + x.cumsum()
    return np.maximum(v.cummax(), 1.0) - v


def psr(x, sr0: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado 2012): P(true Sharpe > sr0) given skew and kurtosis."""
    from scipy.stats import norm
    x = pd.Series(x).dropna()
    s = x.mean() / x.std()
    g3, g4 = x.skew(), x.kurt() + 3
    return float(norm.cdf((s - sr0) * np.sqrt(len(x) - 1) / np.sqrt(1 - g3 * s + (g4 - 1) / 4 * s ** 2)))


def _window(x, w):
    if isinstance(w, str):
        return x[x.index.year != 2020]
    return x.loc[w[0]:w[1]]


def _perf(r: dict, daily: pd.DataFrame | None, fin: pd.Series | None, cap: float) -> dict:
    net = r["net"]
    dd = drawdown(net)
    under = dd > 1e-12
    spells = (under != under.shift()).cumsum()[under]
    down = net[net < 0]
    out = {
        "Sharpe (project)": sharpe(net), "Gross Sharpe": sharpe(r["gross"]), "Sharpe net of financing": sharpe(r["net_fin"]),
        "Return %/yr": net.mean() * 25200, "Return net of financing %/yr": r["net_fin"].mean() * 25200,
        "Vol %/yr": net.std() * np.sqrt(252) * 100, "Max drawdown %": dd.max() * 100,
        "Longest drawdown (days)": int(spells.value_counts().max()) if len(spells) else 0,
        "Calmar": net.mean() * 252 / dd.max() if dd.max() > 0 else np.nan,
        "Sortino": float(np.sqrt(252) * net.mean() / np.sqrt((down ** 2).sum() / len(net))) if len(down) else np.nan,
        "Hit rate %": (net[net != 0] > 0).mean() * 100, "Skew": net.skew(), "Excess kurtosis": net.kurt(),
        "VaR 99% 1d (bp)": -net.quantile(0.01) * 1e4,
        "CVaR 99% 1d (bp)": -net[net <= net.quantile(0.01)].mean() * 1e4,
        "Worst day (bp)": net.min() * 1e4, "Best day (bp)": net.max() * 1e4,
        "PSR, net of financing": psr(r["net_fin"]),
    }
    if daily is not None:
        out.update({
            "Costs %/yr": daily["costs"].mean() * 25200 / cap,
            "Financing charge %/yr": fin.mean() * 25200 / cap,
            "Avg gross $MM": daily["gmv"].mean() / 1e6, "Max gross $MM": daily["gmv"].max() / 1e6,
            "Avg net exposure $MM": (daily["long_mv"] + daily["short_mv"]).mean() / 1e6,
            "Avg |DV01| $/bp": daily["dv01"].abs().mean(),
            "Turnover x capital/yr": daily["turnover"].sum() / (len(daily) / 252),
            "Gross-cap breach days": int(daily["gmv_breach"].sum()),
        })
    return out


def _tercile(x, labels):
    q = x.quantile([1 / 3, 2 / 3])
    return pd.Series(np.where(x <= q.iloc[0], labels[0], np.where(x <= q.iloc[1], labels[1], labels[2])),
                     index=x.index).where(x.notna())


# ============================================================================ analysis
def analyze(market, runs: dict, config: BacktestConfig | None = None) -> dict:
    cfg = config or BacktestConfig()
    CAP, G = cfg.initial_capital, cfg.gmv_target
    idx = market.dates
    tick = pd.Series({s: market.ticker_for(s) for s in market.symbols})
    sym = {t: s for s, t in tick.items()}
    tr = market.total_return.reindex(idx).fillna(0.0)
    bill = bill_rate_from_market(market)

    d = runs["team_book"]["daily"].reindex(idx)
    dt = runs["tanvi_alone"]["daily"].reindex(idx)
    diag = runs["team_book"]["diag"].reindex(idx)

    def fin_charge(daily):
        return financing_charge(daily["long_mv"] + daily["short_mv"], bill, 252).reindex(idx).fillna(0.0)

    def returns(daily):
        pnl = daily["pnl"].fillna(0.0)
        return {"net": pnl / CAP, "gross": (pnl + daily["costs"].fillna(0.0)) / CAP,
                "net_fin": (pnl - fin_charge(daily)) / CAP}

    R, RT = returns(d), returns(dt)
    hyg, lqd, ief = tr[sym["HYG"]], tr[sym["LQD"]], tr[sym["IEF"]]
    bill_d = bill.reindex(idx).ffill().fillna(0) / 252
    RH = {"net": hyg, "gross": hyg, "net_fin": hyg - bill_d}   # $10MM long HYG: net of financing = excess return

    # ---- sleeve attribution
    SW = {k: pd.DataFrame(0.0, index=idx, columns=market.symbols) for k in SLEEVES}
    for date, frame in runs["team_book"]["wh"].items():
        for k in frame.columns:
            SW[k].loc[date, frame.index] = frame[k].to_numpy()
    sp = pd.DataFrame({k: (SW[k].shift(1) * tr).sum(axis=1) * G / CAP for k in SLEEVES})
    sp["execution"] = R["net"] - sp.sum(axis=1)
    contrib = sp[list(SLEEVES)]

    # ---- performance by window
    books = {"Team book": (R, d), "Tanvi alone": (RT, dt), "HYG ($10MM long)": (RH, None)}
    rows = []
    for wname, w in WINDOWS.items():
        for b, (r, daily) in books.items():
            rr = {k: _window(v, w) for k, v in r.items()}
            dd_ = None if daily is None else _window(daily, w)
            fin = None if daily is None else _window(fin_charge(daily), w)
            rows.append({"window": wname, "book": b, **_perf(rr, dd_, fin, CAP)})
    perf = pd.DataFrame(rows).set_index(["window", "book"]).T

    # ---- execution quality
    pos = runs["team_book"]["pos"]
    tgt = runs["team_book"]["tgt"].reindex(index=pos.index, columns=pos.columns).fillna(0.0)
    close = market.eod["close"].reindex(index=pos.index, columns=pos.columns)
    miss = ((pos - tgt).abs() * close).sum(axis=1) / (tgt.abs() * close).sum(axis=1).replace(0, np.nan)
    execution = pd.Series({
        "Median unfilled, % of target": miss.median() * 100, "90th pct unfilled, % of target": miss.quantile(0.9) * 100,
        "Days the engine scaled gross down, %": (d["gross_scale"] < 0.999).mean() * 100,
        "Pre-netting target gross, avg $MM": diag["gross_pre_net"].mean() / 1e6,
        "Netted target gross, avg $MM": diag["gross_net"].mean() / 1e6,
        "Engine gross, avg $MM": d["gmv"].mean() / 1e6,
        "Net-scaling factor, avg": diag["scale"].mean(),
        "Execution drag %/yr (engine vs target book)": sp["execution"].mean() * 25200,
    })

    # ---- factor regression (net of financing on excess factor returns)
    X = pd.DataFrame({"HYG": hyg - bill_d, "LQD": lqd - bill_d, "IEF": ief - bill_d})
    y = R["net_fin"]
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    coef, *_ = np.linalg.lstsq(A, y.to_numpy(), rcond=None)
    e = y.to_numpy() - A @ coef
    se = np.sqrt(e @ e / (len(e) - A.shape[1]) * np.diag(np.linalg.inv(A.T @ A)))
    betas = pd.DataFrame({"coef": [coef[0] * 25200, *coef[1:]], "t": coef / se},
                         index=["alpha %/yr", "beta HYG", "beta LQD", "beta IEF"])
    betas.loc["alpha IR", "coef"] = coef[0] / e.std() * np.sqrt(252)
    betas.loc["R2", "coef"] = 1 - e.var() / y.var()
    betas.loc["corr with HYG", "coef"] = y.corr(hyg)
    betas.loc["corr with Tanvi alone", "coef"] = y.corr(RT["net_fin"])

    # ---- sleeves
    cov = contrib.cov()
    one = np.ones(len(SLEEVES))
    rc = (cov @ one) / (one @ cov @ one)
    sleeves = pd.DataFrame({
        "Return contribution %/yr": contrib.mean() * 25200,
        "Share of PnL %": contrib.sum() / contrib.sum().sum() * 100,
        "Risk contribution %": rc * 100,
        "Sharpe as sized, full": [sharpe(contrib[k]) for k in SLEEVES],
        "Sharpe as sized, from 2020-04-03": [sharpe(contrib[k]["2020-04-03":]) for k in SLEEVES],
        "COVID crash %": contrib.loc["2020-02-20":"2020-03-23"].sum() * 100,
        "2022 %": contrib.loc["2022"].sum() * 100,
        "Avg gross in book $MM": [diag[f"gross_{k}"].mean() / 1e6 for k in SLEEVES],
        "Corr with rest of book": [contrib[k].corr(contrib.drop(columns=k).sum(axis=1)) for k in SLEEVES],
    }, index=list(SLEEVES)).rename(index=LABEL)

    lab = contrib.rename(columns=LABEL)
    corr = {"daily": lab.corr(), "weekly": lab.resample("W").sum().corr(),
            "COVID (Feb 20 - Apr 30 2020)": lab.loc["2020-02-20":"2020-04-30"].corr(), "2022": lab.loc["2022"].corr()}

    roll = {}
    for k in SLEEVES[1:]:
        roll[f"{LABEL[k]} vs Tanvi"] = contrib[k].rolling(ROLL, min_periods=60).corr(contrib["vol_managed"])
    pairs = [contrib[a].rolling(ROLL, min_periods=60).corr(contrib[b])
             for i, a in enumerate(SLEEVES) for b in SLEEVES[i + 1:]]
    roll["Average pairwise, all sleeves"] = pd.concat(pairs, axis=1).mean(axis=1)
    roll["Team book vs HYG"] = R["net"].rolling(ROLL, min_periods=60).corr(hyg)
    roll["Tanvi alone vs HYG"] = RT["net"].rolling(ROLL, min_periods=60).corr(hyg)
    rolling_corr = pd.DataFrame(roll)

    # ---- regimes (classification uses contemporaneous market data: descriptive, not a signal)
    hyg_vol = hyg.rolling(21).std() * np.sqrt(252) * 100
    hy_spread = market.eod["gspread"][sym["HYG"]].reindex(idx).ffill()
    y10 = market.eod["yield"][sym["IEF"]].reindex(idx).ffill()
    ds, dy = hy_spread.diff(21), y10.diff(21)
    regime_defs = {
        "Credit vol (HYG 21d realised, terciles)": _tercile(hyg_vol, ["Low vol", "Mid vol", "High vol"]),
        "HY spread level (terciles)": _tercile(hy_spread, ["Tight", "Middle", "Wide"]),
        "HY spread trend (21d change)": pd.Series(np.where(ds > 0, "Widening", "Tightening"), index=idx).where(ds.notna()),
        "10y yield trend (21d change)": pd.Series(np.where(dy > 0, "Rates rising", "Rates falling"), index=idx).where(dy.notna()),
        "10y yield level": pd.cut(y10, [-1, 2, 4, 20], labels=["10y < 2%", "10y 2-4%", "10y > 4%"]).astype(object),
    }
    order = ["Low vol", "Mid vol", "High vol", "Tight", "Middle", "Wide", "Tightening", "Widening", "Rates falling",
             "Rates rising", "10y < 2%", "10y 2-4%", "10y > 4%"]

    def reg_row(m, label, kind):
        m = pd.Series(m, index=idx).fillna(False).astype(bool)
        x, xt, xh = R["net_fin"][m], RT["net_fin"][m], RH["net_fin"][m]
        row = {"type": kind, "regime": label, "days": int(m.sum()),
               "Team %/yr": x.mean() * 25200, "Team vol %": x.std() * np.sqrt(252) * 100, "Team Sharpe": sharpe(x),
               "Tanvi %/yr": xt.mean() * 25200, "Tanvi Sharpe": sharpe(xt), "HYG excess %/yr": xh.mean() * 25200,
               "Team total %": x.sum() * 100, "Tanvi total %": xt.sum() * 100}
        row.update({f"{LABEL[k]} %/yr": contrib[k][m].mean() * 25200 for k in SLEEVES})
        return row

    rrows = []
    for kind, s in regime_defs.items():
        for lab_ in sorted(pd.unique(s.dropna()), key=order.index):
            rrows.append(reg_row(s == lab_, lab_, kind))
    regimes = pd.DataFrame(rrows).set_index(["type", "regime"])
    episodes = pd.DataFrame([reg_row((idx >= a) & (idx <= z), n, "Episode") for n, a, z in EPISODES]) \
        .drop(columns="type").set_index("regime")

    # ---- time series
    equity = pd.DataFrame({"Team book": R["net_fin"].cumsum(), "Tanvi alone": RT["net_fin"].cumsum(),
                           "HYG ($10MM long, excess)": RH["net_fin"].cumsum()}) * 100
    dds = pd.DataFrame({"Team book": -drawdown(R["net_fin"]), "Tanvi alone": -drawdown(RT["net_fin"])}) * 100
    roll_sr = pd.DataFrame({"Team book": R["net_fin"].rolling(252, min_periods=126).apply(sharpe, raw=False),
                            "Tanvi alone": RT["net_fin"].rolling(252, min_periods=126).apply(sharpe, raw=False)})
    gross = pd.DataFrame({"Engine gross": d["gmv"], "Pre-netting target": diag["gross_pre_net"],
                          "Netted target": diag["gross_net"]}) / 1e6
    sleeve_gross = diag[[f"gross_{k}" for k in SLEEVES]].rename(columns={f"gross_{k}": LABEL[k] for k in SLEEVES}) / 1e6
    bk = bucket_of(tick.reindex(pos.columns).fillna("?").to_numpy()).to_numpy()
    exposure = ((pos * close).reindex(idx).T.groupby(bk).sum().T / 1e6)
    exposure = exposure.loc[:, exposure.abs().max() > 0.5]
    monthly = (R["net_fin"].resample("ME").sum() * 100)
    monthly_tbl = pd.DataFrame({"y": monthly.index.year, "m": monthly.index.strftime("%b"), "r": monthly.values}) \
        .pivot(index="y", columns="m", values="r")
    monthly_tbl = monthly_tbl[[m for m in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
                                           "Nov", "Dec"] if m in monthly_tbl.columns]]
    monthly_tbl["Year"] = R["net_fin"].groupby(idx.year).sum() * 100
    yr = idx.year
    annual = pd.DataFrame({
        "Team %": R["net_fin"].groupby(yr).sum() * 100, "Team Sharpe": R["net_fin"].groupby(yr).apply(sharpe),
        "Team max DD %": R["net_fin"].groupby(yr).apply(lambda x: drawdown(x).max() * 100),
        "Tanvi %": RT["net_fin"].groupby(yr).sum() * 100, "Tanvi Sharpe": RT["net_fin"].groupby(yr).apply(sharpe),
        "HYG excess %": RH["net_fin"].groupby(yr).sum() * 100,
        **{f"{LABEL[k]} %": contrib[k].groupby(yr).sum() * 100 for k in SLEEVES},
        "Execution %": sp["execution"].groupby(yr).sum() * 100,
    })
    mult = diag[[f"mult_{k}" for k in SLEEVES]].rename(columns={f"mult_{k}": LABEL[k] for k in SLEEVES})

    return {"returns": R, "returns_tanvi": RT, "returns_hyg": RH, "perf": perf, "execution": execution,
            "betas": betas, "sleeves": sleeves, "sleeve_pnl": sp.rename(columns=LABEL), "corr": corr,
            "rolling_corr": rolling_corr, "regimes": regimes, "episodes": episodes, "equity": equity,
            "drawdown": dds, "rolling_sharpe": roll_sr, "gross": gross, "sleeve_gross": sleeve_gross,
            "exposure": exposure, "dv01": d["dv01"], "monthly": monthly_tbl, "annual": annual, "multipliers": mult,
            "daily": d}
