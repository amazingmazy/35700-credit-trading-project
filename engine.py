"""Backtest engine (ledger, pre-trade risk, execution, daily loop), performance metrics and result tables."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import BacktestConfig, DecisionContext, MarketData

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- ledger
class Portfolio:
    """Positions, cash and daily mark-to-market: PnL_T = price PnL + distributions - costs."""

    def __init__(self, symbols: pd.Index, config: BacktestConfig):
        self.symbols = symbols
        self.config = config
        n = len(symbols)
        self.q = np.zeros(n)
        self.cash = float(config.initial_capital)
        self.mark_px = np.full(n, np.nan)  # last valid close
        self.equity = float(config.initial_capital)
        self._reset_day()

    def _reset_day(self) -> None:
        self.day_dividends = 0.0
        self.day_costs = 0.0
        self.day_traded_shares = 0.0
        self.day_traded_notional = 0.0

    @property
    def positions(self) -> pd.Series:
        return pd.Series(self.q.copy(), index=self.symbols)

    def _calc_market_values(self, px: np.ndarray) -> np.ndarray:
        return np.where(self.q != 0, self.q * np.nan_to_num(px), 0.0)

    def calc_gmv(self) -> float:
        return float(np.sum(np.abs(self._calc_market_values(self.mark_px))))

    def calc_long_mv(self) -> float:
        v = self._calc_market_values(self.mark_px)
        return float(v[v > 0].sum())

    def calc_short_mv(self) -> float:
        v = self._calc_market_values(self.mark_px)
        return float(v[v < 0].sum())

    def calc_dv01(self, dv01_per_share_field: np.ndarray) -> float:
        """$ gain for a 1bp yield tightening (longs positive)."""
        d = np.nan_to_num(dv01_per_share_field) * self.config.dv01_scale
        return float(np.sum(np.where(self.q != 0, self.q * d, 0.0)))

    def apply_corporate_actions(self, split_ratio: np.ndarray, cash_per_share: np.ndarray) -> float:
        """Positions held at the T-1 close receive day-T distributions (shorts pay them); splits rescale shares."""
        self._reset_day()
        div = float(np.sum(np.where(self.q != 0, self.q * cash_per_share, 0.0)))
        self.cash += div
        self.day_dividends = div
        if np.any(split_ratio != 1.0):
            self.q = self.q * split_ratio
            self.mark_px = self.mark_px / split_ratio
        self._q_open = self.q.copy()
        self._px_open = self.mark_px.copy()
        return div

    def apply_fills(self, fills: np.ndarray, close: np.ndarray, costs: np.ndarray) -> None:
        traded = fills != 0
        if not np.any(traded):
            return
        notional = np.where(traded, fills * close, 0.0)
        self.cash -= float(notional.sum()) + float(costs.sum())
        self.q = self.q + fills
        self.day_costs = float(costs.sum())
        self.day_traded_shares = float(np.abs(fills).sum())
        self.day_traded_notional = float(np.abs(notional).sum())
        self._fills = fills.copy()
        self._fill_px = np.where(traded, close, 0.0)

    def mark(self, close: np.ndarray) -> dict:
        """Mark to close (last valid close if missing); returns the day's accounting record."""
        prev_equity = self.equity
        new_px = np.where(np.isfinite(close) & (close > 0), close, self.mark_px)
        self.mark_px = new_px
        self.equity = self.cash + float(self._calc_market_values(new_px).sum())
        pnl = self.equity - prev_equity

        # price PnL computed independently from holdings x price changes, as a check on the cash-based pnl
        q_open = getattr(self, "_q_open", np.zeros_like(self.q))
        px_open = getattr(self, "_px_open", new_px)
        held = q_open != 0
        price_pnl = float(np.sum(np.where(held, q_open * (np.nan_to_num(new_px) - np.nan_to_num(px_open)), 0.0)))
        fills = getattr(self, "_fills", None)
        if fills is not None:
            traded = fills != 0
            price_pnl += float(np.sum(np.where(traded, fills * (np.nan_to_num(new_px) - self._fill_px), 0.0)))
            self._fills = None
        return {
            "pnl": pnl,
            "dividends": self.day_dividends,
            "costs": self.day_costs,
            "price_pnl": price_pnl,
            "equity": self.equity,
            "cash": self.cash,
            "traded_shares": self.day_traded_shares,
            "traded_notional": self.day_traded_notional,
        }


# --------------------------------------------------------------------------- pre-trade risk
@dataclass
class RiskResult:
    targets: pd.Series
    gross_scale: float = 1.0
    worst_case_scale: float = 1.0
    blocked: list[str] = field(default_factory=list)  # screened-out symbols with a non-zero target


class RiskManager:
    """Turns raw targets into compliant targets using only decision-time data (3PM prices)."""

    def __init__(self, config: BacktestConfig):
        self.config = config

    @staticmethod
    def normalize_targets(raw: pd.Series | None, positions: pd.Series) -> pd.Series:
        symbols = positions.index
        if raw is None:
            return positions.copy()
        raw = raw[~raw.index.duplicated(keep="last")]
        unknown = raw.index.difference(symbols)
        if len(unknown):
            raise KeyError(f"Targets contain unknown symbols: {list(unknown)[:5]}")
        arr = raw.astype(float).reindex(symbols).to_numpy(copy=True)
        arr[~symbols.isin(raw.index)] = 0.0  # omitted -> flat
        bad = ~np.isfinite(arr)  # NaN / inf -> hold
        arr[bad] = positions.to_numpy(dtype=float)[bad]
        return pd.Series(arr, index=symbols)

    def check(
        self,
        raw_targets: pd.Series | None,
        positions: pd.Series,
        price: pd.Series,
        blocked: np.ndarray | None = None,
    ) -> RiskResult:
        cfg = self.config
        t = self.normalize_targets(raw_targets, positions).to_numpy(copy=True)
        q = positions.to_numpy(dtype=float)
        p = price.reindex(positions.index).to_numpy(dtype=float)

        blocked_mask = np.zeros(len(t), dtype=bool)
        if blocked is not None:
            is_blocked = np.asarray(blocked, dtype=bool)
            blocked_mask = is_blocked & (t != 0)
            t[is_blocked] = 0.0

        tradable = np.isfinite(p) & (p > 0)
        t[~tradable] = q[~tradable]  # no valid 3PM price: keep the position
        pz = np.where(tradable, p, 0.0)

        gross = float(np.sum(np.abs(t) * pz))
        gross_scale = 1.0
        if gross > cfg.gmv_target:
            gross_scale = cfg.gmv_target / gross
            t = np.where(tradable, t * gross_scale, t)

        # worst case under the volume cap: gross-reducing orders fail, gross-increasing orders fill fully
        wc_scale = 1.0
        if cfg.worst_case_gmv_check:
            abs_q, abs_t = np.abs(q), np.abs(t)
            inc = np.where(tradable, np.maximum(abs_t - abs_q, 0.0), 0.0)
            base = float(np.sum(abs_q * pz))
            inc_dollars = float(np.sum(inc * pz))
            if base + inc_dollars > cfg.gmv_target and inc_dollars > 0:
                wc_scale = float(np.clip((cfg.gmv_target - base) / inc_dollars, 0.0, 1.0))
                grow = inc > 0
                new_abs = abs_q + wc_scale * inc
                t = np.where(grow, np.sign(t) * new_abs, t)
        targets = pd.Series(t, index=positions.index)
        return RiskResult(targets, gross_scale, wc_scale, list(positions.index[blocked_mask]))

    def calc_orders_from_targets(self, targets: pd.Series, positions: pd.Series) -> pd.Series:
        orders = targets - positions
        if self.config.whole_shares:
            orders = np.trunc(orders)
        return orders


# --------------------------------------------------------------------------- execution
@dataclass
class ExecutionReport:
    fills: pd.Series  # signed filled shares, full symbol index
    costs: pd.Series  # $ cost per symbol


class ExecutionHandler:
    """MOC execution at the official day-T close with the 3% volume cap and per-share costs."""

    def __init__(self, config: BacktestConfig):
        self.config = config

    def calc_max_fill(self, volume: pd.Series) -> pd.Series:
        v = volume.to_numpy(dtype=float)
        cap = np.where(np.isfinite(v) & (v > 0), self.config.participation_rate * v, 0.0)
        if self.config.whole_shares:
            cap = np.floor(cap + 1e-9)
        return pd.Series(cap, index=volume.index)

    def execute(self, orders: pd.Series, close: pd.Series, volume: pd.Series) -> ExecutionReport:
        idx = orders.index
        q = orders.to_numpy(dtype=float)
        px = close.reindex(idx).to_numpy(dtype=float)
        cap = self.calc_max_fill(volume.reindex(idx)).to_numpy()
        priced = np.isfinite(px) & (px > 0)
        filled = np.sign(q) * np.minimum(np.abs(q), cap)  # the remainder above the cap is cancelled
        filled = np.where(priced, filled, 0.0)
        costs = np.abs(filled) * self.config.cost_per_share
        return ExecutionReport(pd.Series(filled, index=idx), pd.Series(costs, index=idx))


# --------------------------------------------------------------------------- daily loop
@dataclass
class BacktestResult:
    strategy_name: str
    config: BacktestConfig
    daily: pd.DataFrame  # one row per trading date
    positions: pd.DataFrame  # shares held after the close, dates x symbols
    targets: pd.DataFrame = field(default_factory=pd.DataFrame)  # post-risk targets


class Backtester:
    def __init__(self, market: MarketData, strategy, config: BacktestConfig | None = None,
                 record_targets: bool = False):
        self.market = market
        self.strategy = strategy
        self.config = config or BacktestConfig()
        self.risk = RiskManager(self.config)
        self.execution = ExecutionHandler(self.config)
        self.record_targets = record_targets

    def run(self) -> BacktestResult:
        m, cfg = self.market, self.config
        symbols = m.symbols
        portfolio = Portfolio(symbols, cfg)

        close = m.eod["close"].to_numpy()
        volume = m.eod["volume"]
        dv01 = m.eod["dv01"].ffill().to_numpy() if "dv01" in m.eod else np.zeros_like(close)
        split = m.split_ratio.to_numpy()
        cash_div = m.cash_dividend.to_numpy()
        price_3pm = m.snap["price"]

        records, pos_rows, tgt_rows = [], [], {}
        warmup = int(getattr(self.strategy, "warmup", 0))
        blocked = m.get_excluded_mask() if cfg.clean_universe_only else None

        for i, date in enumerate(m.dates):
            portfolio.apply_corporate_actions(split[i], cash_div[i])
            positions = portfolio.positions
            # the strategy decides on EOD data through T-1 and the day-T 3PM price only
            ctx = DecisionContext(m, i, positions, cfg)
            in_warmup = i < warmup
            raw = None if in_warmup else self.strategy.generate_targets(ctx)

            risk = self.risk.check(raw, positions, price_3pm.iloc[i], blocked)
            order_qty = self.risk.calc_orders_from_targets(risk.targets, positions)
            # day-T close and volume enter only here, as execution inputs
            report = self.execution.execute(order_qty, m.eod["close"].iloc[i], volume.iloc[i])
            portfolio.apply_fills(report.fills.to_numpy(), close[i], report.costs.to_numpy())
            rec = portfolio.mark(close[i])

            gmv = portfolio.calc_gmv()
            rec.update(
                date=date,
                gmv=gmv,
                long_mv=portfolio.calc_long_mv(),
                short_mv=portfolio.calc_short_mv(),
                dv01=portfolio.calc_dv01(dv01[i]),
                n_positions=int(np.count_nonzero(portfolio.q)),
                n_orders=int(np.count_nonzero(order_qty.to_numpy())),
                n_blocked=len(risk.blocked),
                gross_scale=risk.gross_scale,
                worst_case_scale=risk.worst_case_scale,
                gmv_breach=gmv > cfg.gmv_cap + 1e-6,
                warmup=in_warmup,
            )
            records.append(rec)
            pos_rows.append(portfolio.q.copy())
            if self.record_targets:
                tgt_rows[date] = risk.targets

        daily = pd.DataFrame(records).set_index("date")
        daily["return"] = daily["pnl"] / cfg.initial_capital
        daily["turnover"] = daily["traded_notional"] / cfg.initial_capital
        if daily["gmv_breach"].any():
            logger.warning("GMV cap breached on %d day(s)", int(daily["gmv_breach"].sum()))
        return BacktestResult(
            strategy_name=getattr(self.strategy, "name", type(self.strategy).__name__),
            config=cfg,
            daily=daily,
            positions=pd.DataFrame(pos_rows, index=m.dates, columns=symbols),
            targets=pd.DataFrame(tgt_rows).T if tgt_rows else pd.DataFrame(),
        )


# --------------------------------------------------------------------------- performance metrics
SHARPE_AUDIT_THRESHOLD = 1.0  # a net-of-financing Sharpe above this is audited before it is reported


def calc_sharpe_ratio(returns: pd.Series, periods_per_year: int = 252, rf: float = 0.0) -> float:
    """Annualized Sharpe of per-period returns; `rf` is an annualized rate (the statement fixes it at 0)."""
    r = pd.Series(returns, dtype=float).dropna() - rf / periods_per_year
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return float("nan")
    return float(math.sqrt(periods_per_year) * r.mean() / sd)


def calc_equity_curve(pnl: pd.Series, initial_capital: float) -> pd.Series:
    return initial_capital + pd.Series(pnl, dtype=float).fillna(0.0).cumsum()


def calc_drawdowns(pnl: pd.Series, initial_capital: float) -> tuple[pd.Series, pd.Series]:
    """($ drawdown series, % drawdown series), positive loss magnitudes, with V_0 in the running max."""
    v = calc_equity_curve(pnl, initial_capital)
    m = np.maximum(v.cummax(), initial_capital)
    return m - v, 1.0 - v / m


def calc_max_drawdown(pnl: pd.Series, initial_capital: float) -> tuple[float, float]:
    if len(pnl) == 0:
        return 0.0, 0.0
    dd_d, dd_p = calc_drawdowns(pnl, initial_capital)
    return float(max(dd_d.max(), 0.0)), float(max(dd_p.max(), 0.0))


def get_bill_rate(market: MarketData, ticker: str = "SHV", lag: int = 1) -> pd.Series | None:
    """Annualized T-bill rate (decimal) per date: the `yield` field of a T-bill ETF, lagged and forward-filled."""
    if "yield" not in market.eod:
        return None
    try:
        sym = market.get_symbol(ticker)
    except KeyError:
        return None
    if sym not in market.eod["yield"].columns:
        return None
    y = market.eod["yield"][sym]
    y = y.where(y.between(-1.0, 15.0)).ffill().shift(lag).bfill()
    if y.isna().all():
        return None
    return y / 100.0


def calc_financing_charge(net_exposure: pd.Series, bill_rate: pd.Series, periods_per_year: int = 252) -> pd.Series:
    """$ financing cost on day T = net $ exposure carried from the T-1 close x bill rate / periods."""
    carried = pd.Series(net_exposure, dtype=float).shift(1).fillna(0.0)
    rate = pd.Series(bill_rate, dtype=float).reindex(carried.index).ffill().fillna(0.0)
    return carried * rate / periods_per_year


class PerformanceAnalyzer:
    def __init__(self, config: BacktestConfig | None = None):
        self.config = config or BacktestConfig()

    def calc_required_metrics(self, pnl: pd.Series) -> dict:
        """Project statement section 5: fixed-capital returns, rf = 0, ddof = 1, 252 observations a year."""
        c = self.config
        r = pnl / c.initial_capital
        dd_d, dd_p = calc_max_drawdown(pnl, c.initial_capital)
        return {
            "n_days": int(len(pnl)),
            "total_net_pnl": float(pnl.sum()),
            "annualized_net_pnl": float(c.periods_per_year * pnl.mean()) if len(pnl) else float("nan"),
            "annualized_return": float(c.periods_per_year * r.mean()) if len(r) else float("nan"),
            "annualized_vol": float(math.sqrt(c.periods_per_year) * r.std(ddof=1)) if len(r) > 1 else float("nan"),
            "sharpe": calc_sharpe_ratio(r, c.periods_per_year, c.risk_free_rate),
            "max_drawdown_usd": dd_d,
            "max_drawdown_pct": dd_p,
        }

    def calc_financing_adjusted_metrics(self, daily: pd.DataFrame, bill_rate: pd.Series) -> dict:
        """The same PnL after charging the T-bill rate on the net $ exposure (not part of the statement formula)."""
        c = self.config
        net = daily["long_mv"] + daily["short_mv"]
        charge = calc_financing_charge(net, bill_rate, c.periods_per_year)
        pnl_net = daily["pnl"] - charge
        s_net = calc_sharpe_ratio(pnl_net / c.initial_capital, c.periods_per_year)
        return {
            "avg_net_exposure": float(net.mean()),
            "annualized_financing_charge": float(c.periods_per_year * charge.mean()),
            "annualized_pnl_net_of_financing": float(c.periods_per_year * pnl_net.mean()),
            "sharpe_net_of_financing": s_net,
            "sharpe_audit_required": bool(np.isfinite(s_net) and s_net > SHARPE_AUDIT_THRESHOLD),
        }


def calc_drawdown_fraction(x: pd.Series) -> pd.Series:
    """Drawdown in fractions of starting capital (positive), V_0 included in the running max."""
    v = 1 + x.cumsum()
    return np.maximum(v.cummax(), 1.0) - v


def create_summary_table(market: MarketData, runs: dict, config: BacktestConfig | None = None) -> pd.DataFrame:
    """Headline statistics of every run in `runs`."""
    cfg = config or BacktestConfig()
    bill = get_bill_rate(market)
    rows = {}
    for name, r in runs.items():
        d = r["daily"].reindex(market.dates)
        fin = calc_financing_charge(d["long_mv"] + d["short_mv"], bill, 252).reindex(market.dates).fillna(0.0)
        net = d["pnl"].fillna(0.0) / cfg.initial_capital
        nf = net - fin / cfg.initial_capital
        rows[name] = {
            "Sharpe (project)": calc_sharpe_ratio(net), "Sharpe net of financing": calc_sharpe_ratio(nf),
            "Net-fin. Sharpe from 2020-04-03": calc_sharpe_ratio(nf["2020-04-03":]),
            "Net-fin. Sharpe ex-2020": calc_sharpe_ratio(nf[nf.index.year != 2020]),
            "Return net of financing %/yr": nf.mean() * 25200, "Vol %/yr": net.std() * np.sqrt(252) * 100,
            "Max drawdown %": calc_drawdown_fraction(nf).max() * 100,
            "COVID crash %": nf["2020-02-20":"2020-03-23"].sum() * 100,
            "Avg gross $MM": d["gmv"].mean() / 1e6, "Costs %/yr": d["costs"].mean() * 25200 / cfg.initial_capital,
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- charts and tables
def plot_result(result: BacktestResult, path: str | None = None):
    d, c = result.daily, result.config
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    axes[0].plot(d.index, d["pnl"].cumsum() / 1e6)
    axes[0].set_ylabel("Cum. net PnL ($MM)")
    axes[0].set_title(f"{result.strategy_name}")
    dd_usd, _ = calc_drawdowns(d["pnl"], c.initial_capital)
    axes[1].fill_between(d.index, -dd_usd / 1e6, 0, alpha=0.5)
    axes[1].set_ylabel("Drawdown ($MM)")
    axes[2].plot(d.index, d["gmv"] / 1e6)
    axes[2].axhline(c.gmv_cap / 1e6, ls="--", lw=1)
    axes[2].set_ylabel("GMV ($MM)")
    axes[3].plot(d.index, d["dv01"] / 1e3)
    axes[3].set_ylabel("DV01 ($K / -1bp)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
        plt.close(fig)
    return fig


def create_benchmark_table(market: MarketData, daily_dfs: dict[str, pd.DataFrame],
                           config: BacktestConfig | None = None):
    """Statement metrics per run and for $10MM long HYG; returns (table, cumulative return in % of capital)."""
    cfg = config or BacktestConfig()
    pa = PerformanceAnalyzer(cfg)
    idx, CAP = market.dates, cfg.initial_capital
    hyg = market.total_return[market.get_symbol("HYG")].reindex(idx).fillna(0.0)
    cols, eq = {}, {}
    for k, d in list(daily_dfs.items()) + [("HYG, $10MM long", None)]:
        pnl = d["pnl"].reindex(idx).fillna(0.0) if d is not None else hyg * CAP
        r = pa.calc_required_metrics(pnl)
        x = pnl / CAP
        cols[k] = {
            "Sharpe": r["sharpe"], "Sharpe excluding 2020": calc_sharpe_ratio(x[x.index.year != 2020]),
            "Annualized net PnL $k": r["annualized_net_pnl"] / 1e3, "Annualized vol %": 100 * r["annualized_vol"],
            "Max drawdown $k": r["max_drawdown_usd"] / 1e3, "Max drawdown %": 100 * r["max_drawdown_pct"],
            "2022 %": 100 * x.loc["2022"].sum(),
            "COVID crash (20 Feb - 23 Mar 2020) %": 100 * x.loc["2020-02-20":"2020-03-23"].sum(),
            "Total net PnL $MM": pnl.sum() / 1e6,
            "Avg gross $MM": d["gmv"].mean() / 1e6 if d is not None else 10.0,
            "Max gross $MM": d["gmv"].max() / 1e6 if d is not None else float((CAP * (1 + hyg).cumprod()).max() / 1e6),
            "Avg DV01 $ per -1bp": d["dv01"].mean() if d is not None else np.nan,
            "Annual costs $k": 252 * d["costs"].mean() / 1e3 if d is not None else 0.0,
        }
        eq[k] = x.cumsum() * 100
    return pd.DataFrame(cols), pd.DataFrame(eq)


def calc_strategy_returns(market: MarketData, run: dict, config: BacktestConfig | None = None) -> pd.DataFrame:
    """Daily return of each strategy in fractions of capital: its sized weights at T x the total return of T+1."""
    cfg = config or BacktestConfig()
    idx = market.dates
    tr = market.total_return.reindex(idx).fillna(0.0)
    names = list(run["names"])
    SW = {k: pd.DataFrame(0.0, index=idx, columns=market.symbols) for k in names}
    for date, frame in run["wh"].items():
        for k in frame.columns:
            SW[k].loc[date, frame.index] = frame[k].to_numpy()
    return pd.DataFrame({k: (SW[k].shift(1) * tr).sum(axis=1) * cfg.gmv_target / cfg.initial_capital for k in names})


def calc_alpha_information_ratio(y: pd.Series, x: pd.Series) -> float:
    """Annualized information ratio of the part of y that a regression on x does not explain."""
    d = pd.concat([y, x], axis=1).dropna()
    yy, xx = d.iloc[:, 0], d.iloc[:, 1]
    b = np.cov(yy, xx)[0, 1] / xx.var()
    e = yy - b * xx
    return float(np.sqrt(252) * e.mean() / e.std())


def create_strategy_table(market: MarketData, run: dict, labels: dict[str, str]):
    """Per-strategy statistics and the daily correlation matrix of strategy returns; returns (table, correlations)."""
    sp = calc_strategy_returns(market, run)
    book = sp.sum(axis=1)
    rows = {}
    for k in sp.columns:
        rest = book - sp[k]
        rows[labels[k]] = {
            "Sharpe as sized": calc_sharpe_ratio(sp[k]),
            "Sharpe ex-2020": calc_sharpe_ratio(sp[k][sp.index.year != 2020]),
            "Return %/yr": sp[k].mean() * 25200, "Share of PnL %": 100 * sp[k].sum() / book.sum(),
            "Vol %/yr": sp[k].std() * np.sqrt(252) * 100, "Corr with rest of book": sp[k].corr(rest),
            "Alpha IR vs rest of book": calc_alpha_information_ratio(sp[k], rest),
            "Corr with vol-managed": sp[k].corr(sp["vol_managed"]) if k != "vol_managed" else np.nan,
            "Alpha IR vs vol-managed": (calc_alpha_information_ratio(sp[k], sp["vol_managed"])
                                        if k != "vol_managed" else np.nan),
            "Avg gross in book $MM": run["diag"][f"gross_{k}"].mean() / 1e6,
            "COVID crash %": sp[k].loc["2020-02-20":"2020-03-23"].sum() * 100, "2022 %": sp[k].loc["2022"].sum() * 100,
        }
    return pd.DataFrame(rows).T, sp.rename(columns=labels).corr()
