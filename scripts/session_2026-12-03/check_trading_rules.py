import pathlib, pickle, sys, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
T, OUTD = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2])
sys.path.insert(0, str(T))
import numpy as np, pandas as pd
from src.config import BacktestConfig
from src.data_loader import DataLoader
from src.performance import PerformanceAnalyzer, bill_rate_from_market
m = DataLoader(T / "data").load(); cfg = BacktestConfig()
run = pickle.load(open(OUTD / "six_hazard.pkl", "rb")); d, pos = run["daily"], run["pos"]
close, vol, split, cash = m.eod["close"], m.eod["volume"], m.split_ratio, m.cash_dividend
print("config:", {k: getattr(cfg, k) for k in ("initial_capital", "gmv_cap", "gmv_target", "participation_rate", "cost_per_share", "whole_shares", "risk_free_rate", "periods_per_year", "dv01_scale")})
# fills: today's shares minus yesterday's shares after today's splits
prev = (pos.shift(1).fillna(0.0) * split.reindex_like(pos).fillna(1.0))
fills = pos - prev
# 1. cost
shares = fills.abs().sum(axis=1)
print("\n1. COST  $0.0035 x shares traded")
print("   engine traded_shares vs shares recomputed from positions: max difference %.6f shares" % (d["traded_shares"] - shares).abs().max())
print("   costs - 0.0035 x shares traded: max |difference| $%.8f over %d days ; total costs $%.2f on %.0f shares ; buys %.0f shares, sells %.0f shares" % (
    (d["costs"] - 0.0035 * shares).abs().max(), len(d), d["costs"].sum(), shares.sum(), fills.clip(lower=0).sum().sum(), -fills.clip(upper=0).sum().sum()))
tick = pd.Series({s: m.ticker_for(s) for s in m.symbols}); anch = ["SHY", "IEI", "IEF", "TLH", "TLT"]
hs = fills.abs().sum()[[m.symbol_for(t) for t in anch]].sum()
print("   of which Treasury hedge ETFs: %.0f shares, charged $%.2f (same rate)" % (hs, 0.0035 * hs))
print("   whole shares only: %s" % bool((fills.round() == fills).all().all()))
# 2. volume cap
cap = np.floor(0.03 * vol.reindex_like(pos).fillna(0.0) + 1e-9)
over = (fills.abs() - cap)
print("\n2. VOLUME CAP  fill <= 3%% of day-T volume, per ETF")
print("   fills above the cap: %d of %d non-zero fills ; largest fill as a share of that day's volume: %.4f%% ; fills exactly at the cap: %d" % (
    int((over > 1e-6).sum().sum()), int((fills != 0).sum().sum()), 100 * (fills.abs() / vol.reindex_like(pos).where(vol.reindex_like(pos) > 0)).max().max(), int(((fills != 0) & (over.abs() < 1e-6)).sum().sum())))
print("   fills on days with no close or zero volume: %d" % int(((fills != 0) & ~((close.reindex_like(pos) > 0) & (vol.reindex_like(pos) > 0))).sum().sum()))
# 3. execution at the close, PnL identity, independent recomputation
mark = close.reindex_like(pos).ffill()
price_pnl = (prev * (mark - (mark.shift(1) / split.reindex_like(pos).fillna(1.0)))).sum(axis=1)
div = (pos.shift(1).fillna(0.0) * cash.reindex_like(pos).fillna(0.0)).sum(axis=1)
indep = price_pnl + div - 0.0035 * shares
print("\n3. FILLS AT THE OFFICIAL CLOSE, CORPORATE ACTIONS")
print("   engine PnL vs PnL recomputed from positions, closes, recorded distributions and costs: max |difference| $%.4f ; total engine $%.2f vs recomputed $%.2f" % ((d["pnl"] - indep).abs().max(), d["pnl"].sum(), indep.sum()))
print("   engine identity pnl = price_pnl + dividends - costs: max |difference| $%.6f" % (d["pnl"] - (d["price_pnl"] + d["dividends"] - d["costs"])).abs().max())
print("   distributions received $%.0f on longs net of shorts over the sample (shorts pay: %s)" % (d["dividends"].sum(), bool((div[(pos.shift(1) < 0).any(axis=1)] != 0).any())))
# 4. capital and gross
gmv = (pos.abs() * mark).sum(axis=1)
print("\n4. CAPITAL AND GROSS  $10MM, cap $60MM")
print("   engine GMV vs recomputed sum|q| x close: max |difference| $%.2f ; max GMV $%.2fMM on %s ; days above $60MM: %d ; days above $57MM: %d ; average $%.2fMM" % (
    (d["gmv"] - gmv).abs().max(), gmv.max() / 1e6, gmv.idxmax().date(), int((gmv > 60e6).sum()), int((gmv > 57e6).sum()), gmv.mean() / 1e6))
# 5. funding
net = d["long_mv"] + d["short_mv"]; cashbal = d["cash"]
print("\n5. FUNDING  zero risk-free rate, financing, cash interest, borrow cost")
print("   cash changes not explained by trades, costs and distributions (would be interest or borrow fees): max $%.6f" % (
    (cashbal.diff().fillna(cashbal.iloc[0] - cfg.initial_capital) - (-(fills * close.reindex_like(pos)).sum(axis=1) - d["costs"] + d["dividends"])).abs().max()))
print("   average net $ exposure $%.2fMM, average cash balance $%.2fMM, min cash $%.2fMM, average short market value $%.2fMM" % (net.mean() / 1e6, cashbal.mean() / 1e6, cashbal.min() / 1e6, d["short_mv"].mean() / 1e6))
# 6. statement metrics
pa = PerformanceAnalyzer(cfg); req = pa.required_metrics(d["pnl"])
print("\n6. STATEMENT METRICS, six-strategy book (section 5 formulas)")
for k, v in req.items(): print("   %-22s %s" % (k, f"{v:,.4f}" if isinstance(v, float) else v))
print("   avg GMV $%.2fMM, max GMV $%.2fMM ; DV01 $ per -1bp: average %.0f, average |DV01| %.0f, max |DV01| %.0f ; warm-up days with no position: %d ; first position %s" % (
    d["gmv"].mean() / 1e6, d["gmv"].max() / 1e6, d["dv01"].mean(), d["dv01"].abs().mean(), d["dv01"].abs().max(), int((d["gmv"] == 0).sum()), d.index[(d["gmv"] > 0).to_numpy().argmax()].date()))
fa = pa.financing_adjusted(d, bill_rate_from_market(m)); print("   team's extra figure:", {k: round(v, 4) if isinstance(v, float) else v for k, v in fa.items()})
