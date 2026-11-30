"""Clean-ETF summary: fund characteristics and buy-and-hold total-return Sharpe ratios.

Run from the project repository root:  python etf_universe.py <output.json>
Inputs: the four course parquet files in data/ (EOD prices, dividends and splits, symbology, 3PM snapshot).

Return   = close-to-close total return: (split ratio x close + cash dividend) / previous close - 1.
Sharpe   = sqrt(252) x mean / standard deviation of daily returns.
  sh_ex  : return minus the T-bill rate / 252 (T-bill rate = SHV yield field, lagged one day).
  sh_rf0 : return with no rate subtracted (the project formula).
  sh_px  : price return only (no dividends), no rate subtracted.
Size, duration, g-spread and yield are the last valid values in the sample.
"""
import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
from src.data_loader import DataLoader  # noqa: E402
from src.performance import bill_rate_from_market  # noqa: E402
from src.research.panels import build_panels  # noqa: E402
from src.research.stats import sharpe  # noqa: E402

# ticker: (group, fund name, what it holds, status, where it is used)
S1, S5 = "1 Loans vs HYG pairs", "5 HY hazard raw edge"
SIG = "2 IG hazard raw edge; 3 IG carry + roll-down; 4 IG edge deviation z"
HEDGE = "Rates hedge in strategies 1 to 5"
INFO = {
    "BKLN": ("Loans", "Invesco Senior Loan", "Senior secured floating-rate bank loans", "In a strategy", S1),
    "SRLN": ("Loans", "SPDR Blackstone Senior Loan", "Senior secured loans, actively managed", "In a strategy", S1),
    "HYG": ("High yield", "iShares iBoxx $ High Yield Corporate", "Liquid USD high-yield corporate bonds", "In a strategy", S1 + "; " + S5),
    "JNK": ("High yield", "SPDR Bloomberg High Yield Bond", "Liquid USD high-yield corporate bonds", "In a strategy", S5),
    "USHY": ("High yield", "iShares Broad USD High Yield Corporate", "Broad USD high-yield corporate market", "In a strategy", S5),
    "SPHY": ("High yield", "SPDR Portfolio High Yield Bond", "Broad USD high-yield corporate market", "In a strategy", S5),
    "SHYG": ("High yield", "iShares 0-5 Year High Yield Corporate", "High-yield corporates maturing within 5 years", "In a strategy", S5),
    "SJNK": ("High yield", "SPDR Bloomberg Short Term High Yield", "High-yield corporates maturing within 5 years", "In a strategy", S5),
    "EUHY": ("High yield", "iShares Euro High Yield Corporate", "Euro-denominated high-yield corporate bonds", "Not used yet", ""),
    "SPSB": ("Investment grade", "SPDR Portfolio Short Term Corporate", "IG corporates, 1-3 years", "In a strategy", SIG),
    "IGSB": ("Investment grade", "iShares 1-5 Year IG Corporate", "IG corporates, 1-5 years", "In a strategy", SIG),
    "SCHJ": ("Investment grade", "Schwab 1-5 Year Corporate", "IG corporates, 1-5 years", "In a strategy", SIG),
    "VCSH": ("Investment grade", "Vanguard Short-Term Corporate", "IG corporates, 1-5 years", "In a strategy", SIG),
    "SPIB": ("Investment grade", "SPDR Portfolio Intermediate Term Corporate", "IG corporates, 1-10 years", "In a strategy", SIG),
    "IGIB": ("Investment grade", "iShares 5-10 Year IG Corporate", "IG corporates, 5-10 years", "In a strategy", SIG),
    "SCHI": ("Investment grade", "Schwab 5-10 Year Corporate", "IG corporates, 5-10 years", "In a strategy", SIG),
    "VCIT": ("Investment grade", "Vanguard Intermediate-Term Corporate", "IG corporates, 5-10 years", "In a strategy", SIG),
    "USIG": ("Investment grade", "iShares Broad USD IG Corporate", "IG corporates, all maturities", "In a strategy", SIG),
    "LQD": ("Investment grade", "iShares iBoxx $ IG Corporate", "Liquid IG corporates, all maturities", "In a strategy", SIG),
    "IGLB": ("Investment grade", "iShares 10+ Year IG Corporate", "IG corporates, 10 years and longer", "In a strategy", SIG),
    "SPLB": ("Investment grade", "SPDR Portfolio Long Term Corporate", "IG corporates, 10 years and longer", "In a strategy", SIG),
    "VCLT": ("Investment grade", "Vanguard Long-Term Corporate", "IG corporates, 10 years and longer", "In a strategy", SIG),
    "FLOT": ("Floating-rate notes", "iShares Floating Rate Bond", "IG floating-rate notes", "Not used yet", ""),
    "FLRN": ("Floating-rate notes", "SPDR Bloomberg IG Floating Rate", "IG floating-rate notes", "Not used yet", ""),
    "FLTR": ("Floating-rate notes", "VanEck IG Floating Rate", "IG floating-rate notes", "Not used yet", ""),
    "SHV": ("Treasuries", "iShares Short Treasury Bond", "Treasury bills under 1 year", "Reference only", "Financing-rate reference; not traded"),
    "SHY": ("Treasuries", "iShares 1-3 Year Treasury", "Treasuries, 1-3 years", "Rates hedge", HEDGE),
    "IEI": ("Treasuries", "iShares 3-7 Year Treasury", "Treasuries, 3-7 years", "Rates hedge", HEDGE),
    "IEF": ("Treasuries", "iShares 7-10 Year Treasury", "Treasuries, 7-10 years", "Rates hedge", HEDGE),
    "TLH": ("Treasuries", "iShares 10-20 Year Treasury", "Treasuries, 10-20 years", "Rates hedge", HEDGE),
    "TLT": ("Treasuries", "iShares 20+ Year Treasury", "Treasuries, 20 years and longer", "Rates hedge", HEDGE),
    "SCHO": ("Treasuries", "Schwab Short-Term U.S. Treasury", "Treasuries, 1-3 years", "Not used yet", ""),
    "SCHR": ("Treasuries", "Schwab Intermediate-Term U.S. Treasury", "Treasuries, 3-10 years", "Not used yet", ""),
    "GOVT": ("Treasuries", "iShares U.S. Treasury Bond", "Treasuries, all maturities", "Not used yet", ""),
    "SCHP": ("Treasuries", "Schwab U.S. TIPS", "Inflation-protected Treasuries", "Not used yet", ""),
    "AGG": ("US aggregate", "iShares Core U.S. Aggregate Bond", "US IG market: Treasuries, agency MBS, corporates", "Not used yet", ""),
    "BND": ("US aggregate", "Vanguard Total Bond Market", "US IG market: Treasuries, agency MBS, corporates", "Not used yet", ""),
    "SCHZ": ("US aggregate", "Schwab U.S. Aggregate Bond", "US IG market: Treasuries, agency MBS, corporates", "Not used yet", ""),
    "IUSB": ("US aggregate", "iShares Core Total USD Bond Market", "US aggregate plus USD high yield and EM", "Not used yet", ""),
    "BOND": ("US aggregate", "PIMCO Active Bond", "Actively managed multi-sector bonds", "Not used yet", ""),
    "EMB": ("Emerging markets", "iShares J.P. Morgan USD Emerging Markets Bond", "USD sovereign and quasi-sovereign EM bonds", "Not used yet", ""),
    "EMHY": ("Emerging markets", "iShares J.P. Morgan EM High Yield Bond", "USD high-yield EM sovereigns and corporates", "Not used yet", ""),
    "IGOV": ("International and municipal", "iShares International Treasury Bond", "Non-US developed government bonds, local currency", "Not used yet", ""),
    "ISHG": ("International and municipal", "iShares 1-3 Year International Treasury Bond", "Non-US developed government bonds, 1-3 years", "Not used yet", ""),
    "IAGG": ("International and municipal", "iShares Core International Aggregate Bond", "Non-US IG bonds, hedged to USD", "Not used yet", ""),
    "HYMB": ("International and municipal", "SPDR Nuveen High Yield Municipal Bond", "High-yield US municipal bonds", "Not used yet", ""),
}


def rnd(x, k):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


market = DataLoader(ROOT / "data").load()
p = build_panels(market)  # clean ETFs only
T = list(p.tickers)
missing = [t for t in T if t not in INFO]
assert not missing, missing
bill = bill_rate_from_market(market).reindex(p.ret.index).ffill()
sym = {t: market.symbol_for(t) for t in T}
close = p.close
split = market.split_ratio[[sym[t] for t in T]].set_axis(T, axis=1)
px = split * close / close.shift(1) - 1.0


def last(name, t):
    s = p.a(name)[t].dropna()
    return float(s.iloc[-1]) if len(s) else None


rows = []
for i, t in enumerate(INFO):
    if t not in T:
        continue
    r = p.ret[t].dropna()
    r = r[r.index > close[t].first_valid_index()]
    pr = px[t].reindex(r.index)
    fta = market.eod["fta"][sym[t]].dropna()
    g, fund, holds, status, use = INFO[t]
    rows.append({
        "order": i, "ticker": t, "group": g, "fund": fund, "holds": holds, "status": status, "use": use,
        "days": int(len(r)),
        "size_bn": rnd(fta.iloc[-1] / 1e3 if len(fta) else None, 1),
        "cap_mm": rnd(0.03 * (p.volume[t] * close[t]).iloc[-250:].median() / 1e6, 2),
        "duration": rnd(last("duration", t), 1), "gspread": rnd(last("gspread", t), 0), "yield": rnd(last("yield", t), 2),
        "ret": rnd(r.mean() * 252 * 100, 1), "div": rnd((r.mean() - pr.mean()) * 252 * 100, 1),
        "vol": rnd(r.std() * np.sqrt(252) * 100, 1),
        "sh_ex": rnd(sharpe(r - bill.reindex(r.index) / 252), 2), "sh_rf0": rnd(sharpe(r), 2), "sh_px": rnd(sharpe(pr), 2),
    })

meta = [
    {"label": "etf_universe.py", "value": pathlib.Path(__file__).read_text(encoding="utf-8"), "type": "code", "lang": "python"},
    {"label": "Input", "value": "Course data files: etf_data_eod.parquet, etf_dividends_splits.parquet, etf_symbology.parquet"},
    {"label": "Sample", "value": f"{p.ret.index[1].date()} to {p.ret.index[-1].date()}, {len(p.ret) - 1} daily returns"},
    {"label": "Mean T-bill rate", "value": f"{bill.mean() * 100:.2f}% a year"},
]
pathlib.Path(sys.argv[1]).write_text(json.dumps({"rows": rows, "meta": meta}, allow_nan=False), encoding="utf-8")
print(len(rows), "rows;", pd.Series([r["status"] for r in rows]).value_counts().to_dict())
print(pd.DataFrame(rows).drop(columns=["fund", "holds", "use", "order"]).to_string())
