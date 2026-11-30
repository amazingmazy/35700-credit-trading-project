"""Why is SHV's Sharpe over T-bills not zero? Decompose the gap. Run from the repo root."""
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

pd.set_option("display.width", 200)
market = DataLoader(ROOT / "data").load()
p = build_panels(market)
bill = bill_rate_from_market(market).reindex(p.ret.index).ffill()
r = p.ret["SHV"].dropna()
b = bill.reindex(r.index)
ex = r - b / 252

print("== SHV, full sample ==")
print(f"mean return x252        {r.mean() * 252 * 100:.3f} %/yr")
print(f"mean bill rate          {b.mean() * 100:.3f} %/yr")
print(f"mean excess x252        {ex.mean() * 252 * 100:.3f} %/yr")
print(f"vol of return           {r.std() * np.sqrt(252) * 100:.3f} %/yr")
print(f"vol of excess           {ex.std() * np.sqrt(252) * 100:.3f} %/yr")
print(f"Sharpe over bills       {sharpe(ex):.2f}")
print(f"t-stat of mean excess   {ex.mean() / ex.std() * np.sqrt(len(ex)):.2f}")
days = (r.index[-1] - r.index[0]).days
print(f"returns {len(r)}, calendar years {days / 365.25:.2f}, trading days per calendar year {len(r) / (days / 365.25):.1f}")
print(f"geometric return per calendar year {((1 + r).prod() ** (365.25 / days) - 1) * 100:.3f} %")
print(f"bill rate accrued /252 per trading day, total per calendar year {(b / 252).sum() / (days / 365.25) * 100:.3f} %")
print(f"bill rate accrued by calendar days /365 {((b * pd.Series(r.index, index=r.index).diff().dt.days.fillna(1)) / 365).sum() / (days / 365.25) * 100:.3f} %")

print("\n== SHV by year (sums of daily values, %) ==")
df = pd.DataFrame({"ret": r, "bill": b / 252, "ex": ex})
g = df.groupby(df.index.year)
print((pd.DataFrame({"ret": g["ret"].sum(), "bill/252": g["bill"].sum(), "gap": g["ex"].sum()}) * 100).round(3).assign(n=g["ret"].count()))

print("\n== yield field for SHV: raw, last 3 and first 3 ==")
y = p.a("yield")["SHV"].dropna()
print(y.head(3).to_string(), "\n", y.tail(3).to_string())

print("\n== Sharpe under three choices of rate ==")
shv = p.ret["SHV"]
rows = []
for t in ["SHV", "SHY", "SCHO", "IEI", "IEF", "TLT", "VCSH", "LQD", "FLOT", "HYG", "BKLN", "SJNK"]:
    x = p.ret[t].dropna()
    x = x[x.index > p.close[t].first_valid_index()]
    d = (x - shv.reindex(x.index)).dropna()
    rows.append({"ticker": t, "over yield-field bills": round(sharpe(x - bill.reindex(x.index) / 252), 2),
                 "over SHV's own return": round(sharpe(d), 2) if d.std() > 0 else float("nan"), "rf = 0": round(sharpe(x), 2)})
print(pd.DataFrame(rows).to_string(index=False))
