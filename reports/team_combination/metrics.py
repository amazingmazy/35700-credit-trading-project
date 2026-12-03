"""Full-sample performance, correlation and information-ratio comparison of every team sleeve.

Usage: python metrics.py <sleeve pkl dir> <credit_rv results dir> <repo with data/> <out dir>
All returns are daily PnL / $10MM capital. Sharpe = sqrt(252)*mean/std over the full 1,699-day calendar.
"""
import json
import pathlib
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SL, RV, REPO, OUT = (pathlib.Path(a) for a in sys.argv[1:5])
sys.path.insert(0, str(REPO))
from src.data_loader import DataLoader  # noqa: E402

CAP = 1e7
SRC = {
    "C_core": RV / "core_only.pkl", "C_overlay": RV / "overlay_only.pkl", "C_credit_rv": RV / "credit_rv.pkl",
    "T_base": SL / "T_base.pkl", "T_volmgd": SL / "T_volmgd.pkl", "T_comboA": SL / "T_comboA.pkl",
    "M_loans20": SL / "M_loans20.pkl", "M_loans60": SL / "M_loans60.pkl", "M_hyedge60": SL / "M_hyedge60.pkl",
    "M_igcarry20": SL / "M_igcarry20.pkl", "M_iggap20": SL / "M_iggap20.pkl", "M_nav60": SL / "M_nav60.pkl",
}
D = {k: pickle.load(open(p, "rb"))["daily"] for k, p in SRC.items()}
idx = D["T_volmgd"].index
R = pd.DataFrame({k: d["pnl"].reindex(idx).fillna(0) / CAP for k, d in D.items()})
G = pd.DataFrame({k: d["gmv"].reindex(idx).fillna(0) for k, d in D.items()})

m = DataLoader(REPO / "data").load()
tr = m.total_return.rename(columns=lambda s: m.ticker_for(s))
B = tr[["HYG", "LQD", "IEF"]].reindex(idx).fillna(0)
B["HYG_xIEF"] = B["HYG"] - B["IEF"]
B["LQD_xIEF"] = B["LQD"] - B["IEF"]


def sharpe(x):
    return np.sqrt(252) * x.mean() / x.std() if x.std() > 0 else np.nan


def live_start(k):
    nz = G[k][G[k] > 0]
    return nz.index[0] if len(nz) else idx[0]


def stats(k):
    r = R[k]
    cum = r.cumsum()
    dd = cum.cummax() - cum
    neg = r[r < 0]
    yr = r.groupby(r.index.year).sum() * 100
    i = r.index
    st = live_start(k)
    return {
        "start": str(st.date()),
        "total_pnl_mm": r.sum() * CAP / 1e6, "total_ret_pct": r.sum() * 100,
        "ann_ret_pct": r.mean() * 252 * 100, "vol_pct": r.std() * np.sqrt(252) * 100,
        "sharpe": sharpe(r), "sharpe_ex2020": sharpe(r[i.year != 2020]),
        "sharpe_live": sharpe(r[i >= st]),
        "sortino": np.sqrt(252) * r.mean() / np.sqrt((neg ** 2).sum() / len(r)),
        "maxdd_pct": dd.max() * 100, "calmar": r.mean() * 252 / dd.max() if dd.max() > 0 else np.nan,
        "worst_day_pct": r.min() * 100, "best_day_pct": r.max() * 100,
        "skew": r[i >= st].skew(), "hit_pct": (r[i >= st] > 0).mean() * 100,
        "avg_gmv_mm": G[k][i >= st].mean() / 1e6,
        "mar2020_pct": r[(i >= "2020-02-20") & (i < "2020-04-01")].sum() * 100,
        "y2022_pct": r[i.year == 2022].sum() * 100,
        "by_year": {int(y): float(v) for y, v in yr.items()},
    }


def ir_vs(y, X):
    """OLS of y on X (+const). Alpha (ann %), residual vol (ann %), IR = alpha/residual vol, t(alpha), betas, R2."""
    Xc = np.column_stack([np.ones(len(X)), X.to_numpy()])
    b, *_ = np.linalg.lstsq(Xc, y.to_numpy(), rcond=None)
    e = y.to_numpy() - Xc @ b
    n, p = Xc.shape
    s2 = e @ e / (n - p)
    se = np.sqrt(s2 * np.linalg.inv(Xc.T @ Xc)[0, 0])
    return {"alpha_pct": b[0] * 252 * 100, "te_pct": np.sqrt(s2 * 252) * 100,
            "ir": b[0] / np.sqrt(s2) * np.sqrt(252), "t_alpha": b[0] / se,
            "betas": {c: float(v) for c, v in zip(X.columns, b[1:])}, "r2": 1 - e.var() / y.var()}


S = {k: stats(k) for k in R}
pd.DataFrame(S).T.drop(columns="by_year").to_csv(OUT / "metrics_sleeves.csv")

corr_full = R.corr()
wk = R.resample("W-FRI").sum()
corr_wk = wk.corr()
corr_full.to_csv(OUT / "corr_full_daily.csv")
corr_wk.to_csv(OUT / "corr_full_weekly.csv")

# --- IR vs passive credit, on the full sample, the window where our core is live, and ex-2020
common = R.index >= pd.Timestamp(S["C_core"]["start"])
WINS = {"full": np.ones(len(R), bool), "common": common, "ex2020": R.index.year != 2020}
IR = {}
for k in ["C_core", "T_volmgd", "T_base", "C_credit_rv", "T_comboA"]:
    for win, mask in WINS.items():
        IR[f"{k}|{win}|HYG_xIEF"] = ir_vs(R[k][mask], B[["HYG_xIEF"]][mask])
        IR[f"{k}|{win}|HYG+LQD+IEF"] = ir_vs(R[k][mask], B[["HYG", "LQD", "IEF"]][mask])
# head to head: alpha of each vs the other (spanning test), and vs the rest of the team
rest = ["C_overlay", "M_loans60", "M_hyedge60", "M_igcarry20", "M_iggap20", "M_nav60"]
for a, b in [("C_core", "T_volmgd"), ("T_volmgd", "C_core")]:
    for win in ["common", "ex2020"]:
        mask = WINS[win]
        IR[f"{a}|{win}|vs_{b}"] = ir_vs(R[a][mask], R[[b]][mask])
        IR[f"{a}|{win}|vs_rest"] = ir_vs(R[a][mask], R[rest][mask])
        IR[f"{a}|{win}|vs_{b}+rest"] = ir_vs(R[a][mask], R[[b] + rest][mask])
diff = (R["C_core"] - R["T_volmgd"])[common]
IR["core_minus_volmgd|common|raw"] = {"alpha_pct": diff.mean() * 25200, "te_pct": diff.std() * np.sqrt(252) * 100,
                                      "ir": sharpe(diff)}
sc = R["C_core"][common].std() / R["T_volmgd"][common].std()
d2 = R["C_core"][common] - sc * R["T_volmgd"][common]
IR["core_minus_volmgd|common|volmatched"] = {"alpha_pct": d2.mean() * 25200, "te_pct": d2.std() * np.sqrt(252) * 100,
                                             "ir": sharpe(d2), "scale": sc}
for k in ["HYG", "LQD", "IEF", "HYG_xIEF"]:
    for win, mask in WINS.items():
        x = B[k][mask]
        IR[f"bench|{k}|{win}"] = {"sharpe": sharpe(x), "vol_pct": x.std() * np.sqrt(252) * 100,
                                  "ann_ret_pct": x.mean() * 25200}
json.dump(IR, open(OUT / "ir.json", "w"), indent=1, default=float)

# --- chart payload (weekly points)
pairs = [("C_core", "T_volmgd"), ("C_core", "C_overlay"), ("C_credit_rv", "T_comboA"),
         ("T_volmgd", "M_loans60"), ("C_core", "M_hyedge60"), ("M_hyedge60", "M_igcarry20")]
W = "W-FRI"
cum = R.cumsum()
payload = {
    "dates": [d.strftime("%Y-%m-%d") for d in cum.resample(W).last().index],
    "cum_mm": {k: (cum[k].resample(W).last() * CAP / 1e6).round(4).tolist() for k in R},
    "bench_cum_pct": {"HYG_xIEF": (B["HYG_xIEF"].cumsum().resample(W).last() * 100).round(3).tolist()},
    "roll_vol": {k: (R[k].where(R.index >= pd.Timestamp(S[k]["start"])).rolling(63).std() * np.sqrt(252) * 100)
                 .resample(W).last().round(3).tolist() for k in R},
    "roll_corr": {f"{a}|{b}": R[a].rolling(126).corr(R[b]).resample(W).last().round(3).tolist() for a, b in pairs},
    "dd_pct": {k: (-(cum[k].cummax() - cum[k]) * 100).resample(W).last().round(3).tolist() for k in R},
    "corr_daily": corr_full.round(3).values.tolist(), "corr_weekly": corr_wk.round(3).values.tolist(),
    "names": list(R.columns), "stats": S, "ir": IR,
}
txt = json.dumps(payload, default=float).replace("NaN", "null")
(OUT / "dash.json").write_text(txt)

# --- page datasets: JSON {rows, meta}, each carrying this script's own text
LABEL = {
    "C_core": ("Ours", "Core (long credit)"), "C_overlay": ("Ours", "Residual-reversion overlay"),
    "C_credit_rv": ("Ours", "credit_rv blend"), "T_base": ("Tanvi", "Hedged credit base"),
    "T_volmgd": ("Tanvi", "Vol-managed credit"), "T_comboA": ("Tanvi", "Combo A blend"),
    "M_loans20": ("Michael", "Loans vs HYG, 20d hold"), "M_loans60": ("Michael", "Loans vs HYG, 60d hold"),
    "M_hyedge60": ("Michael", "HY curve edge"), "M_igcarry20": ("Michael", "IG carry"),
    "M_iggap20": ("Michael", "IG curve gap"), "M_nav60": ("Michael", "NAV discount"),
}
META = [{"label": "metrics.py", "value": pathlib.Path(__file__).read_text(), "type": "code", "lang": "python"},
        {"label": "Input", "value": "Standalone engine runs, 40-ETF universe, $10MM capital: credit_rv results "
                                    "(core_only, overlay_only, credit_rv .pkl) and team sleeve .pkl files from sleeves.py"}]


def dump(name, rows):
    rows = json.loads(json.dumps(rows, default=float).replace("NaN", "null"))
    (OUT / f"page_{name}.json").write_text(json.dumps({"rows": rows, "meta": META}))


def f(x, n=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


dump("sleeves", [{"sleeve": k, "owner": LABEL[k][0], "name": LABEL[k][1], **{
    c: (v if c == "start" else f(v)) for c, v in s.items() if c != "by_year"}} for k, s in S.items()])
dump("annual", [{"sleeve": k, "owner": LABEL[k][0], "name": LABEL[k][1],
                 **{f"y{y}": f(v, 3) for y, v in s["by_year"].items()}} for k, s in S.items()])
dump("corr", [{"a": a, "b": b, "daily": f(corr_full.loc[a, b], 3), "weekly": f(corr_wk.loc[a, b], 3)}
              for a in R for b in R])
wkdates = cum.resample(W).last().index
wrows = []
for j, d in enumerate(wkdates):
    row = {"date": d.strftime("%Y-%m-%d")}
    for k in R:
        row[f"cum_{k}"] = payload["cum_mm"][k][j]
        row[f"dd_{k}"] = payload["dd_pct"][k][j]
        row[f"vol_{k}"] = f(payload["roll_vol"][k][j], 3)
    for pr in payload["roll_corr"]:
        row["rc_" + pr.replace("|", "__")] = f(payload["roll_corr"][pr][j], 3)
    wrows.append(row)
dump("weekly", wrows)
irrows = []
for key, v in IR.items():
    if key.startswith("bench"):
        continue
    parts = key.split("|")
    irrows.append({"key": key, "sleeve": parts[0], "window": parts[1], "benchmark": parts[2],
                   **{c: f(v.get(c), 4) for c in ["alpha_pct", "te_pct", "ir", "t_alpha", "r2"]},
                   "betas": ", ".join(f"{a} {b:.2f}" for a, b in v.get("betas", {}).items())})
for key, v in IR.items():
    if key.startswith("bench"):
        _, b, win = key.split("|")
        irrows.append({"key": key, "sleeve": b, "window": win, "benchmark": "passive",
                       "sharpe": f(v["sharpe"]), "vol_pct": f(v["vol_pct"]), "ann_ret_pct": f(v["ann_ret_pct"])})
dump("ir", irrows)

pd.set_option("display.width", 250)
print(pd.DataFrame(S).T.drop(columns="by_year").round(2).to_string())
print(pd.DataFrame({k: v["by_year"] for k, v in S.items()}).T.round(1).to_string())
print(corr_full.round(2).to_string())
print(corr_wk.round(2).to_string())
for k, v in IR.items():
    print(k, {a: round(b, 3) for a, b in v.items() if a != "betas"},
          {a: round(b, 2) for a, b in v.get("betas", {}).items()})
