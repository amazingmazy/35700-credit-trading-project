"""Charts for Project Slides v3: executive-summary PnL, six-strategy correlation heatmap, base long credit.

    python deck_v3_charts.py <results/session_2026-12-03 dir>

Reads exec_summary_equity_pct_statement_basis.csv (cumulative PnL, % of $10MM, statement basis: no financing charge)
and team_six_hazard_corr_daily.csv, both written earlier this session from the engine runs on the 40-ETF universe.
The first two charts follow the look of slides 11 and 14 of Project Slides v2; the third follows slides 1-5.
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = pathlib.Path(sys.argv[1]); OUT = D / "deck_v3"; OUT.mkdir(exist_ok=True)
BG, GRID, TICK, NAVY, ORANGE, GREY = "#F7F6F2", "#DDDCD6", "#5F6672", "#14213D", "#D9822B", "#9A9A96"

eq = pd.read_csv(D / "exec_summary_equity_pct_statement_basis.csv", index_col=0, parse_dates=True)
team, base, raw, hyg = [eq[c] for c in eq.columns]

# ---- 1. executive summary: 7.08 x 3.96 in at 200 dpi, shown 5.90 in wide on the slide
plt.rcdefaults()
fig, ax = plt.subplots(figsize=(7.08, 3.96), dpi=200, facecolor=BG)
ax.set_facecolor(BG)
ax.plot(hyg.index, hyg, color=GREY, lw=0.9, label="HYG, $10MM long")
ax.plot(base.index, base, color=ORANGE, lw=1.2, label="Base long credit")
ax.plot(team.index, team, color=NAVY, lw=1.9, label="Team book")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color(TICK)
ax.tick_params(colors=TICK, labelsize=10)
ax.set_ylabel("cumulative PnL, % of $10MM", fontsize=10, color=NAVY)
ax.legend(loc="upper left", frameon=False, fontsize=10)
fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.09)
fig.savefig(OUT / "exec_pnl.png", dpi=200, facecolor=BG); plt.close(fig)

# ---- 2. correlation heatmap, 840 x 799 px
c = pd.read_csv(D / "team_six_hazard_corr_daily.csv", index_col=0)
lab = ["Base long", "Overlay", "Loans/HYG", "HY spread carry", "IG carry", "IG gap"]
fig, ax = plt.subplots(figsize=(8.40, 7.99), dpi=100, facecolor=BG)
ax.imshow(c.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
n = len(c)
for i in range(n):
    for j in range(n):
        v = c.iat[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=15, color="white" if abs(v) > 0.6 else NAVY)
ax.set_xticks(range(n)); ax.set_yticks(range(n))
ax.set_xticklabels(lab, rotation=40, ha="right", fontsize=16, color=TICK); ax.set_yticklabels(lab, fontsize=16, color=TICK)
ax.tick_params(colors=TICK)
for s in ax.spines.values(): s.set_color(TICK)
fig.subplots_adjust(left=0.25, right=0.985, top=0.985, bottom=0.25)
fig.savefig(OUT / "corr6.png", dpi=100, facecolor=BG); plt.close(fig)
off = c.to_numpy()[np.triu_indices(n, 1)]
print("pairwise correlations: mean %.3f min %.2f max %.2f" % (off.mean(), off.min(), off.max()))

# ---- 3. base long credit, the format of slides 1-5 (5.38 x 4.43 in at 220 dpi)
BUY, INK, MUTED = "#2F7FB5", "#1A1A1A", "#595959"
FS = 14
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans"], "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})
fig, ax = plt.subplots(figsize=(5.38, 4.43), dpi=220)
fig.subplots_adjust(left=0.17, right=0.97, top=0.84, bottom=0.12)
ax.plot(raw.index, raw, color="#A4343A", lw=1.3, label="Constant size")
ax.plot(base.index, base, color=BUY, lw=1.8, label="Scaled by volatility")
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_ylabel("Cumulative PnL (% of $10MM)")
ax.set_xticks(pd.to_datetime(["2020-01-01", "2022-01-01", "2024-01-01", "2026-01-01"])); ax.set_xticklabels(["2020", "2022", "2024", "2026"])
h, l = ax.get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(0.08, 0.99), handlelength=1.2, labelspacing=0.3)
fig.savefig(OUT / "base_long_credit.png", dpi=220); plt.close(fig)
print("base: end %.1f / %.1f, min %.1f / %.1f" % (base.iloc[-1], raw.iloc[-1], base.min(), raw.min()))
print("written to", OUT)

# ---- 4. PnL by calendar year, team book against base long credit (summary slide), 1194 x 694 px
plt.rcdefaults()
yr = pd.DataFrame({"Team book": team.diff().fillna(0.0), "Base long credit": base.diff().fillna(0.0)})
by = yr.groupby(yr.index.year).sum()
fig, ax = plt.subplots(figsize=(11.94, 6.94), dpi=100, facecolor=BG)
ax.set_facecolor(BG)
x = np.arange(len(by)); wd = 0.38
ax.bar(x - wd / 2, by["Team book"], wd, color=NAVY, label="Team book")
ax.bar(x + wd / 2, by["Base long credit"], wd, color=ORANGE, label="Base long credit")
ax.axhline(0, color=TICK, lw=1)
ax.set_xticks(x); ax.set_xticklabels([str(v) if v != by.index[-1] else f"{v}\nto 23 Oct" for v in by.index])
ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color(TICK)
ax.tick_params(colors=TICK, labelsize=17)
ax.set_ylabel("net PnL by year, % of $10MM", fontsize=17, color=NAVY)
ax.legend(loc="upper right", frameon=False, fontsize=17)
fig.subplots_adjust(left=0.1, right=0.98, top=0.96, bottom=0.14)
fig.savefig(OUT / "pnl_by_year.png", dpi=100, facecolor=BG); plt.close(fig)
by.round(2).to_csv(OUT / "pnl_by_year.csv")
print(by.round(2).to_string())
