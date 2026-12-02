"""Draw the six diagrams and build the deck from the UChicago template.

    python build_deck.py <work dir with template.pptx and deck_data.json> <results dir with sweep csv files>

Limits enforced and printed per slide: <= 100 words (slide text + diagram text), <= 5 bullets, 1 diagram, no text < 14pt.
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.enum.text import MSO_AUTO_SIZE  # noqa: E402
from pptx.util import Pt  # noqa: E402

HERE, RES = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
D = json.loads((HERE / "deck_data.json").read_text(encoding="utf-8"))
BUY, SELL, INK, MUTED, MAROON, GREY = "#2F7FB5", "#A4343A", "#1A1A1A", "#595959", "#800000", "#737373"
FS, BODY_PT = 14, 16
W, H = 5.38, 4.43  # the template's picture placeholder, inches
plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})
FIGTEXT = {}


def newfig(**adj):
    fig, ax = plt.subplots(figsize=(W, H), dpi=220)
    fig.subplots_adjust(**adj)
    return fig, ax


def save(fig, n, texts):
    FIGTEXT[n] = texts
    fig.savefig(HERE / f"fig{n}.png", dpi=220)
    plt.close(fig)


def top_legend(fig, handles, labels, ncol=1):
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=ncol, handlelength=1.2,
               handletextpad=0.6, labelspacing=0.35, borderaxespad=0.3, columnspacing=1.5)


# ---- numbers from the result tables
pairs = pd.read_csv(RES / "sweep_pairs.csv", index_col=[0, 1])
xs = pd.read_csv(RES / "sweep_xs.csv", index_col=[0, 1])
combo = pd.read_csv(RES / "engine_combo.csv", index_col=[0, 1])
S = lambda t, b, h: float(t.loc[(b, h), "statement"])  # noqa: E731
L, IGG, IGC, HYG_, NAV = "BKLN+SRLN vs HYG, data duration", "Hazard raw edge, IG", "IG spread carry + roll-down", "Hazard raw edge, HY", "NAV discount T-1 close"
N = {
    "loans60": S(pairs, L, 60), "bkln60": S(pairs, "BKLN vs HYG, data duration", 60), "igg20": S(xs, IGG, 20), "igg60": S(xs, IGG, 60),
    "hy5": S(xs, HYG_, 5), "hy60": S(xs, HYG_, 60), "nav60": S(xs, NAV, 60), "nav1": S(xs, NAV, 1), "igc20": S(xs, IGC, 20), "igc60": S(xs, IGC, 60),
    "port": float(combo.loc[("equal_gross", 60), "statement"]), "port_t": float(combo.loc[("equal_gross", 60), "t_statement"]),
    "port_pnl": float(combo.loc[("equal_gross", 60), "pnl_k"]), "port_dd": float(combo.loc[("equal_gross", 60), "maxdd_pct"]),
}
print("numbers:", {k: round(v, 2) for k, v in N.items()})

# ---- 1. loans vs HYG: the signal through time
z = pd.Series(D["loan_z"]["z"], index=pd.to_datetime(D["loan_z"]["dates"])).clip(-3, 3)
fig, ax = newfig(left=0.19, right=0.97, top=0.78, bottom=0.11)
ax.fill_between(z.index, 0, z.where(z > 0, 0.0), color=BUY, lw=0)
ax.fill_between(z.index, 0, z.where(z < 0, 0.0), color=SELL, lw=0)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_ylim(-3.3, 3.3)
ax.set_yticks([-3, 0, 3])
ax.set_ylabel("BKLN signal (z-score)")
ax.set_xlim(pd.Timestamp("2020-01-01"), z.index[-1])
ax.set_xticks(pd.to_datetime(["2020-01-01", "2022-01-01", "2024-01-01", "2026-01-01"]))
ax.set_xticklabels(["2020", "2022", "2024", "2026"])
t = ["Ratio above average: buy loans, sell HYG", "Ratio below average: sell loans, buy HYG"]
top_legend(fig, [Patch(color=BUY), Patch(color=SELL)], t)
save(fig, 1, t + ["BKLN signal (z-score)"])

# ---- 2. IG curve gap: one day's spreads against the fitted curve
ig = D["ig"]
x, y, f, e = (np.array(ig[k], dtype=float) for k in ("ttm", "gspread", "fitted", "edge"))
g, c = np.array(ig["grid"], dtype=float), np.array(ig["curve"], dtype=float)
day = pd.Timestamp(ig["date"]).strftime("%d %b %Y").lstrip("0")
fig, ax = newfig(left=0.17, right=0.97, top=0.96, bottom=0.17)
ax.plot(g, c, color=INK, lw=2, zorder=2)
for xi, yi, fi, ei in zip(x, y, f, e):
    ax.plot([xi, xi], [fi, yi], color=BUY if ei > 0 else SELL, lw=2, zorder=1)
ax.scatter(x, y, s=80, c=[BUY if v > 0 else SELL for v in e], edgecolor="white", linewidth=1.5, zorder=3)
for name, dx, ha in (("SPIB", -0.7, "right"), ("SCHJ", 0.7, "left"), ("SCHI", 0.7, "left")):
    i = ig["tickers"].index(name)
    ax.text(x[i] + dx, y[i], name, ha=ha, va="center", color=INK)
ax.set_xlim(0, 25)
ax.set_ylim(20, 125)
ax.set_xticks([0, 5, 10, 15, 20, 25])
ax.set_yticks([25, 50, 75, 100, 125])
ax.set_xlabel("Maturity (years)")
ax.set_ylabel("Spread (bp)")
t = ["Above curve: buy", "Below curve: sell", "Fitted curve"]
ax.legend([Line2D([], [], marker="o", ls="", color=BUY, ms=9), Line2D([], [], marker="o", ls="", color=SELL, ms=9), Line2D([], [], color=INK, lw=2)],
          t, loc="lower right", title=day, title_fontsize=FS, alignment="left", handletextpad=0.5, labelspacing=0.35, borderaxespad=0.2)
save(fig, 2, t + [day, "SPIB", "SCHJ", "SCHI", "Maturity (years)", "Spread (bp)"])

# ---- 3. HY curve gap: what the book holds on average
s = (pd.Series(D["hy"]["mean_w"], index=D["hy"]["tickers"]) * 100).sort_values()
fig, ax = newfig(left=0.17, right=0.97, top=0.86, bottom=0.17)
ax.barh(list(s.index), s.values, color=[BUY if v > 0 else SELL for v in s], height=0.62)
ax.axvline(0, color=MUTED, lw=0.8)
for i, v in enumerate(s):
    ax.text(v + (1.2 if v > 0 else -1.2), i, (f"{v:+.0f}%" if abs(v) >= 5 else f"{v:+.1f}%").replace("-", "−"), va="center", ha="left" if v > 0 else "right", color=INK)
ax.set_xlim(-42, 36)
ax.set_xticks([-30, -15, 0, 15, 30])
ax.set_xlabel("Average weight (% of gross)")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
t = ["Long", "Short"]
top_legend(fig, [Patch(color=BUY), Patch(color=SELL)], t, ncol=2)
save(fig, 3, t + list(s.index) + ["Average weight (% of gross)"])

# ---- 4. NAV discount: one fund's price against NAV and its own 60-day average
nv = D["nav"]["HYG"]
b = pd.Series(nv["basis"], index=pd.to_datetime(nv["dates"]), dtype=float).iloc[-250:]
m = pd.Series(nv["mean"], index=pd.to_datetime(nv["dates"]), dtype=float).iloc[-250:]
fig, ax = newfig(left=0.19, right=0.96, top=0.70, bottom=0.11)
ax.fill_between(b.index, m, b, where=(b < m).to_numpy(), color=BUY, lw=0, interpolate=True)
ax.fill_between(b.index, m, b, where=(b >= m).to_numpy(), color=SELL, lw=0, interpolate=True)
ax.plot(m.index, m, color=INK, lw=2, ls="--")
ax.set_ylabel("HYG price vs NAV (bp)")
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 5, 9)))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.set_xlim(b.index[0], b.index[-1])
t = ["Below its 60-day average", "Above its 60-day average", "60-day average"]
top_legend(fig, [Patch(color=BUY), Patch(color=SELL), Line2D([], [], color=INK, lw=2, ls="--")], t)
save(fig, 4, t + ["HYG price vs NAV (bp)"] + [d.strftime("%b %Y") for d in pd.date_range(b.index[0], b.index[-1], freq="MS") if d.month in (1, 5, 9)])

# ---- 5. IG carry + roll-down: where the curve is steep and where it is flat
cv = lambda q: float(np.interp(q, g, c))  # noqa: E731
fig, ax = newfig(left=0.17, right=0.97, top=0.96, bottom=0.17)
ax.plot(g, c, color=GREY, lw=2, zorder=1)
sh, lo = (g >= 2) & (g <= 5), (g >= 10) & (g <= 23)
ax.plot(g[sh], c[sh], color=BUY, lw=7, solid_capstyle="round", zorder=2)
ax.plot(g[lo], c[lo], color=SELL, lw=7, solid_capstyle="round", zorder=2)
ax.annotate("", xy=(2.9, cv(2.9) - 13), xytext=(5.9, cv(5.9) - 13), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2, mutation_scale=20))
t = ["Steep: large roll-down", "Book is long", "Flat: little roll-down", "Book is short"]
ax.text(6.6, 66, t[0] + "\n" + t[1], ha="left", va="top", color=INK, linespacing=1.3)
ax.text(10.2, 97, t[2] + "\n" + t[3], ha="left", va="top", color=INK, linespacing=1.3)
ax.set_xlim(0, 25)
ax.set_ylim(20, 125)
ax.set_xticks([0, 5, 10, 15, 20, 25])
ax.set_yticks([25, 50, 75, 100, 125])
ax.set_xlabel("Maturity (years)")
ax.set_ylabel("IG spread curve (bp)")
save(fig, 5, t + ["Maturity (years)", "IG spread curve (bp)"])

# ---- 6. portfolio: each strategy and the combination at the same hold
names = ["Loans vs HYG", "IG curve gap", "IG carry + roll-down", "HY curve gap", "Portfolio"]
vals = [N["loans60"], N["igg60"], N["igc60"], N["hy60"], N["port"]]
fig, ax = newfig(left=0.45, right=0.93, top=0.96, bottom=0.17)
ax.barh(names[::-1], vals[::-1], color=[MAROON if n == "Portfolio" else GREY for n in names[::-1]], height=0.6)
for i, v in enumerate(vals[::-1]):
    ax.text(v + 0.02, i, f"{v:.2f}", va="center", ha="left", color=INK, fontweight="bold" if i == 0 else "normal")
ax.set_xlim(0, 0.92)
ax.set_xticks([0, 0.4, 0.8])
ax.set_xlabel("Sharpe, 60-day hold")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.get_yticklabels()[0].set_fontweight("bold")
save(fig, 6, names + ["Sharpe, 60-day hold"])

# ---- 7. portfolio size: PnL against average gross, up to the gross limit
size = pd.read_csv(RES / "engine_combo_size.csv", index_col=[0, 1, 2]).loc[("equal_gross", 60)]
N.update({"max_pnl": float(size.loc[2.0, "pnl_k"]), "max_sharpe": float(size.loc[2.0, "sharpe"]), "max_gmv": float(size.loc[2.0, "avg_gmv"])})
sz = size.loc[[1.0, 1.25, 1.5, 2.0]]
fig, ax = newfig(left=0.19, right=0.96, top=0.95, bottom=0.17)
ax.axvline(60, color=MUTED, lw=2, ls="--")
ax.plot(sz["avg_gmv"], sz["pnl_k"], color=MAROON, lw=2, marker="o", ms=10, mec="white", mew=1.5)
lab = {1.0: ("\u00d71", -1.5, 20, "right"), 1.25: ("\u00d71.25", -1.5, 20, "right"), 1.5: ("\u00d71.5", 1.8, -30, "left"), 2.0: ("\u00d72 and above", -1.5, 26, "right")}
for k_, (txt, dx, dy, ha) in lab.items():
    ax.text(sz.loc[k_, "avg_gmv"] + dx, sz.loc[k_, "pnl_k"] + dy, txt, ha=ha, va="center", color=INK)
ax.text(58.5, 60, "$60MM cap", ha="right", va="center", color=INK)
ax.set_xlim(0, 66)
ax.set_ylim(0, 400)
ax.set_xticks([0, 20, 40, 60])
ax.set_yticks([0, 100, 200, 300, 400])
ax.set_xlabel("Average gross ($MM)")
ax.set_ylabel("Net PnL ($k a year)")
save(fig, 7, [v[0] for v in lab.values()] + ["$60MM cap", "Average gross ($MM)", "Net PnL ($k a year)"])

# ---- slide text
HEDGE = ("Hedge:", "Duration-matched Treasury ETFs.")
SLIDES = [
    ("Loans vs HYG", [
        ("Idea:", "Loan fund spreads move with HYG's spread: 20-day changes have a 0.72 correlation."),
        ("Signal:", "Loan spread ÷ HYG spread, measured against its own 120-day average."),
        ("Trade:", "Ratio above average: buy the loan fund, sell HYG. Below: the reverse."),
        HEDGE,
        ("Result:", f"Sharpe {N['loans60']:.2f} at a 60-day hold (BKLN alone: {N['bkln60']:.2f})."),
    ], "Diagram: trailing 120-day z-score of log(BKLN spread / HYG spread), lagged one day, clipped at +/-3. Correlation of 20-day g-spread changes with HYG: BKLN 0.72, SRLN 0.73. Sharpe = project statement formula, full backtest, both loan funds, data duration."),
    ("IG curve gap", [
        ("Idea:", "A smooth curve of spread against maturity fits the 13 IG funds with a median error of 6.7bp."),
        ("Signal:", "Fund spread minus the curve, refitted each day."),
        ("Trade:", "Buy funds above the curve, sell funds below."),
        HEDGE,
        ("Result:", f"Sharpe {N['igg20']:.2f} at a 20-day hold."),
    ], f"Diagram: g-spread against average maturity for the 13 IG funds on {day}, with the three-term Nelson-Siegel fit (weighted least squares). 6.7bp = median daily weighted RMSE. Weights are ranks of the gap, not a fixed threshold."),
    ("HY curve gap", [
        ("Idea:", "The same curve fit, applied to six high-yield funds."),
        ("Signal:", "Fund spread minus the fitted high-yield curve."),
        ("Trade:", "Long SJNK and SPHY on 99% of days; short SHYG and HYG on 98% or more."),
        HEDGE,
        ("Result:", f"Sharpe {N['hy5']:.2f} at a 5-day hold; {N['hy60']:.2f} at 60 days."),
    ], "Diagram: full-sample average of the daily rank weights (sum of absolute weights = 100%). Share of days long: SJNK 99.0%, SPHY 99.6%, HYG 1.5%, SHYG 0.0%. Mean gap to the curve: SJNK +35bp, SPHY +27bp, HYG -11bp, SHYG -46bp."),
    ("NAV discount", [
        ("Idea:", "An ETF's price differs from its net asset value (NAV); the gap's median half-life is 1.5 days."),
        ("Signal:", "Price ÷ NAV − 1, measured against the fund's own 60-day average."),
        ("Trade:", "Rank 25 credit funds within each group; buy the most discounted, sell the least."),
        HEDGE,
        ("Result:", f"Sharpe {N['nav60']:.2f} at a 60-day hold; negative at 1 day after costs."),
    ], f"Diagram: HYG close / NAV - 1 in bp over the last 250 trading days, against its trailing 60-day mean. Half-life from the lag-1 autocorrelation of the gap: 0.8 to 4.8 days across the 25 funds. 1-day hold Sharpe: {N['nav1']:.2f}."),
    ("IG carry + roll-down", [
        ("Idea:", "Carry is the spread. Roll-down is duration × the curve's slope: the price gain if the curve does not move."),
        ("Signal:", "Carry plus roll-down, per year of duration, for 13 IG funds."),
        ("Trade:", "Long the five shortest-maturity funds on 99.9% of days; short the five longest on 99%."),
        ("Hedge:", "Duration-matched Treasury ETFs; SHY is the largest leg."),
        ("Result:", f"Sharpe {N['igc20']:.2f} at a 20-day hold; largest loss in March 2020."),
    ], f"Diagram: the fitted IG spread curve on {day}. Long on at least 99.9% of days: SPSB, SCHJ, VCSH, IGSB, SPIB. Short on at least 99% of days: USIG, LQD, IGLB, SPLB, VCLT. Hedge legs, 90-day run, average $MM: SHY -19.3, IEI -3.3, IEF +1.5, TLH +2.8, TLT +0.1."),
    ("Portfolio of four strategies", [
        ("Holds:", "Loans vs HYG, IG curve gap, HY curve gap, IG carry + roll-down."),
        ("Weights:", "25% of gross each; 60-day hold."),
        ("Correlations:", "Daily PnL correlations between the four are −0.27 to 0.41."),
        ("Result:", f"Sharpe {N['port']:.2f} (t = {N['port_t']:.1f}); ${N['port_pnl']:.0f}k a year on $10MM; maximum drawdown {N['port_dd']:.1f}%."),
        ("Caveat:", "Strategies, weights and holding period were chosen on the same sample."),
    ], "One full backtest of the combined book (equal gross), $10MM capital, 3% volume cap, costs on every leg. Bars: project statement Sharpe at a 60-day hold."),
    ("Portfolio at the gross limit", [
        ("Maximum:", f"${N['max_pnl']:.0f}k a year ({N['max_pnl'] / 100:.1f}% of capital) at Sharpe {N['max_sharpe']:.2f}, at twice the earlier size."),
        ("Limit:", "The project caps gross exposure at $60MM; the backtester sizes to $57MM."),
        ("Ceiling:", "At ×2 the limit binds on 1,549 of 1,699 days; ×3 gives $322k."),
        ("Per dollar:", "$27.6MM long and $27.9MM short on average; PnL is 0.58% of gross a year."),
        ("Hedges:", "Treasury hedge legs are 18% of gross."),
    ], "Equal-gross combined book, 60-day hold, one full backtest per size (engine_combo_size.csv). 0.58% = annual PnL / average gross at size x2. 18% = average share of target gross in SHY, IEI, IEF, TLH, TLT. No run breached the $60MM cap; fills are complete at the 90th percentile."),
]

# ---- build from the template
prs = Presentation(str(HERE / "template.pptx"))
ids = prs.slides._sldIdLst
for sld in list(ids):
    prs.part.drop_rel(sld.rId)
    ids.remove(sld)
for ext in prs.part._element.xpath(".//p:extLst/p:ext"):
    if any("sectionLst" in ch.tag for ch in ext):
        ext.getparent().remove(ext)

# ---- footer lockup on the master: keep the university wordmark and its rule, type the unit name beside it
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import MSO_ANCHOR  # noqa: E402
from pptx.util import Inches  # noqa: E402

master = prs.slide_masters[0]
grp = next(s_ for s_ in master.shapes if s_.shape_type == 6)
kids = {s_.name: s_ for s_ in grp.shapes}
mark = kids["Picture 16"]
KEEP = 0.622  # share of the image width kept: shield, wordmark and the vertical rule
full_w = mark.width
mark.crop_right = 1 - KEEP
mark.width = int(full_w * KEEP)
mark._element.nvPicPr.cNvPr.set("descr", "The University of Chicago")
for nm in ("Picture 17", "Picture 18", "Straight Connector 8", "Straight Connector 20"):
    el = kids[nm]._element
    for blip in el.xpath(".//a:blip"):
        master.part.drop_rel(blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"))
    el.getparent().remove(el)
unit = grp.shapes.add_textbox(mark.left + mark.width + Inches(0.06), mark.top, Inches(3.4), mark.height)
unit._element.nvSpPr.cNvPr.set("id", "30")  # python-pptx picks an id above the 2^31 limit on a master
unit._element.nvSpPr.cNvPr.set("name", "Unit name")
utf = unit.text_frame
utf.margin_left = utf.margin_right = utf.margin_top = utf.margin_bottom = 0
utf.vertical_anchor = MSO_ANCHOR.MIDDLE
utf.word_wrap = False
ur = utf.paragraphs[0].add_run()
ur.text = "Financial Mathematics"
ur.font.size, ur.font.bold, ur.font.color.rgb = Pt(14), True, RGBColor(0xFF, 0xFF, 0xFF)
layout = next(lay for lay in prs.slide_layouts if lay.name == "Picture with Bullets")
print("layout placeholders:", [(ph.placeholder_format.idx, ph.name) for ph in layout.placeholders])
report = []
for n, (title, bullets, note) in enumerate(SLIDES, 1):
    sl = prs.slides.add_slide(layout)
    ph = {q.placeholder_format.idx: q for q in sl.placeholders}
    ph[0].text_frame.text = title
    pic = ph[1].insert_picture(str(HERE / f"fig{n}.png"))
    pic._element.nvPicPr.cNvPr.set("descr", note)
    tf = ph[13].text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    for i, (label, text) in enumerate(bullets):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.space_after = Pt(8)
        for txt, bold in ((label + " ", True), (text, False)):
            r = par.add_run()
            r.text, r.font.bold, r.font.size = txt, bold, Pt(BODY_PT)
    sl.notes_slide.notes_text_frame.text = note
    words = len(title.split()) + sum(len((a + " " + b).split()) for a, b in bullets) + sum(len(str(s_).split()) for s_ in FIGTEXT[n])
    report.append((n, title, words, len(bullets), 1, min(FS, BODY_PT)))
prs.save(str(HERE / "strategy_slides.pptx"))
print("\nslide | words (text + diagram) | bullets | diagrams | smallest text set, pt")
for r in report:
    print(f"  {r[0]} {r[1]:30} {r[2]:>4} {r[3]:>3} {r[4]:>3} {r[5]:>4}", "OK" if r[2] <= 100 and r[3] <= 5 else "OVER")
