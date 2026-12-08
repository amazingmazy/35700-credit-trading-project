"""Build Project Slides v3 from the unpacked v2 deck in ./w (after add_slide.py made slides 15-20).

Order of the new deck (file each one lives in):
 1 exec summary (14)   2 universe (15)   3 base long credit (19)   4 strategy table (8)   5 correlations (11)
 6 overlay (9)   7 loans (1)   8 IG gap (2)   9 HY gap (3)   10 IG carry (5)   11 full-sample choices (16)
 12 summary (20)   13 questions (17)   14-16 backup (10, 12, 13)   17 internal questions (18)
Dropped: 4, 6, 7.
"""
import copy
import re
import shutil
from lxml import etree

W = "w/ppt/"
NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
A, P = "{%s}" % NS["a"], "{%s}" % NS["p"]
A16 = "{http://schemas.microsoft.com/office/drawing/2014/main}"
EMU = 914400


def emu(x):
    return str(int(round(x * EMU)))


def load(path):
    return etree.parse(path)


def save(tree, path):
    tree.write(path, xml_declaration=True, encoding="UTF-8", standalone=True)


def sp_by_id(tree, i):
    for el in tree.getroot().iter(P + "sp", P + "pic", P + "graphicFrame"):
        nv = el.find(".//p:cNvPr", NS)
        if nv is not None and nv.get("id") == str(i):
            return el
    raise KeyError(i)


def set_text(sp, text):
    """One paragraph, one run: keep the first paragraph's first run (its formatting) and set its text."""
    tb = sp.find("p:txBody", NS)
    ps = tb.findall("a:p", NS)
    for extra in ps[1:]:
        tb.remove(extra)
    runs = ps[0].findall("a:r", NS)
    for extra in runs[1:]:
        ps[0].remove(extra)
    runs[0].find("a:t", NS).text = text


def set_bullets(sp, items):
    """Michael's slides: paragraphs of [bold label][text]."""
    ps = sp.find("p:txBody", NS).findall("a:p", NS)
    assert len(ps) == len(items), (len(ps), len(items))
    for p_, (lab, txt) in zip(ps, items):
        r = p_.findall("a:r", NS)
        r[0].find("a:t", NS).text = lab + ": "
        r[1].find("a:t", NS).text = txt


def move(sp, x=None, y=None, cx=None, cy=None):
    xf = sp.find(".//a:xfrm", NS)
    if xf is None:
        xf = sp.find("p:xfrm", NS)
    off, ext = xf.find("a:off", NS), xf.find("a:ext", NS)
    if x is not None: off.set("x", emu(x))
    if y is not None: off.set("y", emu(y))
    if cx is not None: ext.set("cx", emu(cx))
    if cy is not None: ext.set("cy", emu(cy))


def remove(tree, *ids):
    for i in ids:
        el = sp_by_id(tree, i)
        el.getparent().remove(el)


def clone_text(tree, src_id, new_id, name, x, y, cx, cy, text):
    src = sp_by_id(tree, src_id)
    new = copy.deepcopy(src)
    nv = new.find(".//p:cNvPr", NS)
    nv.set("id", str(new_id)); nv.set("name", name)
    src.getparent().append(new)
    move(new, x, y, cx, cy)
    set_text(new, text)
    return new


def set_table(gf, widths, header, rows, x=None, y=None):
    """Rebuild a table from its own header / body / last-row cells. widths in inches."""
    tbl = gf.find(".//a:tbl", NS)
    grid = tbl.find("a:tblGrid", NS)
    trs = tbl.findall("a:tr", NS)
    tH, tB, tL = trs[0], trs[1], trs[-1]
    gcol = grid.findall("a:gridCol", NS)[0]
    n = len(widths)

    def pick(cells, j):
        return cells[0] if j == 0 else cells[-1] if j == n - 1 else cells[1]

    def make_row(tmpl, texts, k):
        cells = tmpl.findall("a:tc", NS)
        tr = etree.SubElement(tbl, A + "tr"); tr.set("h", tmpl.get("h"))
        for j, t in enumerate(texts):
            tc = copy.deepcopy(pick(cells, j))
            tt = tc.find(".//a:t", NS)
            if tt is not None:
                tt.text = t
            elif t:  # an empty template cell: borrow the run of its neighbour
                run = copy.deepcopy(cells[1].find(".//a:r", NS)); run.find("a:t", NS).text = t
                tc.find(".//a:p", NS).insert(1, run)
            tr.append(tc)
        ext = copy.deepcopy(tmpl.find("a:extLst", NS))
        ext.find(".//" + A16 + "rowId").set("val", str(10000 + k))
        tr.append(ext)
        return tr

    for tr in trs:
        tbl.remove(tr)
    for g in grid.findall("a:gridCol", NS):
        grid.remove(g)
    for j, w in enumerate(widths):
        g = copy.deepcopy(gcol); g.set("w", emu(w))
        g.find(".//" + A16 + "colId").set("val", str(20000 + j))
        grid.append(g)
    make_row(tH, header, 0)
    for k, r in enumerate(rows):
        make_row(tL if k == len(rows) - 1 else tB, r, k + 1)
    xf = gf.find("p:xfrm", NS)
    xf.find("a:ext", NS).set("cx", emu(sum(widths)))
    xf.find("a:ext", NS).set("cy", str(int(tH.get("h")) * (len(rows) + 1)))
    if x is not None: xf.find("a:off", NS).set("x", emu(x))
    if y is not None: xf.find("a:off", NS).set("y", emu(y))


def set_image(n, png, new_name):
    """Point slide n's picture at a new media file."""
    shutil.copy(png, W + "media/" + new_name)
    rp = W + f"slides/_rels/slide{n}.xml.rels"
    s = open(rp, encoding="utf-8").read()
    s2, k = re.subn(r'Target="\.\./media/image\d+\.png"', f'Target="../media/{new_name}"', s)
    assert k == 1, (n, k)
    open(rp, "w", encoding="utf-8").write(s2)


def set_descr(tree, pic_id, text):
    sp_by_id(tree, pic_id).find(".//p:cNvPr", NS).set("descr", text)


def set_notes(n, text):
    rels = open(W + f"slides/_rels/slide{n}.xml.rels", encoding="utf-8").read()
    m = re.search(r'Target="\.\./notesSlides/(notesSlide\d+\.xml)"', rels)
    path = W + "notesSlides/" + m.group(1)
    t = load(path)
    for sp in t.getroot().iter(P + "sp"):
        ph = sp.find(".//p:ph", NS)
        if ph is not None and ph.get("type") == "body":
            set_text(sp, text)
    save(t, path)


S = lambda n: W + f"slides/slide{n}.xml"
C = "charts/"

# ------------------------------------------------------------------ 1. executive summary (slide14)
t = load(S(14))
set_text(sp_by_id(t, 2), "Executive summary")
set_text(sp_by_id(t, 3), "Same return as base long credit, half the drawdown")
pic = sp_by_id(t, 4)
sr = pic.find(".//a:srcRect", NS); sr.getparent().remove(sr)
st = pic.find(".//a:stretch", NS)
if st.find("a:fillRect", NS) is None:
    etree.SubElement(st, A + "fillRect")
move(pic, 0.89, 1.94, 5.90, 5.90 * 792 / 1416)
set_image(14, C + "exec_pnl.png", "image22.png")
set_descr(t, 4, "Cumulative PnL after costs, 2020 to 2026, percent of $10MM: the team book and the base long credit book "
                "both end near 49 percent, the team book with shallower drawdowns; HYG held long at $10MM ends near 26 percent")
move(sp_by_id(t, 5), 0.89, 5.33, 5.90, 0.45)
set_text(sp_by_id(t, 5), "Cumulative PnL after costs, % of $10MM, on the project statement's basis (no financing charge). "
                         "Course backtester, 2 Jan 2020 – 23 Oct 2026.")
set_table(sp_by_id(t, 6), [1.70, 1.00, 1.50, 1.15],
          ["", "Team book", "Base long credit", "HYG, $10MM"],
          [["Sharpe", "1.26", "0.89", "0.41"],
           ["Sharpe, ex-2020", "1.25", "0.72", "0.49"],
           ["Net PnL, $k a year", "729", "732", "381"],
           ["Vol, %/yr", "5.8", "8.2", "9.4"],
           ["Max drawdown, $k", "723", "1,351", "2,425"],
           ["Max drawdown, %", "7.2", "13.3", "24.1"],
           ["2022, %", "+4.5", "−6.1", "−10.9"],
           ["COVID crash, %", "−2.4", "−13.4", "−24.1"],
           ["Avg gross, $MM", "51.4", "41.6", "10.0"],
           ["Avg DV01, $ per bp", "+738", "+2,512", "n/a"]], x=7.09, y=1.95)
move(sp_by_id(t, 7), 0.89, 6.08, 11.56, 0.60)
set_text(sp_by_id(t, 7), "Caveats: a full-sample Sharpe has a standard error of about 0.4; strategies and sizing were chosen on this "
                         "sample. All 1,699 days are included; the first position is on 3 Feb 2020, after 21 trading days. "
                         "COVID crash: 20 Feb – 23 Mar 2020.")
save(t, S(14))
set_notes(14, "Everything here is on the project statement's basis: zero financing, cash interest and borrow cost, and $0.0035 a "
              "share on every leg. Net PnL is $729k a year for the team book against $732k for base long credit alone, with "
              "volatility of 5.8% against 8.2% and a maximum drawdown of 7.2% against 13.3%. In 2022 the team book made 4.5% "
              "while base long credit lost 6.1%. Base long credit is the volatility-scaled long credit book run on its own in "
              "the same backtester. Caveats: seven years with one crash is a short sample, and we chose the strategies and the "
              "sizing rule after looking at this data.")

# ------------------------------------------------------------------ 2. universe (slide15, copy of 8)
t = load(S(15))
set_text(sp_by_id(t, 3), "Universe: 213 ETFs filtered to 40")
set_table(sp_by_id(t, 4), [2.20, 2.90, 2.00, 4.44],
          ["Filter", "Threshold", "Removed", "Why"],
          [["Complete dividend and split records", "No gap in the supplied corporate-action file", "167",
            "The file lacks cash distributions from Dec 2024 to Jul 2025 and two reverse splits. Without them PnL cannot be computed."],
           ["Liquidity", "Median daily dollar volume of at least $5MM", "4: EUHY, ISHG, SCHJ, EMHY",
            "At the 3% volume cap, $5MM a day allows $150k of trading a day."],
           ["Field coverage", "Yield, duration and DV01 on at least 95% of days", "2: FLOT (79%), BND (83%)",
            "Signals and rate hedges read these fields every day."]])
clone_text(t, 7, 30, "Text 30", 0.89, 4.40, 11.56, 0.50,
           "We follow the TA's guidance of 19 Nov: filter on volume and full data, and state the thresholds. Gaps inside the 40 are "
           "carried forward from past data only. The filters are measured over the whole sample: our question for the professor.")
for tid, bid, ttl, body in ((6, 7, "213", "ETFs in the symbology file"), (10, 11, "46", "have complete dividend and split records"),
                            (14, 15, "42", "trade at least $5MM a day"), (18, 19, "40", "have the fields; this is what we trade")):
    set_text(sp_by_id(t, tid), ttl); set_text(sp_by_id(t, bid), body)
save(t, S(15))

# ------------------------------------------------------------------ 3. base long credit (slide19, copy of 1)
t = load(S(19))
set_text(sp_by_id(t, 4), "Base long credit")
set_bullets(sp_by_id(t, 3), [
    ("Idea", "Credit pays a spread premium, and its large losses come when volatility is high."),
    ("Signal", "The basket's volatility (20-day half-life) against the median of its own past."),
    ("Trade", "Long eight credit ETFs, each sized by 1 ÷ its 40-day volatility. The whole book shrinks when volatility is above its median."),
    ("Hedge", "Duration-matched Treasury ETFs."),
    ("Result", "Sharpe 0.89, against 0.43 at constant size; maximum drawdown 13.3%, against 43.6%.")])
set_image(19, C + "base_long_credit.png", "image23.png")
set_descr(t, 2, "Diagram: cumulative PnL after costs, % of $10MM, of the long credit book scaled by volatility and at constant size "
                "(60% of the $57MM gross target). Funds: HYG, JNK, USHY, BKLN, SRLN, LQD, VCIT, EMB. Size = 0.6 x (median of earlier "
                "volatility / current volatility) x $57MM, capped at $57MM. Project statement formulas, 40-ETF universe.")
save(t, S(19))

# ------------------------------------------------------------------ 4. strategy table (slide8)
t = load(S(8))
set_text(sp_by_id(t, 3), "Six strategies, one book, one gross budget")
set_table(sp_by_id(t, 4), [2.35, 6.00, 0.85, 1.40, 0.94],
          ["Strategy", "What it trades", "Sharpe", "Corr. with rest", "Alpha IR"],
          [["Base long credit", "Credit carry across 8 ETFs, rate-hedged, sized down when volatility rises", "0.89", "0.18", "0.71"],
           ["Residual-reversion overlay", "ETFs that moved away from the credit factor, expecting them to move back", "0.97", "0.18", "0.79"],
           ["Loans vs HYG", "Bank-loan ETFs against HYG on the implied-hazard gap", "0.47", "0.11", "0.33"],
           ["IG curve gap", "IG ETFs against a fitted hazard-rate curve", "0.56", "−0.13", "0.72"],
           ["HY curve gap", "HY ETFs against a fitted spread curve", "0.17", "−0.13", "0.34"],
           ["IG carry + roll-down", "IG ETFs on carry plus roll-down per unit of duration", "0.16", "0.09", "0.05"]])
clone_text(t, 7, 30, "Text 30", 0.89, 4.53, 11.56, 0.45,
           "Measured on each strategy's daily PnL as sized inside the team book. Correlation and alpha IR (information ratio) are "
           "against the other five strategies combined.")
for i in (5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 20, 21, 22, 30):
    if i == 30:
        continue
    el = sp_by_id(t, i); off = el.find(".//a:xfrm/a:off", NS); off.set("y", str(int(off.get("y")) + int(0.17 * EMU)))
save(t, S(8))
set_notes(8, "Six strategies, traded as one book. Every strategy hands the book its target weights each day. We size them equally by "
             "gross, add them up so shared legs like HYG and the Treasury hedges cancel, scale the netted book back up to use the "
             "budget, and trade only when the whole book has moved more than 10%. The engine then applies the $57MM gross target, "
             "the 3% volume cap and commissions. The Sharpe, correlation and alpha IR columns are measured on each strategy's daily "
             "PnL as sized inside the book; the test for a strategy is whether it adds alpha to the other five, not whether it is "
             "good on its own.")

# ------------------------------------------------------------------ 5. correlations (slide11)
t = load(S(11))
set_text(sp_by_id(t, 2), "6 Strategy Combination")
set_text(sp_by_id(t, 3), "Adding uncorrelated strategies builds Sharpe")
set_text(sp_by_id(t, 7), "Our six strategies average a Sharpe of 0.54 inside the book, and their daily PnL correlations average 0.01. "
                         "The formula then gives 1.29. The backtest of the combined book gives 1.26.")
set_table(sp_by_id(t, 8), [5.20, 1.46],
          ["Check of the formula", "Sharpe"],
          [["Average of the six strategies", "0.54"],
           ["Formula with N = 6 and ρ = 0.007", "1.29"],
           ["Combined book at its target weights", "1.27"],
           ["Combined book in the backtester, after costs", "1.26"]])
set_image(11, C + "corr6.png", "image24.png")
set_descr(t, 9, "Correlation heatmap of the six strategies' daily PnL: all off-diagonal values between −0.16 and 0.19")
set_text(sp_by_id(t, 10), "Daily PnL correlations inside the team book. Average across pairs: 0.01.")
save(t, S(11))
set_notes(11, "First principles: if strategies have similar Sharpe ratios and little correlation, combining them raises the Sharpe "
              "roughly with the square root of how many you hold. That is the cheapest improvement available, because it needs no "
              "better forecasts. Our six average 0.54 inside the book with an average pairwise correlation of 0.007, so the formula "
              "gives 1.29; the book at its target weights scores 1.27 and the backtest, with fill limits and costs, 1.26. "
              "Full-sample figures; a full-sample Sharpe has a standard error of about 0.4.")

# ------------------------------------------------------------------ 8. IG curve gap (slide2)
t = load(S(2))
set_bullets(sp_by_id(t, 3), [
    ("Idea", "Price each fund as one bond in a hazard-rate model: coupons weighted by survival, plus 40% recovery on default."),
    ("Signal", "Market spread minus model spread, from one hazard curve fitted across the 12 IG funds each day (median error 6.8bp)."),
    ("Trade", "Buy funds above the curve, sell funds below."),
    ("Hedge", "Duration-matched Treasury ETFs."),
    ("Result", "Sharpe 0.52 at a 20-day hold.")])
set_image(2, C + "fig2_hazard_IG_lam3.png", "image25.png")
IGD = ("Diagram: market g-spread against average maturity for the 12 IG funds on 23 Oct 2026. Line: model spread of a bond with the "
       "funds' median coupon (4.67%) on the fitted Nelson-Siegel hazard curve (recovery 40%, location parameter 3 years). Bars: each "
       "fund's market spread to its own model spread. 6.8bp = median daily weighted fit error, in price per unit of DV01. Weights are "
       "ranks of the gap, not a fixed threshold. Sharpe = project statement formula, full backtest, 40-ETF universe.")
set_descr(t, 2, IGD)
save(t, S(2))
set_notes(2, IGD)

# ------------------------------------------------------------------ 9. HY curve gap (slide3): the IG slide no longer describes a spread fit
t = load(S(3))
ps = sp_by_id(t, 3).find("p:txBody", NS).findall("a:p", NS)
assert ps[0].findall("a:r", NS)[1].find("a:t", NS).text.startswith("The same curve fit")
ps[0].findall("a:r", NS)[1].find("a:t", NS).text = "A smooth curve of spread against maturity, fitted across six high-yield funds each day."
save(t, S(3))

# ------------------------------------------------------------------ 10. IG carry (slide5): 12 funds on the 40-ETF universe
t = load(S(5))
ps = sp_by_id(t, 3).find("p:txBody", NS).findall("a:p", NS)
txt = lambda k: ps[k].findall("a:r", NS)[1].find("a:t", NS)
assert "13 IG funds" in txt(1).text and txt(2).text.startswith("Long the five") and "0.22" in txt(4).text
txt(1).text = "Carry plus roll-down, per year of duration, for 12 IG funds."
txt(2).text = "Long SPSB, IGSB, VCSH, SPIB and IGIB every day; short LQD, IGLB, SPLB and VCLT every day."
txt(4).text = "Sharpe 0.19 at a 20-day hold; largest loss in March 2020."
CAR = ("Diagram: the IG spread curve fitted on 23 Oct 2026 (drawn from the 13-fund fit, before SCHJ was filtered out). In the 40-ETF "
       "run at a 20-day hold: long on every day SPSB, IGSB, VCSH, SPIB, IGIB; short on every day LQD, IGLB, SPLB, VCLT; USIG short on "
       "95% of days. SHY is the largest hedge leg, 35% of the strategy's gross on average.")
set_descr(t, 2, CAR)
save(t, S(5))
set_notes(5, CAR)

# ------------------------------------------------------------------ 11. full-sample choices (slide16, copy of 8)
t = load(S(16))
set_text(sp_by_id(t, 3), "What we chose on the full sample")
clone_text(t, 7, 30, "Text 30", 0.89, 1.66, 11.56, 0.30,
           "No trade uses future data. These settings were picked by comparing full-sample results.")
set_table(sp_by_id(t, 4), [2.40, 6.60, 2.54],
          ["Choice", "What was compared", "What we use"],
          [["Universe", "Complete records and volume over the whole sample; not performance", "40 of 213 ETFs"],
           ["Which strategies", "About 25 signals tested at 3 horizons; NAV discount tested and dropped", "Six strategies"],
           ["Holding periods", "1, 5, 20 and 60 days for each of four strategies", "20 or 60 days"],
           ["Curve shape parameter", "Fit error, not profit", "3 years (IG), 1 year (HY)"],
           ["Overlay factors", "1, 2 or 3 factors: Sharpe 0.66, 0.30, 0.00", "1 factor"],
           ["Volatility reference", "With or without the 40 days before the first trade: Sharpe 0.93 or 0.62. Each day's reference uses earlier days only.", "With"],
           ["Sizing rule", "Equal gross against nine optimized methods (backup)", "Equal gross"]], y=2.08)
clone_text(t, 7, 31, "Text 31", 0.89, 5.70, 11.56, 0.75,
           "Fixed beforehand: recoveries of 80% for loans and 40% for bonds (Lecture 4); the overlay's 60-day window and its entry and "
           "exit thresholds (Avellaneda & Lee 2010); the 20-day volatility half-life. Higher-scoring values of the last two exist "
           "in the sample and were not taken.")
remove(t, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 20, 21, 22)
save(t, S(16))

# ------------------------------------------------------------------ 12. summary (slide20, copy of 12)
t = load(S(20))
set_text(sp_by_id(t, 2), "Summary")
set_text(sp_by_id(t, 3), "Six strategies, one book: Sharpe 1.26 after costs")
set_text(sp_by_id(t, 5), "Historical performance")
set_text(sp_by_id(t, 6), "$729k a year on $10MM; maximum drawdown $723k (7.2%). Positive in every calendar year.")
set_text(sp_by_id(t, 7), "Project statement metrics, 2 Jan 2020 – 23 Oct 2026")
set_text(sp_by_id(t, 9), "Risk exposures")
set_text(sp_by_id(t, 10), "Long credit: beta to HYG 0.29, correlation 0.47. Rates hedged: DV01 of +$738 a basis point on average.")
set_text(sp_by_id(t, 11), "Gross $51MM on average, $57MM at most; worst day −2.2%")
set_text(sp_by_id(t, 13), "Potential improvements")
set_text(sp_by_id(t, 14), "Test on data held out from selection. Make the universe filter point in time. Model financing and "
                          "short-borrow costs. Use one loan duration in every strategy.")
set_text(sp_by_id(t, 15), "What was chosen on this sample: previous slide")
set_image(20, C + "pnl_by_year.png", "image26.png")
set_descr(t, 16, "Bar chart of net PnL by calendar year, percent of $10MM: the team book is positive in all seven years, between 2.4 "
                 "and 17.6 percent; base long credit loses 6.1 percent in 2022 and 1.3 percent in 2026")
set_text(sp_by_id(t, 17), "Net PnL by calendar year after costs, % of $10MM, project statement basis. 2026 runs to 23 Oct.")
save(t, S(20))

# ------------------------------------------------------------------ 13. questions (slide17, copy of 8)
t = load(S(17))
set_text(sp_by_id(t, 3), "Questions")
set_table(sp_by_id(t, 4), [2.20, 4.40, 4.94],
          ["Topic", "What we did", "Question"],
          [["Universe filter", "We exclude, for the whole sample, the 167 ETFs whose cash-distribution records are missing from the supplied file "
                               "between Dec 2024 and Jul 2025, and two with unrecorded splits, because their PnL cannot be computed.",
            "That exclusion is derived from the full file. Is it acceptable under section 2, or should a fund be excluded only from the date its records go missing?"],
           ["Liquidity and coverage", "We keep funds with a median daily dollar volume of at least $5MM and the fields we use on at least 95% of days, both measured over the whole sample.",
            "Is a whole-sample screen acceptable here, as in the TA's guidance of 19 Nov, or must it be recomputed each day from past data?"]])
remove(t, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 20, 21, 22)
save(t, S(17))

# ------------------------------------------------------------------ 15, 16. backup: say which run the numbers come from
for n in (12, 13):
    t = load(S(n))
    set_text(sp_by_id(t, 2), "Backup: seven-strategy run")
    save(t, S(n))

# ------------------------------------------------------------------ 17. internal questions (slide18, copy of 8)
t = load(S(18))
set_text(sp_by_id(t, 3), "Internal: questions for the team")
set_table(sp_by_id(t, 4), [5.00, 1.30, 5.24],
          ["Question", "For", "What the record shows"],
          [["Was the overlay's 2% per-name cap picked on results?", "Anthony", "His report: the first version used 5% and was changed after that run; 2% against 5% scored 0.40 against 0.14."],
           ["How were the 120-day window and the clip at 3 in Loans vs HYG set?", "Michael", "The default since the first commit (16 Nov); no sweep on any branch."],
           ["How were the eight funds, the 40-day risk window and the 60% base size set?", "Tanvi", "No sweep on record."],
           ["Slide 6 lists MUB in the hedge and calls the factor credit and rates.", "Anthony", "MUB is not among the 40 funds, so the hedge uses five. His write-up calls the factor the rates level."],
           ["Loans are hedged at 0.25 years in base long credit and at 3.6 years in Loans vs HYG. Which one?", "Tanvi, Michael", "Anthony's audit: \"Pick one.\""],
           ["Who merges the six-strategy book with the hazard-model IG gap into the team code?", "All", "It runs from a session script. The statement requires a rerun without manual changes."],
           ["Backup slides show seven-strategy numbers and \"Tanvi's sleeve\". Regenerate or drop?", "Anthony", "Slides 14 to 16."]], y=1.80)
clone_text(t, 7, 30, "Text 30", 0.89, 6.40, 11.56, 0.30, "Remove this slide before presenting.")
remove(t, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 20, 21, 22)
save(t, S(18))

# ------------------------------------------------------------------ order
order = [14, 15, 19, 8, 11, 9, 1, 2, 3, 5, 16, 20, 17, 10, 12, 13, 18]
pp = W + "presentation.xml"
s = open(pp, encoding="utf-8").read()
rels = open(W + "_rels/presentation.xml.rels", encoding="utf-8").read()
rid = {int(m.group(2)): m.group(1) for m in re.finditer(r'<Relationship Id="(rId\d+)"[^>]*Target="slides/slide(\d+)\.xml"', rels)}
ids = dict(re.findall(r'<p:sldId id="(\d+)" r:id="(rId\d+)"/>', s)); ids = {v: k for k, v in ids.items()}
new = "".join(f'<p:sldId id="{ids[rid[n]]}" r:id="{rid[n]}"/>' for n in order)
s2, k = re.subn(r"<p:sldIdLst>.*?</p:sldIdLst>", "<p:sldIdLst>" + new + "</p:sldIdLst>", s, flags=re.S)
assert k == 1
open(pp, "w", encoding="utf-8").write(s2)
print("ok", len(order), "slides")
