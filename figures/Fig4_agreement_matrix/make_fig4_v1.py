"""AquaFuse Fig. 4 - RQ1 agreement matrix (v1, 13 Dec 2026). Concept v1 ('one pixel, three fields'),
built with the recommended option for each open choice (numbers in cells; value-suppressing uncertainty colours;
pooled within-season anomaly R; table used as it is with n shown; agreement planes kept).

(a) Rows = product x depth (10 cm, 10-60 cm); columns = season x plot (D, W, A, by rising irrigation).
    Each cell: upper half = within-season Pearson R of daily values, lower half = R of day-to-day changes.
    Colour = R on a violet lightness ramp; the wider the within-season block-bootstrap 95 % CI, the fewer the
    colour steps and the paler the colour (CI <= 0.3: 10 steps; 0.3-0.6: 5 steps, faded 45 %; > 0.6: 2 steps,
    faded 75 %). n = probe days (root zone; 10 cm the same except where hatched). Hatching = excluded sensor.
(b) Per half-row: the plot-season R values (marker = plot, fill = season) and the pooled estimate with its 95 % CI
    (upper lane: within-season anomaly R over all plot-seasons; lower lane: day-to-day change R).
(c, d) Bias (product - probe) against product/probe SD ratio (log) per plot-season, one trajectory per
    product x plot from 2023 to 2025 (arrowhead at 2025); star = perfect agreement (0, 1). These two metrics
    depend on the AquaSpy conversion (VWC = 0.157 + 0.063 x M/100); R does not.
Input (inputs/): rq1_error_table_long.csv copied from 3_product_agreement/box4_step1_v3/ (variant main_clock_UTC_v3,
2025 Dryland 10 cm excluded). Nothing is recomputed: every value is read from that table.
Outputs beside this script: Fig4_agreement_matrix_v1.png (600 dpi), _plotted_values.csv, _caption.txt.
Set AQF_CHECK_PDF=<path> to also write a PDF for the Brain text check only (kept outside the figure folder).
"""
from pathlib import Path
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import to_rgb, to_hex

HERE = Path(__file__).resolve().parent
INP = HERE / "inputs"
sys.path.insert(0, str(INP))
BRAIN = HERE.parents[2] / "Research Brain" / "templates"
for f in list((INP / "fonts").glob("*.ttf")) + (list((BRAIN / "fonts").glob("*.ttf")) if BRAIN.exists() else []):
    matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
plt.rcParams.update({"hatch.linewidth": 0.45})
NAME = "Fig4_agreement_matrix_v1"
NOREC = "#A0A0A0"
C = dict(smap="#56B4E9", era5="#E69F00", gldas="#CC79A7")
SHADE = {"2023": "#B0B0B0", "2024": "#6A6A6A", "2025": "#000000"}       # season shade (as Fig. 3 f)
MK = {"Dryland": "o", "AquaSpy": "s", "Water Schedule": "^"}
LET = {"Dryland": "D", "AquaSpy": "A", "Water Schedule": "W"}
PLOTS = ["Dryland", "Water Schedule", "AquaSpy"]                         # rising irrigation
YEARS = ["2023", "2024", "2025"]
PROD = [("SMAP_L4", "SMAP L4", C["smap"]), ("ERA5_Land", "ERA5-Land", C["era5"]), ("GLDAS_Noah", "GLDAS-Noah", C["gldas"])]
TGT = [("shallow", "10 cm"), ("profile", "10-60 cm")]
REC = []
def rec(**kv): REC.append(kv)

# ------------------------------------------------------------------ data
d = pd.read_csv(INP / "rq1_error_table_long.csv", dtype={"year": str})
m = d[(d.variant == "main_clock_UTC_v3") & (~d.includes_dryland2025_shallow)]
IDX = m.set_index(["scope", "view", "metric", "product", "target", "plot", "year"]).sort_index()
def get(scope, view, metric, prod, tgt, plot, year):
    k = (scope, view, metric, prod, tgt, plot, year)
    return IDX.loc[k] if k in IDX.index else None

# ------------------------------------------------------------------ value-suppressing uncertainty palette
LO, HI, FADE = np.array(to_rgb("#F3EFF8")), np.array(to_rgb("#3F007D")), np.array(to_rgb("#E6E6E6"))
TIERS = [(0.30, 0.1, 0.00, "CI ≤ 0.3"), (0.60, 0.2, 0.45, "CI 0.3-0.6"), (9.99, 0.5, 0.75, "CI > 0.6")]
def vsup(r, w):
    for ti, (wmax, b, fade, _) in enumerate(TIERS):
        if w <= wmax: break
    mid = min(np.floor(max(r, 0.0) / b) * b + b / 2, 1 - b / 2)
    c = (LO + (HI - LO) * mid) * (1 - fade) + FADE * fade
    return c, mid, ti, (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) < 0.5

# ------------------------------------------------------------------ geometry (mm)
W, H = 190.0, 207.0
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
def axmm(x, y, w, h): return fig.add_axes([x / W, y / H, w / W, h / H])
BG = axmm(0, 0, W, H); BG.set_xlim(0, W); BG.set_ylim(0, H); BG.axis("off")
X0, CWD, RH, SG, PG = 27.0, 11.4, 12.0, 2.4, 2.2
Y_TITLE = H - 3.0                          # season titles (top of text)
Y_LET = Y_TITLE - 4.0 - 3.0 - 2.0          # plot letters row centre (~3 mm clear under the titles)
Y_N = Y_LET - 5.0                          # n row centre
TOP = Y_N - 4.0                            # matrix top
colx = {(y, p): X0 + si * (3 * CWD + SG) + pi * CWD for si, y in enumerate(YEARS) for pi, p in enumerate(PLOTS)}
rowy = {}
for qi, (pk, _, _) in enumerate(PROD):
    for ti, (tk, _) in enumerate(TGT):
        rowy[(pk, tk)] = TOP - (qi * 2 + ti + 1) * RH - qi * PG
MBOT = rowy[("GLDAS_Noah", "profile")]
MRIGHT = colx[("2025", "AquaSpy")] + CWD

# ------------------------------------------------------------------ (a) matrix
for (pk, pn, pc) in PROD:
    for (tk, tn) in TGT:
        y0 = rowy[(pk, tk)]
        for y in YEARS:
            for p in PLOTS:
                x = colx[(y, p)]
                for half, view in ((1, "value"), (0, "change")):
                    r = get("plot-year", view, "R", pk, tk, p, y)
                    yb = y0 + half * RH / 2
                    if r is None:
                        BG.add_patch(Rectangle((x, yb), CWD, RH / 2, fc="white", ec=NOREC, hatch="//////", lw=0, zorder=1))
                        rec(panel="a", product=pn, depth=tn, plot=p, season=y, view=view, metric="R", note="excluded sensor (hatched)")
                        continue
                    w = r.ci_hi - r.ci_lo
                    col, mid, ti, dark = vsup(r.estimate, w)
                    BG.add_patch(Rectangle((x, yb), CWD, RH / 2, fc=col, ec="white", lw=0.7, zorder=1))
                    BG.text(x + CWD / 2, yb + RH / 4, f"{r.estimate:.2f}", ha="center", va="center", color="white" if dark else "black")
                    rec(panel="a", product=pn, depth=tn, plot=p, season=y, view=view, metric="R", estimate=round(r.estimate, 4),
                        ci_lo=round(r.ci_lo, 4), ci_hi=round(r.ci_hi, 4), ci_width=round(w, 4), n=int(r.n),
                        tier=TIERS[ti][3], colour_bin_mid=round(mid, 3), colour=to_hex(col))
        BG.text(X0 - 1.6, y0 + RH / 2, tn, ha="right", va="center")
    ytop, ybot = rowy[(pk, "shallow")] + RH, rowy[(pk, "profile")]
    BG.add_patch(Rectangle((1.2, ybot), 1.3, ytop - ybot, fc=pc, ec="none"))
    BG.text(4.0, 0.5 * (ytop + ybot), pn, ha="left", va="center", rotation=90, fontweight="bold")
for y in YEARS:
    BG.text(colx[(y, "Water Schedule")] + CWD / 2, Y_TITLE, y, ha="center", va="top", fontweight="bold")
    for p in PLOTS:
        xm = colx[(y, p)] + CWD / 2
        BG.text(xm - 0.9, Y_LET, LET[p], ha="right", va="center")
        BG.plot([xm + 1.7], [Y_LET], marker=MK[p], ms=4.0, mfc="white", mec="black", mew=0.7)
        n = get("plot-year", "value", "R", "SMAP_L4", "profile", p, y).n
        BG.text(xm, Y_N, f"{int(n)}", ha="center", va="center")
BG.text(X0 - 1.6, Y_N, "n", ha="right", va="center", style="italic")
BG.text(0.2, Y_TITLE, "(a)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ (b) robustness strip
BX, BW = 143.5, 43.5
axb = axmm(BX, MBOT, BW, TOP - MBOT)
axb.set_xlim(-0.04, 1.0); axb.set_ylim(MBOT, TOP)
for s in ("left", "right", "top"): axb.spines[s].set_visible(False)
axb.set_yticks([]); axb.set_xticks([0, 0.5, 1.0]); axb.set_xticklabels(["0", "0.5", "1"])
axb.set_xlabel("R")
axb.axvline(0, color="black", lw=0.5, zorder=0)
OFF = {"Dryland": 1.5, "Water Schedule": 0.0, "AquaSpy": -1.5}
for (pk, pn, pc) in PROD:
    for (tk, tn) in TGT:
        y0 = rowy[(pk, tk)]
        for half, view, pview in ((1, "value", "anomaly"), (0, "change", "change")):
            yc = y0 + half * RH / 2 + RH / 4
            if not (pk == "SMAP_L4" and tk == "shallow" and half == 1):
                axb.axhline(y0 + (half + 1) * RH / 2, color="#E3E3E3", lw=0.4, zorder=0)
            pr = get("all", pview, "R", pk, tk, "all", "all")
            axb.plot([pr.ci_lo, pr.ci_hi], [yc, yc], color=pc, lw=3.4, solid_capstyle="butt", alpha=0.55, zorder=1)
            axb.plot([pr.estimate] * 2, [yc - 2.3, yc + 2.3], color=pc, lw=1.2, zorder=2)
            rec(panel="b", product=pn, depth=tn, view=view, metric=f"pooled {pview} R (all plot-seasons)", estimate=round(pr.estimate, 4),
                ci_lo=round(pr.ci_lo, 4), ci_hi=round(pr.ci_hi, 4), n=int(pr.n))
            for y in YEARS:
                for p in PLOTS:
                    r = get("plot-year", view, "R", pk, tk, p, y)
                    if r is None: continue
                    axb.plot(r.estimate, yc + OFF[p], marker=MK[p], ms=3.0, mfc=SHADE[y], mec="black", mew=0.4, zorder=3)
    if pk != "GLDAS_Noah":
        axb.axhline(rowy[(pk, "profile")] - PG / 2, color="black", lw=0.5, zorder=0)
BG.text(BX - 4.5, TOP + 1.0, "(b)", ha="left", va="bottom", fontweight="bold")

# ------------------------------------------------------------------ (c, d) agreement planes
PH = 47.0
PTOP = MBOT - 9.5 - 7.0                    # strip tick labels + 'R' title, then ~7 mm gap with the panel letters
PY = PTOP - PH
for i, (tk, tn) in enumerate(TGT):
    px = 17.0 if i == 0 else 109.0
    a = axmm(px, PY, 78.0, PH)
    a.set_yscale("log"); a.set_ylim(1, 40); a.set_xlim(-0.10, 0.20)
    a.set_yticks([1, 2, 5, 10, 20, 40]); a.set_yticklabels(["1", "2", "5", "10", "20", "40"]); a.minorticks_off()
    a.set_xticks([-0.10, -0.05, 0, 0.05, 0.10, 0.15, 0.20])
    a.set_xticklabels(["−0.10", "−0.05", "0", "0.05", "0.10", "0.15", "0.20"])
    a.axvline(0, color="#9A9A9A", lw=0.5, zorder=0)
    a.plot(0, 1, marker="*", ms=8.5, mfc="white", mec="black", mew=0.7, clip_on=False, zorder=6)
    a.set_xlabel("Bias (m³/m³)")
    if i == 0: a.set_ylabel("SD Ratio (Product/Probe)")
    for (pk, pn, pc) in PROD:
        for p in PLOTS:
            pts = []
            for y in YEARS:
                b = get("plot-year", "value", "bias", pk, tk, p, y); s = get("plot-year", "value", "SD_ratio", pk, tk, p, y)
                if b is None: continue
                pts.append((b.estimate, s.estimate, y))
                rec(panel="c" if i == 0 else "d", product=pn, depth=tn, plot=p, season=y, view="value", metric="bias | SD_ratio",
                    estimate=round(b.estimate, 4), ci_lo=round(b.ci_lo, 4), ci_hi=round(b.ci_hi, 4),
                    sd_ratio=round(s.estimate, 3), sd_ratio_ci_lo=round(s.ci_lo, 3), sd_ratio_ci_hi=round(s.ci_hi, 3), n=int(b.n))
            xs = [q[0] for q in pts]; ys = [q[1] for q in pts]
            a.plot(xs, ys, color=pc, lw=0.7, zorder=1)
            if len(pts) >= 2:
                a.add_patch(FancyArrowPatch((xs[-2], ys[-2]), (xs[-1], ys[-1]), arrowstyle="-|>", mutation_scale=7,
                                            color=pc, lw=0, zorder=2, shrinkA=0, shrinkB=3.2))
            for (bx, sy, y) in pts:
                a.plot(bx, sy, marker=MK[p], ms=3.8, mfc=SHADE[y], mec=pc, mew=0.9, zorder=3)
    a.text(0.97, 0.05, tn, transform=a.transAxes, ha="right", va="bottom")
    BG.text(0.2 if i == 0 else px - 9.0, PTOP + 1.2, "(c)" if i == 0 else "(d)", ha="left", va="bottom", fontweight="bold")

# ------------------------------------------------------------------ legend (rules LRN-004/007: ~8.5 mm clear, ~6 mm spacing)
fig.canvas.draw()
R_ = fig.canvas.get_renderer()
def tw(s, bold=False):
    t = BG.text(0, 0, s, fontweight="bold" if bold else "normal"); bb = t.get_window_extent(R_); t.remove()
    return bb.width / fig.dpi * 25.4
xt_bottom = min(ax.get_tightbbox(R_).y0 for ax in fig.axes if ax is not BG) / fig.dpi * 25.4
YL = [xt_bottom - 8.5 - 2.0 - 6.0 * k for k in range(4)]
SP, IW, IG = 6.0, 5.0, 1.6                 # entry spacing, icon width, icon-text gap
# R key block (left, spans the three rows)
KX, KW = 9.0, 20.0
kt = YL[0] + 2.0
BG.text(KX - 1.6, YL[1], "R", ha="right", va="center", fontweight="bold")
for ti, (wmax, b, fade, lab) in enumerate(TIERS):
    nb = int(round(1 / b)); bw = KW / nb; yy = YL[ti]
    for j in range(nb):
        c, _, _, _ = vsup((j + 0.5) * b, [0.2, 0.45, 0.8][ti])
        BG.add_patch(Rectangle((KX + j * bw, yy - 2.0), bw, 4.0, fc=c, ec="white", lw=0.4))
    BG.text(KX + KW + 1.4, yy, lab, ha="left", va="center")
BG.text(KX, YL[2] - 2.6, "0", ha="center", va="top"); BG.text(KX + KW, YL[2] - 2.6, "1", ha="center", va="top")
RX0 = KX + KW + 1.4 + tw("CI 0.3-0.6") + 6.0
def icon(kind, x, y, colour=None):
    if kind == "upper":
        BG.add_patch(Rectangle((x, y - 2.0), IW, 4.0, fc="white", ec="#9A9A9A", lw=0.5))
        BG.add_patch(Rectangle((x, y), IW, 2.0, fc="#7E66B0", ec="none"))
    elif kind == "lower":
        BG.add_patch(Rectangle((x, y - 2.0), IW, 4.0, fc="white", ec="#9A9A9A", lw=0.5))
        BG.add_patch(Rectangle((x, y - 2.0), IW, 2.0, fc="#7E66B0", ec="none"))
    elif kind == "hatch":
        BG.add_patch(Rectangle((x, y - 2.0), IW, 4.0, fc="white", ec=NOREC, hatch="//////", lw=0))
    elif kind == "pooled":
        BG.plot([x, x + IW], [y, y], color="#8A8A8A", lw=3.4, alpha=0.55, solid_capstyle="butt")
        BG.plot([x + IW / 2] * 2, [y - 2.0, y + 2.0], color="#8A8A8A", lw=1.2)
    elif kind == "star":
        BG.plot(x + IW / 2, y, marker="*", ms=8.5, mfc="white", mec="black", mew=0.7)
    elif kind == "line":
        BG.plot([x, x + IW], [y, y], color=colour, lw=1.6)
    elif kind in MK:
        BG.plot(x + IW / 2, y, marker=MK[kind], ms=4.0, mfc="white", mec="black", mew=0.7)
    elif kind in SHADE:
        BG.plot(x + IW / 2, y, marker="o", ms=4.0, mfc=SHADE[kind], mec="black", mew=0.4)
LROWS = [[("upper", "Daily Values"), ("lower", "Day-to-Day Change"), ("hatch", "Excluded"), ("star", "Perfect Agreement")],
         [("line", "SMAP L4", C["smap"]), ("line", "ERA5-Land", C["era5"]), ("line", "GLDAS-Noah", C["gldas"]), ("pooled", "Pooled R, 95 % CI")],
         [("Dryland", "Dryland"), ("Water Schedule", "Water Schedule"), ("AquaSpy", "AquaSpy")],
         [(y, y) for y in YEARS]]
widths = [sum(IW + IG + tw(e[1]) for e in row) + SP * (len(row) - 1) for row in LROWS]
RW = W - 3.0 - RX0
for r, row in enumerate(LROWS):
    x = RX0 + (RW - widths[r]) / 2
    for e in row:
        icon(e[0], x, YL[r], e[2] if len(e) > 2 else None)
        BG.text(x + IW + IG, YL[r], e[1], ha="left", va="center")
        x += IW + IG + tw(e[1]) + SP
    rec(panel="legend", metric="row_extent_mm", estimate=None, ci_lo=round(RX0 + (RW - widths[r]) / 2, 1), ci_hi=round(RX0 + (RW + widths[r]) / 2, 1))
rec(panel="legend", metric="lowest_text_to_first_row_mm", estimate=round(xt_bottom - (YL[0] + 2.0), 1))
rec(panel="legend", metric="R key tiers", note="; ".join(f"{t[3]}: bin {t[1]}, fade {t[2]}" for t in TIERS))

# ------------------------------------------------------------------ save
pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME, "| legend bottom row y =", round(YL[3], 1), "mm")
