"""AquaFuse Fig. 13 - What drives the model: reliance, necessity and timing (v1, 14 Dec 2026). Concept with the
recommended options: (a, b) reliance vs necessity per input group, root zone and 10 cm
(x: stored grouped permutation drop in R, rq3_robustness_v1, 2.5-97.5 % of 100 repeats; y: loss in R when the group is removed
and the LOYO ridge refit, model_drivers_v1, 95 % paired date-cluster bootstrap CI); (c) exact ridge contributions of products,
rain and ETo, PlanetScope (bands + indices + index anomalies) and all inputs to the predicted root-zone field signal against the
observed field signal, 73 dates with all three plots; (d) R of each with the observed field signal per season, 95 % CI.
Every value is read from 5_field_imagery/model_drivers_v1/ (rq3_08_model_drivers.py, verify 12/12 PASS) and
rq3_models_v1/rq3_robustness_v1.csv; copies in inputs/. Outputs: Fig13_model_drivers_v1.png (600 dpi), _plotted_values.csv, _caption.txt.
Set AQF_CHECK_PDF=<path> to also write a PDF for the Brain text check only (kept outside the figure folder).
"""
from pathlib import Path
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
HERE = Path(__file__).resolve().parent; INP = HERE / "inputs"; sys.path.insert(0, str(INP))
BRAIN = HERE.parents[2] / "Research Brain" / "templates"
for f in list((INP / "fonts").glob("*.ttf")) + (list((BRAIN / "fonts").glob("*.ttf")) if (BRAIN / "fonts").exists() else []):
    matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
NAME = "Fig13_model_drivers_v1"
PS, WATER, PROD, SUM = "#009E73", "#0072B2", "#8C8C8C", "#4D4D4D"
GC = {"products": PROD, "rain_ETo": WATER, "PS_bands": PS, "PS_indices": "#8FD3BE", "PS_index_anomalies": "#00543C", "seasonality": "white"}
GL = {"products": "Products", "rain_ETo": "Rain and ETo", "PS_bands": "PlanetScope\nBands", "PS_indices": "PlanetScope\nIndices",
      "PS_index_anomalies": "PlanetScope\nIndex Anomalies", "seasonality": "Seasonality"}
REC = []
def rec(**kv): REC.append(kv)
Rb = pd.read_csv(INP / "rq3_robustness_v1.csv"); Dg = pd.read_csv(INP / "model_drivers_dropgroup_v1.csv")
Ag = pd.read_csv(INP / "model_drivers_agreement_v1.csv"); F = pd.read_csv(INP / "model_drivers_field_v1.csv", parse_dates=["date_utc"])
assert F.groupby("season").size().tolist() == [15, 35, 23]
W_, H_ = 190, 196
fig = plt.figure(figsize=(W_ / 25.4, H_ / 25.4))
BG = fig.add_axes([0, 0, 1, 1]); BG.set_xlim(0, W_); BG.set_ylim(0, H_); BG.axis("off")
def ax_mm(x, y, w, h): return fig.add_axes([x / W_, y / H_, w / W_, h / H_])
def clean(a, keep=("left", "bottom")):
    for s in a.spines: a.spines[s].set_visible(s in keep)
def title(x, y, L, t):
    BG.text(x, y, L, ha="left", va="top", fontweight="bold"); BG.text(x + 6.2, y, t, ha="left", va="top", fontweight="bold")
# ------------------------------------------------------------------ (a, b) reliance vs necessity
XL, YL = (-0.15, 0.50), (-0.25, 0.30)
PL = []
from matplotlib.ticker import FuncFormatter
TF = FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:.1f}".replace("-", "\u2212"))
AW = 66; AH = AW * (YL[1] - YL[0]) / (XL[1] - XL[0])            # equal mm per unit on both axes, so the diagonal is 45 degrees
YP = H_ - 12 - AH
# label position (data units) and alignment per point; a thin leader joins label and point when they are apart
LAB = {  # text x, y, ha, va (data units), and the end of a thin leader at the text edge facing the point (None = no leader)
    ("profile", "PS_bands"): (0.034, 0.215, "right", "center", None), ("profile", "products"): (0.215, 0.154, "left", "center", None),
    ("profile", "PS_index_anomalies"): (0.195, 0.001, "left", "center", None),
    ("profile", "rain_ETo"): (0.065, -0.075, "left", "center", (0.058, -0.075)), ("profile", "PS_indices"): (0.065, -0.125, "left", "center", (0.058, -0.125)),
    ("profile", "seasonality"): (0.065, -0.175, "left", "center", (0.058, -0.175)),
    ("shallow", "PS_bands"): (0.430, 0.050, "center", "bottom", None), ("shallow", "rain_ETo"): (0.155, 0.027, "left", "center", None),
    ("shallow", "PS_index_anomalies"): (0.105, -0.065, "left", "center", (0.098, -0.060)), ("shallow", "seasonality"): (-0.075, 0.060, "center", "center", (-0.035, 0.045)),
    ("shallow", "PS_indices"): (-0.145, -0.210, "left", "center", (-0.124, -0.192)), ("shallow", "products"): (-0.005, -0.112, "left", "center", None)}
for k, (t, lab, x0) in enumerate([("profile", "Root Zone", 20), ("shallow", "10 cm", 114)]):
    a = ax_mm(x0, YP, AW, AH)
    a.plot(XL, XL, color="#9A9A9A", lw=0.7, ls=(0, (3, 2)), zorder=0)
    a.axhline(0, color="#D0D0D0", lw=0.5, zorder=0); a.axvline(0, color="#D0D0D0", lw=0.5, zorder=0)
    for g in GL:
        p = Rb[(Rb.check == "perm_importance_dropR") & (Rb.target == t) & (Rb.what == g)]; d = Dg[(Dg.target == t) & (Dg.group == g)]
        assert len(p) == 1 and len(d) == 1; p, d = p.iloc[0], d.iloc[0]
        a.plot([p.lo, p.hi], [d.loss, d.loss], color="black", lw=0.6, zorder=1, solid_capstyle="butt")
        a.plot([p.value, p.value], [d.loss_lo, d.loss_hi], color="black", lw=0.6, zorder=1, solid_capstyle="butt")
        a.plot(p.value, d.loss, "o", ms=6.2, mfc=GC[g], mec="black", mew=0.6, zorder=3 + p.value)   # right-most on top: every marker of a cluster keeps a visible crescent
        lx, ly, ha, va, le = LAB[(t, g)]
        if le: a.plot([p.value, le[0]], [d.loss, le[1]], color="#9A9A9A", lw=0.45, zorder=0)
        one_line = (t, g) in {("shallow", "PS_indices"), ("profile", "PS_indices"), ("profile", "rain_ETo")}
        a.text(lx, ly, GL[g].replace("\n", " ") if one_line else GL[g], ha=ha, va=va, linespacing=1.0, zorder=4)
        rec(panel="a" if k == 0 else "b", item=g, depth=lab, reliance=p.value, reliance_lo=p.lo, reliance_hi=p.hi,
            necessity=d.loss, necessity_lo=d.loss_lo, necessity_hi=d.loss_hi, n=int(d.n), source="rq3_robustness_v1 (x); model_drivers_dropgroup_v1 (y)")
    a.set_xlim(*XL); a.set_ylim(*YL); a.set_xticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5]); a.set_yticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3])
    a.xaxis.set_major_formatter(TF); a.yaxis.set_major_formatter(TF)          # "0" not "0.0", as in (c) and (d)
    clean(a); PL.append(a)
    if k == 0: a.set_ylabel("Necessity: Loss in R When Removed")
    title(x0 - 18 if k == 0 else x0 - 12, H_ - 2, "(a)" if k == 0 else "(b)", lab)
# one shared x title for (a) and (b), placed once under both planes (FIG-TXT-006: shared axis titles once)
_r = fig.canvas.get_renderer()
_yb = min(t.get_window_extent(_r).y0 for a_ in PL for t in a_.get_xticklabels()) / fig.dpi * 25.4
BG.text((20 + 114 + AW) / 2, _yb - 1.8, "Reliance: Drop in R When Shuffled", ha="center", va="top", fontweight="bold")
# ------------------------------------------------------------------ (c) who speaks when, (d) agreement
ROWS = [("products", "Products", PROD), ("rain_ETo", "Rain and ETo", WATER), ("PlanetScope", "PlanetScope", PS), ("pred", "Whole Model", SUM)]
SRCN = {"pred": "whole model"}
Y = (2023, 2024, 2025); CW, CH, GX, GY = 34, 17, 2.5, 3.0; XC = 40; YTOP = YP - 25
for i, (c, lab, col) in enumerate(ROWS):
    y0 = YTOP - (i + 1) * CH - i * GY
    for j, s in enumerate(Y):
        g = F[F.season == s].sort_values("date_utc"); a = ax_mm(XC + j * (CW + GX), y0, CW, CH)
        a.axhline(0, color="#D0D0D0", lw=0.5, zorder=0)
        a.plot(g.date_utc, g.obs * 100, color="black", lw=0.9, marker="o", ms=1.6, zorder=2)
        a.plot(g.date_utc, g[c] * 100, color=col, lw=1.5, zorder=3)
        a.set_xlim(pd.Timestamp(f"{s}-06-01"), pd.Timestamp(f"{s}-10-31")); a.set_ylim(-0.7, 0.7); a.set_yticks([-0.5, 0, 0.5]); a.set_yticklabels(["\u22120.5", "0", "0.5"])
        a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[7, 8, 9, 10])); a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        a.tick_params(axis="x", length=2)
        if i < len(ROWS) - 1: a.set_xticklabels([])
        if j: a.set_yticklabels([])
        clean(a)
        if i == 0: BG.text(XC + j * (CW + GX) + CW / 2, YTOP + 1.5, str(s), ha="center", va="bottom", fontweight="bold")
        for _, r in g.iterrows():
            rec(panel="c", item=lab, season=s, date=r.date_utc.date().isoformat(), observed_pct=round(r.obs * 100, 5), contribution_pct=round(r[c] * 100, 5),
                source="model_drivers_field_v1")
    t_ = BG.text(XC - 9.5, y0 + CH / 2, lab, ha="right", va="center", color="black", fontweight="bold")
    wl = t_.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4           # swatch sits left of the label, clear of the tick labels
    BG.plot([XC - 9.5 - wl - 4.2, XC - 9.5 - wl - 1.2], [y0 + CH / 2, y0 + CH / 2], color=col, lw=1.5, solid_capstyle="butt")
title(2, YTOP + 9, "(c)", "Contribution to the Root-Zone Field Signal (% VWC)")
# (d): rows aligned with (c), one line per season inside each row
XD = XC + 3 * (CW + GX) + 13; WD = 190 - XD - 4
d = ax_mm(XD, YTOP - 4 * CH - 3 * GY, WD, 4 * CH + 3 * GY)
tot = 4 * CH + 3 * GY; ylab, ypos = [], []
for i, (c, lab, col) in enumerate(ROWS):
    for m, s in enumerate(Y):
        yy = tot - (i * (CH + GY) + CH * (m + 1) / 4)            # three lines per row band
        r = Ag[(Ag.source == SRCN.get(c, c)) & (Ag.scope == str(s))]; assert len(r) == 1; r = r.iloc[0]
        d.plot([r.R_lo, r.R_hi], [yy, yy], color=col, lw=0.9, solid_capstyle="butt"); d.plot(r.R, yy, "o", ms=4.0, color=col, mec="white", mew=0.4)
        ylab.append(str(s)); ypos.append(yy)
        rec(panel="d", item=lab, season=s, value=r.R, lo=r.R_lo, hi=r.R_hi, n=int(r.n_dates), source="model_drivers_agreement_v1")
d.axvline(0, color="#D0D0D0", lw=0.5, zorder=0)
d.set_ylim(0, tot); d.set_xlim(-0.4, 1.0); d.set_xticks([0, 0.5, 1.0]); d.set_xticklabels(["0", "0.5", "1"])
d.set_yticks(ypos); d.set_yticklabels(ylab); d.tick_params(axis="y", length=0)
d.set_xlabel("R with Observed"); clean(d, ("bottom",))
title(XD - 12, YTOP + 9, "(d)", "Agreement")
# ------------------------------------------------------------------ legend (LRN-004/007), centred rows
RR = fig.canvas.get_renderer()
def tw(t):
    x = BG.text(0, 0, t); w = x.get_window_extent(RR).width / fig.dpi * 25.4; x.remove(); return w
lowest = min(a_.get_tightbbox(RR).y0 for a_ in fig.axes if a_ is not BG) / fig.dpi * 25.4
yL = lowest - 5.0
ROW = [[("dg", None, "Needed as Much as Used (1:1)"), ("h", None, "Reliance, 95 % of 100 Permutations"), ("v", None, "Necessity, 95 % CI")],
       [("ob", None, "Observed Field Signal"), ("ln", PROD, "Contribution of Each Source"), ("ws", None, "PlanetScope Index Anomalies Hidden in (c)")]][:1] + \
      [[("ob", None, "Observed Field Signal"), ("ln", None, "Contribution (Colour of Row)")]]
for r_, row in enumerate(ROW):
    wsum = sum(5 + 1.6 + tw(t) for _, _, t in row) + 4.5 * (len(row) - 1); x = (W_ - wsum) / 2; y = yL - r_ * 5.6
    for k, c, t in row:
        if k == "dg": BG.plot([x, x + 5], [y - 1.3, y + 1.3], color="#9A9A9A", lw=0.7, ls=(0, (3, 2)))
        elif k == "h": BG.plot([x, x + 5], [y, y], color="black", lw=0.6); BG.plot(x + 2.5, y, "o", ms=3.4, mfc="white", mec="black", mew=0.6)
        elif k == "v": BG.plot([x + 2.5, x + 2.5], [y - 1.8, y + 1.8], color="black", lw=0.6); BG.plot(x + 2.5, y, "o", ms=3.4, mfc="white", mec="black", mew=0.6)
        elif k == "ob": BG.plot([x, x + 5], [y, y], color="black", lw=0.9); BG.plot(x + 2.5, y, "o", color="black", ms=1.6)
        elif k == "ln":
            for q, cc in enumerate([PROD, WATER, PS, SUM]): BG.plot([x + q * 1.25, x + (q + 1) * 1.25], [y, y], color=cc, lw=1.5, solid_capstyle="butt")
        BG.text(x + 6.6, y, t, ha="left", va="center"); x += 5 + 1.6 + tw(t) + 4.5
    rec(panel="legend", item="row_extent_mm", value=round((W_ - wsum) / 2, 1), value2=round((W_ + wsum) / 2, 1), note=f"y = {y:.1f} mm")
pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME, [r for r in REC if r.get("panel") == "legend"])
