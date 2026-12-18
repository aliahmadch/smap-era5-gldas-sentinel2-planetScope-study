"""AquaFuse Fig. 6 - wetting and drying events (v1, 13 Dec 2026). Concept ('the products answer rain, the
probe answers infiltration'), built with the recommended option for every open choice: rows sorted by storm rain;
window -2 to +8 days; brown-teal scale capped at +/-1.5 z; drying shown in the process ladder only; product-only responses
left to the text. PNG only.

(a) Peri-storm rasters: one row per storm-plot pair (storms >= 5 mm, rq1_storm_events.csv, main set: 2023 irrigated plots
    excluded; 2025 Dryland 10 cm excluded), days -2..+8 from storm start; cell = (value(day) - value(day before storm)) / SD
    of that series in the plot-season (same unit as jump_z in rq1_03_events.py). Grey = on or after the first later day with
    rain >= 1 mm or irrigation (outside the clean window). Margin: storm rain (mm) and season strip.
(b) Share of storm-plot pairs with a response ('responded' in rq1_storm_events.csv: jump > 0.5 SD of daily changes) in three
    rain classes; 95 % CI from resampling storm dates (all plots of one date together), 2,000 reps, as in rq1_03_events.py.
    New derived numbers from the existing table.
(c) Process ladder: estimate and 95 % CI read from rq1_event_comparison.csv (main = True). Nothing re-estimated.
Inputs (inputs/): box4_analysis_long.csv (box4_step0_v3), rq1_storm_events.csv, rq1_event_comparison.csv (box4_step3_v3).
Outputs: Fig6_wetting_drying_v1.png (600 dpi), _plotted_values.csv, _caption.txt.
Set AQF_CHECK_PDF=<path> to also write a PDF for the Brain text check only (kept outside the figure folder).
"""
from pathlib import Path
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
INP = HERE / "inputs"
sys.path.insert(0, str(INP))
BRAIN = HERE.parents[2] / "Research Brain" / "templates"
for f in list((INP / "fonts").glob("*.ttf")) + (list((BRAIN / "fonts").glob("*.ttf")) if BRAIN.exists() else []):
    matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
NAME = "Fig6_wetting_drying_v1"
SER = ["probe", "SMAP_L4", "ERA5_Land", "GLDAS_Noah"]; PR = SER[1:]
LAB = {"probe": "Probe", "SMAP_L4": "SMAP L4", "ERA5_Land": "ERA5-Land", "GLDAS_Noah": "GLDAS-Noah"}
COL = {"probe": "#000000", "SMAP_L4": "#56B4E9", "ERA5_Land": "#E69F00", "GLDAS_Noah": "#CC79A7"}
SHADE = {2023: "#B0B0B0", 2024: "#6A6A6A", 2025: "#000000"}
WATER, OUT, WET, DRY = "#0072B2", "#DADADA", "#01665E", "#8C510A"
TG = [("shallow", "10 cm"), ("profile", "10-60 cm")]
CMAP = LinearSegmentedColormap.from_list("wetdry", [DRY, "#D8B365", "#F6E8C3", "#F5F5F5", "#C7EAE5", "#5AB4AC", WET])
VM = 1.5; K = np.arange(-2, 9); B = 2000
REC = []
def rec(**kv): REC.append(kv)

L = pd.read_csv(INP / "box4_analysis_long.csv", parse_dates=["date_utc"])
E = pd.read_csv(INP / "rq1_storm_events.csv", parse_dates=["storm_start", "storm_end"]); E = E[~E.irrig_unknown].copy()
R = pd.read_csv(INP / "rq1_event_comparison.csv"); R = R[R.main.astype(str) == "True"]
L["sd_o"] = L.groupby(["plot", "target", "product", "year"])["obs"].transform("std")
L["sd_p"] = L.groupby(["plot", "target", "product", "year"])["prod"].transform("std")
G = {k: g.set_index("date_utc").sort_index() for k, g in L.groupby(["plot", "target", "product"])}
rain = L.drop_duplicates("date_utc").set_index("date_utc").rain_mm.sort_index()

def raster(tgt):
    P = E[(E.series == "probe") & (E.target == tgt)].copy()
    P["po"] = P["plot"].map({"Dryland": 0, "Water Schedule": 1, "AquaSpy": 2})
    P = P.sort_values(["rain_mm", "storm_start", "po"], ascending=[False, True, True]).reset_index(drop=True)
    M = {s: np.full((len(P), len(K)), np.nan) for s in SER}; mask = np.zeros((len(P), len(K)), bool)
    for i, r in P.iterrows():
        pre = r.storm_start - pd.Timedelta(days=1); stop = None
        irr = G[(r["plot"], tgt, "SMAP_L4")].irrigation_mm
        for j, k in enumerate(K):
            d = r.storm_start + pd.Timedelta(days=int(k))
            if stop is None and d > r.storm_end and (rain.get(d, 0) >= 1 or irr.get(d, 0) > 0): stop = k
            mask[i, j] = stop is not None and k >= stop
            for s in SER:
                g = G[(r["plot"], tgt, "SMAP_L4" if s == "probe" else s)]
                c, sd = ("obs", "sd_o") if s == "probe" else ("prod", "sd_p")
                if d in g.index and pre in g.index:
                    M[s][i, j] = (g.loc[d, c] - g.loc[pre, c]) / g.loc[d, sd]
    for i, r in P.iterrows():                                   # check: probe/product jump in the window = stored jump_z
        for s in SER:
            jz = E[(E.target == tgt) & (E.series == s) & (E.storm_start == r.storm_start) & (E["plot"] == r["plot"])].jump_z.iloc[0]
            n_end = (r.storm_end - r.storm_start).days + 2
            assert abs(np.nanmax(M[s][i, 2:3 + n_end]) - jz) < 1e-6, (tgt, s, r.storm_start)
        for j, k in enumerate(K):
            for s in SER:
                rec(panel="a", depth=dict(TG)[tgt], row=i, storm_start=r.storm_start.date(), plot=r["plot"], year=r.year,
                    rain_mm=r.rain_mm, day=int(k), series=LAB[s], change_z=round(M[s][i, j], 4), outside_clean_window=bool(mask[i, j]))
    return P, M, mask

# ------------------------------------------------------------------ canvas (mm)
W_, H_ = 190, 192
fig = plt.figure(figsize=(W_ / 25.4, H_ / 25.4))
BG = fig.add_axes([0, 0, 1, 1]); BG.set_xlim(0, W_); BG.set_ylim(0, H_); BG.axis("off")
def ax_mm(x, y, w, h): return fig.add_axes([x / W_, y / H_, w / W_, h / H_])

# ------------------------------------------------------------------ (a) rasters
RH = 0.6; X0 = 30.0; RW = 34.5; RG = 3.2; MW = 12.0; SW = 1.6
y_top = H_ - 12.0
BG.text(0.2, H_ - 3.0, "(a)", ha="left", va="top", fontweight="bold")
for bi, (tgt, tn) in enumerate(TG):
    P, M, mask = raster(tgt); n = len(P); hh = n * RH
    if bi == 1: y_top -= 6.0
    yb = y_top - hh
    axr = ax_mm(X0 - SW - 1.0 - MW, yb, MW, hh)                # storm rain margin
    axr.barh(np.arange(n), P.rain_mm.values, height=0.92, color=WATER, lw=0)
    axr.set_xlim(120, 0); axr.set_ylim(n - 0.5, -0.5); axr.set_yticks([]); axr.set_xticks([100, 0])
    for sp in ("left", "top"): axr.spines[sp].set_visible(False)
    axr.spines["right"].set_visible(True)
    if bi == 1: axr.set_xlabel("Rain (mm)")
    else: axr.set_xticklabels([])
    axs = ax_mm(X0 - SW - 0.5, yb, SW, hh)                    # season strip
    axs.imshow(np.array([[matplotlib.colors.to_rgb(SHADE[y])] for y in P.year]), aspect="auto", interpolation="nearest",
               extent=[0, 1, n - 0.5, -0.5]); axs.axis("off")
    BG.text(4.0, yb + hh / 2, tn, rotation=90, ha="center", va="center")
    brk = np.where(P.storm_start.values[1:] != P.storm_start.values[:-1])[0]
    for j, s in enumerate(SER):
        ax = ax_mm(X0 + j * (RW + RG), yb, RW, hh)
        ext = [K[0] - .5, K[-1] + .5, n - .5, -.5]
        ax.imshow(np.ma.masked_array(M[s], mask), aspect="auto", cmap=CMAP, vmin=-VM, vmax=VM, interpolation="nearest", extent=ext)
        ax.imshow(np.where(mask, 1.0, np.nan), aspect="auto", cmap=ListedColormap([OUT]), interpolation="nearest", extent=ext)
        for yy in brk: ax.axhline(yy + .5, color="white", lw=0.25)
        ax.axvline(-0.5, color="black", lw=0.6, ls=(0, (2, 1.5)))
        for sp in ("top", "right"): ax.spines[sp].set_visible(True)
        ax.set_yticks([]); ax.set_xticks([0, 2, 4, 6, 8])
        if bi == 0:
            ax.set_xticklabels([]); ax.set_title(LAB[s], pad=8, fontweight="bold")
            BG.plot([X0 + j * (RW + RG), X0 + j * (RW + RG) + RW], [y_top + 1.4] * 2, color=COL[s], lw=2.2, solid_capstyle="butt")
        elif j == 0:
            ax.set_xlabel("Days Since Storm Start", x=(2 * (RW + RG) - RG / 2) / RW, ha="center")
    y_top = yb
BOT_A = y_top

# ------------------------------------------------------------------ (b) size response
rng = np.random.default_rng(20261213)
E["rc"] = pd.cut(E.rain_mm, [5, 10, 20, 1000], right=False, labels=[0, 1, 2]).astype(int)
CLS = ["5-10", "10-20", "≥20"]
HB = 36.0; TOP_B = BOT_A - 10.5 - 6.0 - 6.5; YB = TOP_B - HB
BX = 20.0; BW = 32.0; BGAP = 4.5
for bi, (tgt, tn) in enumerate(TG):
    ax = ax_mm(BX + bi * (BW + BGAP), YB, BW, HB)
    for si, s in enumerate(SER):
        ys, lo, hi, ns = [], [], [], []
        for c in range(3):
            d = E[(E.target == tgt) & (E.series == s) & (E.rc == c)]
            ids = d.storm_start.unique(); grp = {i: d[d.storm_start == i].responded.values.astype(float) for i in ids}
            bs = [np.concatenate([grp[i] for i in rng.choice(ids, len(ids))]).mean() for _ in range(B)]
            ys.append(100 * d.responded.mean()); lo.append(100 * np.percentile(bs, 2.5)); hi.append(100 * np.percentile(bs, 97.5))
            rec(panel="b", depth=tn, series=LAB[s], rain_class_mm=CLS[c], n_pairs=len(d), n_storms=len(ids),
                metric="share responding (%)", estimate=round(ys[-1], 2), ci_lo=round(lo[-1], 2), ci_hi=round(hi[-1], 2))
        x = np.arange(3) + (si - 1.5) * 0.1
        ax.vlines(x, lo, hi, color=COL[s], lw=0.8, zorder=2)
        ax.plot(x, ys, "-o", color=COL[s], ms=3.4, lw=1.4 if s == "probe" else 1.0, zorder=4 if s == "probe" else 3)
    ax.set_xticks(range(3)); ax.set_xticklabels(CLS); ax.set_xlim(-0.45, 2.45); ax.set_ylim(0, 102); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title(tn, pad=8)
    if bi == 0: ax.set_ylabel("Storms With Response (%)")
    else: ax.set_yticklabels([])
    if bi == 0: ax.set_xlabel("Storm Rain (mm)", x=(BW + BGAP / 2) / BW, ha="center")
BG.text(0.2, TOP_B + 9.0, "(b)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ (c) process ladder
Q = [("storm detected", "Caught (%)", 100, (40, 102), [50, 75, 100]),
     ("storm lag (days)", "Lag Gap (d)", 1, (-1.6, 1.6), [-1, 0, 1]),
     ("storm jump (z)", r"Size $\rho$", 1, (-0.25, 1), [0, 0.5, 1]),
     ("drying rate (z/day)", r"Rate $\rho$", 1, (-0.25, 1), [0, 0.5, 1])]
CW = 17.0; CG = 3.4; CX = W_ - 4 * CW - 3 * CG - 2.5
ROWS = [(t, p) for t, _ in TG for p in PR]
def ry(ri): return ri + (0.8 if ri >= 3 else 0)
for qi, (q, lab, f, xl, xt) in enumerate(Q):
    ax = ax_mm(CX + qi * (CW + CG), YB, CW, HB)
    for ri, (t, p) in enumerate(ROWS):
        r = R[(R.target == t) & (R["product"] == p) & (R.quantity == q)].iloc[0]
        ax.hlines(ry(ri), r.ci_lo * f, r.ci_hi * f, color=COL[p], lw=1.0)
        ax.plot(r.estimate * f, ry(ri), "o", color=COL[p], ms=4.0)
        rec(panel="c", depth=dict(TG)[t], series=LAB[p], metric=f"{q}: {r.statistic}", n_pairs=int(r.n_pairs),
            estimate=round(r.estimate * f, 4), ci_lo=round(r.ci_lo * f, 4), ci_hi=round(r.ci_hi * f, 4))
    ax.set_ylim(ry(5) + 0.7, -0.7); ax.set_xlim(*xl); ax.set_xticks(xt)
    if qi >= 2: ax.set_xticklabels(["0", "0.5", "1"])
    ax.axvline(100 if qi == 0 else 0, color="#BDBDBD", lw=0.6, zorder=0)
    ax.axhline(2.9, color="#BDBDBD", lw=0.5, ls=(0, (1, 1.5)))
    ax.set_yticks([]); ax.spines["left"].set_visible(qi == 0); ax.set_xlabel(lab)
    BG.plot([CX + qi * (CW + CG), CX + qi * (CW + CG) + CW], [TOP_B + 1.6] * 2, color=WET if qi < 3 else DRY, lw=2.2, solid_capstyle="butt")
    if qi == 0:
        for ri, tn in ((1, "10 cm"), (4.8, "10-60 cm")):
            ax.text(-0.06, ry(1) if ri == 1 else 4.8, tn, transform=ax.get_yaxis_transform(), ha="right", va="center")
BG.text(CX + (3 * CW + 2 * CG) / 2, TOP_B + 4.2, "Wetting", ha="center", va="bottom", fontweight="bold")
BG.text(CX + 3 * (CW + CG) + CW / 2, TOP_B + 4.2, "Drying", ha="center", va="bottom", fontweight="bold")
BG.text(CX - 16.0, TOP_B + 9.0, "(c)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ legend (LRN-004/007)
fig.canvas.draw(); R_ = fig.canvas.get_renderer()
def tw(t):
    x = BG.text(0, 0, t); w = x.get_window_extent(R_).width / fig.dpi * 25.4; x.remove(); return w
lowest = min(a.get_tightbbox(R_).y0 for a in fig.axes if a is not BG) / fig.dpi * 25.4
yL = lowest - 8.5 - 2.0
CBW = 26.0
ROW = [[("line", s, LAB[s]) for s in SER] + [("out", None, "Next Rain or Irrigation")],
       [("season", y, str(y)) for y in (2023, 2024, 2025)] + [("cbar", None, "Change Since Day Before (z)")]]
for r, row in enumerate(ROW):
    def wid(k, t): return (tw(t) + 2.0 + tw("−1.5") + 1.2 + CBW + 1.2 + tw("1.5")) if k == "cbar" else (5 + 1.6 + tw(t))
    wsum = sum(wid(k, t) for k, _, t in row) + 6.0 * (len(row) - 1); x = (W_ - wsum) / 2; y = yL - r * 6.0
    for k, c, t in row:
        if k == "line": BG.plot([x, x + 5], [y, y], color=COL[c], lw=1.4); BG.plot(x + 2.5, y, "o", color=COL[c], ms=3.4)
        elif k == "out": BG.add_patch(Rectangle((x, y - 1.6), 5, 3.2, fc=OUT, ec="none"))
        elif k == "season": BG.add_patch(Rectangle((x + 1.7, y - 1.6), 1.6, 3.2, fc=SHADE[c], ec="none"))
        if k == "cbar":
            BG.text(x, y, t, ha="left", va="center"); xx = x + tw(t) + 2.0
            BG.text(xx, y, "−1.5", ha="left", va="center"); xx += tw("−1.5") + 1.2
            cb = BG.inset_axes([xx, y - 1.3, CBW, 2.6], transform=BG.transData)
            cb.imshow(np.linspace(-VM, VM, 256)[None, :], aspect="auto", cmap=CMAP, extent=[0, 1, 0, 1]); cb.set_xticks([]); cb.set_yticks([])
            for sp in cb.spines.values(): sp.set_linewidth(0.5)
            BG.text(xx + CBW + 1.2, y, "1.5", ha="left", va="center")
        else: BG.text(x + 6.6, y, t, ha="left", va="center")
        x += wid(k, t) + 6.0
    rec(panel="legend", metric="row_extent_mm", ci_lo=round((W_ - wsum) / 2, 1), ci_hi=round((W_ + wsum) / 2, 1))
rec(panel="legend", metric="lowest_text_to_first_row_mm", estimate=round(lowest - (yL + 2.0), 1), note=f"bottom row y = {yL - 6:.1f} mm")

pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME, "| bottom legend row y =", round(yL - 6, 1), "mm |", [r for r in REC if r.get("panel") == "legend"])
