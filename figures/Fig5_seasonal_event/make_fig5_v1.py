"""AquaFuse Fig. 5 - seasonal vs event agreement (v1, 13 Dec 2026). Concept v1 ('which scale does irrigation
break?'), built with the recommended option for every open choice (2025 root-zone example; pooled irrigated regime;
filled/outlined gap bars; variance-share panel kept; faded plot-season markers shown). PNG only.

(a) Worked example: probe and SMAP L4 root zone, 2025, Dryland vs AquaSpy, split into a seasonal part (15-day centred mean)
    and an event part (remainder); each z-scored within its plot-season; hatching = no probe record. Same decomposition as
    3_product_agreement/scripts/rq1_04_seasonal_event.py (edge days dropped); printed R are read from rq1_seasonal_event_long.csv
    and the recomputed values are checked against them (assert).
(b) Event share of probe variance per plot, season and depth: marker = 15-day window; grey bar = 7- to 31-day windows.
(c) Pooled R (15-day window, 95 % paired stationary-bootstrap CI) for rainfed (Dryland) and irrigated (AquaSpy + Water
    Schedule) at the seasonal and event scale, per product and depth. Gap bar between the regimes is filled where the paired
    CI of R(rainfed) - R(irrigated) excludes 0, outlined otherwise. Thin pale lines = 7- and 31-day windows. Faded markers =
    plot-season R (15-day window; seasonal ones left of 'Seasonal', event ones right of 'Event').
Inputs (inputs/): box4_analysis_long.csv (box4_step0_v3), rq1_seasonal_event_long.csv and rq1_probe_event_variance_share_W{7,15,31}.csv
(rq1_seasonal_event_v1). Nothing new is estimated. Outputs: Fig5_seasonal_event_v1.png (600 dpi), _plotted_values.csv, _caption.txt.
Set AQF_CHECK_PDF=<path> to also write a PDF for the Brain text check only (kept outside the figure folder).
"""
from pathlib import Path
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
INP = HERE / "inputs"
sys.path.insert(0, str(INP))
BRAIN = HERE.parents[2] / "Research Brain" / "templates"
for f in list((INP / "fonts").glob("*.ttf")) + (list((BRAIN / "fonts").glob("*.ttf")) if BRAIN.exists() else []):
    matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
plt.rcParams.update({"hatch.linewidth": 0.45})
NAME = "Fig5_seasonal_event_v1"
NOREC = "#A0A0A0"
C = dict(smap="#56B4E9", era5="#E69F00", gldas="#CC79A7")
SHADE = {"2023": "#B0B0B0", "2024": "#6A6A6A", "2025": "#000000"}
MK = {"Dryland": "o", "AquaSpy": "s", "Water Schedule": "^"}
LET = {"Dryland": "D", "AquaSpy": "A", "Water Schedule": "W"}
PLOTS = ["Dryland", "Water Schedule", "AquaSpy"]
YEARS = ["2023", "2024", "2025"]
PROD = [("SMAP_L4", "SMAP L4", C["smap"]), ("ERA5_Land", "ERA5-Land", C["era5"]), ("GLDAS_Noah", "GLDAS-Noah", C["gldas"])]
TGT = [("shallow", "10 cm"), ("profile", "10-60 cm")]
REC = []
def rec(**kv): REC.append(kv)

S = pd.read_csv(INP / "rq1_seasonal_event_long.csv", dtype={"year": str})
SI = S.set_index(["window_days", "component", "target", "product", "scope", "plot", "year"]).sort_index()
def g(W, comp, tgt, prod, scope, plot, year="all"):
    k = (W, comp, tgt, prod, scope, plot, year)
    return SI.loc[k] if k in SI.index else None
VS = {w: pd.read_csv(INP / f"rq1_probe_event_variance_share_W{w}.csv", dtype={"year": str}) for w in (7, 15, 31)}
L = pd.read_csv(INP / "box4_analysis_long.csv", parse_dates=["date_utc"])
GRID = pd.date_range(L[L.year == 2025].date_utc.min(), L[L.year == 2025].date_utc.max(), freq="D")
def dec(s, W=15):                                   # identical to rq1_04_seasonal_event.decompose
    sea = s.rolling(W, center=True, min_periods=int(np.ceil(W / 2))).mean(); ev = s - sea
    e = np.zeros(len(s), bool); e[: W // 2] = True; e[-(W // 2):] = True
    sea[e] = np.nan; ev[e] = np.nan; return sea, ev
def z(x): return (x - np.nanmean(x)) / np.nanstd(x)

W_, H_ = 190.0, 209.0
fig = plt.figure(figsize=(W_ / 25.4, H_ / 25.4))
def axmm(x, y, w, h): return fig.add_axes([x / W_, y / H_, w / W_, h / H_])
BG = axmm(0, 0, W_, H_); BG.set_xlim(0, W_); BG.set_ylim(0, H_); BG.axis("off")

# ------------------------------------------------------------------ (a) worked example
AX0, AW, AH, AG, AGY = 21.0, 46.0, 23.0, 3.0, 6.0
ATOP = H_ - 12.5                                   # titles above (pad 8 pt, LRN-006)
for j, pl in enumerate(["Dryland", "AquaSpy"]):
    d = L[(L["plot"] == pl) & (L.target == "profile") & (L.year == 2025) & (L["product"] == "SMAP_L4")].set_index("date_utc").reindex(GRID)
    so, eo = dec(d.obs); sp, ep = dec(d["prod"])
    for i, (lab, a_, b_, comp) in enumerate((("Seasonal", so, sp, "seasonal"), ("Event", eo, ep, "event"))):
        ax = axmm(AX0 + j * (AW + AG), ATOP - (i + 1) * AH - i * AGY, AW, AH)
        nr = d.obs.isna().values; k0 = None
        for t in range(len(GRID) + 1):
            if t < len(GRID) and nr[t] and k0 is None: k0 = t
            if (t == len(GRID) or not nr[t]) and k0 is not None:
                ax.axvspan(GRID[k0] - pd.Timedelta(hours=12), GRID[t - 1] + pd.Timedelta(hours=12), fc="white", ec=NOREC, hatch="//////", lw=0, zorder=0); k0 = None
        za, zb = z(a_), z(b_)
        ax.plot(GRID, za, color="black", lw=1.0, zorder=3); ax.plot(GRID, zb, color=C["smap"], lw=1.0, zorder=2)
        ax.axhline(0, color="#BBBBBB", lw=0.5, zorder=1)
        ax.set_ylim(-3.3, 3.3); ax.set_yticks([-2, 0, 2]); ax.set_yticklabels(["−2", "0", "2"])
        ax.set_xlim(GRID[0] - pd.Timedelta(days=1), GRID[-1] + pd.Timedelta(days=1))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[7, 8, 9, 10])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        r = g(15, comp, "profile", "SMAP_L4", "plot-year", pl, "2025")
        k = np.isfinite(a_.values) & np.isfinite(b_.values)
        assert abs(np.corrcoef(a_.values[k], b_.values[k])[0, 1] - r.R) < 1e-6
        ax.text(0.97 if pl == "Dryland" else 0.03, 0.95, f"R = {r.R:.2f}".replace("-", "−"), transform=ax.transAxes,
                ha="right" if pl == "Dryland" else "left", va="top", zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.6))
        if j: ax.tick_params(labelleft=False)
        else: ax.set_ylabel(f"{lab} (z)")
        if i == 0:
            ax.tick_params(labelbottom=False); ax.set_title(f"{pl} 2025", fontweight="bold", pad=8)
        for t_, va, vb in zip(GRID, za, zb):
            rec(panel="a", plot=pl, season="2025", depth="10-60 cm", component=comp, date=t_.date().isoformat(),
                probe_z=None if np.isnan(va) else round(float(va), 4), smap_z=None if np.isnan(vb) else round(float(vb), 4))
        rec(panel="a", plot=pl, season="2025", depth="10-60 cm", component=comp, metric="R (printed)", estimate=round(r.R, 4),
            ci_lo=round(r.R_lo, 4), ci_hi=round(r.R_hi, 4), n=int(r.n))
BG.text(0.2, H_ - 3.0, "(a)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ (b) event share of probe variance
BX, BWd = 128.5, 58.0
BBOT = ATOP - 2 * AH - AGY
axb = axmm(BX, BBOT, BWd, ATOP - BBOT)
rows = [("shallow", p) for p in PLOTS] + [("profile", p) for p in PLOTS]
ypos = {r: 6.6 - k - (0.6 if k >= 3 else 0) for k, r in enumerate(rows)}
for (tgt, pl), y0 in ypos.items():
    for k, yr in enumerate(YEARS):
        v = {w: VS[w][(VS[w].target == tgt) & (VS[w]["plot"] == pl) & (VS[w].year == yr)].probe_event_var_share for w in VS}
        if v[15].empty: continue
        yy = y0 + (1 - k) * 0.22
        axb.plot([v[7].iloc[0], v[31].iloc[0]], [yy, yy], color="#C8C8C8", lw=1.0, zorder=1)
        axb.plot(v[15].iloc[0], yy, marker=MK[pl], ms=3.6, mfc=SHADE[yr], mec="black", mew=0.4, zorder=3)
        rec(panel="b", plot=pl, season=yr, depth=dict(TGT)[tgt], metric="probe event variance share",
            estimate=round(v[15].iloc[0], 4), ci_lo=round(v[7].iloc[0], 4), ci_hi=round(v[31].iloc[0], 4), note="estimate W15; ci_lo/ci_hi = W7/W31")
axb.set_xlim(0, 1); axb.set_xticks([0, 0.5, 1]); axb.set_xticklabels(["0", "0.5", "1"])
axb.set_yticks(list(ypos.values())); axb.set_yticklabels([LET[p] for _, p in ypos]); axb.tick_params(axis="y", length=0)
axb.set_ylim(0.35, 7.15)
axb.set_xlabel("Event Share of Probe Variance")
axb.axhline(3.45, color="#BBBBBB", lw=0.5)
axb.text(0.98, 6.95, "10 cm", ha="right", va="top"); axb.text(0.98, 3.30, "10-60 cm", ha="right", va="top")
BG.text(BX - 6.5, ATOP + 0.8, "(b)", ha="left", va="bottom", fontweight="bold")

# ------------------------------------------------------------------ (c) scale x regime interaction
CX0, CW, CG, CH, CGY = 22.0, 53.0, 3.5, 40.0, 6.5
CTOP = BBOT - 4.5 - 6.0 - 7.5 - 6.0                # x labels of (b), axis title, ~6 mm gap, product titles (LRN-005/006)
for ri, (tk, tn) in enumerate(TGT):
    for ci, (pk, pn, pc) in enumerate(PROD):
        ax = axmm(CX0 + ci * (CW + CG), CTOP - (ri + 1) * CH - ri * CGY, CW, CH)
        ax.set_xlim(-0.58, 1.58); ax.set_ylim(-0.65, 1.0); ax.axhline(0, color="#BBBBBB", lw=0.5, zorder=0)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Seasonal", "Event"])
        ax.set_yticks([-0.5, 0, 0.5, 1.0]); ax.set_yticklabels(["−0.5", "0", "0.5", "1"])
        if ri == 0: ax.tick_params(labelbottom=False); ax.set_title(pn, fontweight="bold", pad=8)
        if ci: ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("R")
            BG.text(4.0, CTOP - (ri + 0.5) * CH - ri * CGY, tn, rotation=90, ha="center", va="center")
        for xi, comp in enumerate(("seasonal", "event")):
            for pl in PLOTS:
                off = (-0.46 if pl == "Dryland" else -0.30) if xi == 0 else (0.30 if pl == "Dryland" else 0.46)
                for yr in YEARS:
                    r = g(15, comp, tk, pk, "plot-year", pl, yr)
                    if r is None: continue
                    xx = xi + off + {"2023": -0.035, "2024": 0.0, "2025": 0.035}[yr] + (0.055 if pl == "AquaSpy" else 0)
                    ax.plot(xx, r.R, marker=MK[pl], ms=2.7, mfc=SHADE[yr], mec="none", alpha=0.5, zorder=1)
                    rec(panel="c", product=pn, depth=tn, component=comp, plot=pl, season=yr, window_days=15, metric="R plot-season",
                        estimate=round(r.R, 4), ci_lo=round(r.R_lo, 4), ci_hi=round(r.R_hi, 4), n=int(r.n))
            rf, ir = g(15, comp, tk, pk, "regime", "rainfed"), g(15, comp, tk, pk, "regime", "irrigated")
            ct = g(15, comp, tk, pk, "contrast", "rainfed - irrigated")
            sig = bool((ct.R_lo > 0) or (ct.R_hi < 0))
            ax.add_patch(Rectangle((xi - 0.035, min(rf.R, ir.R)), 0.07, abs(rf.R - ir.R), fc=pc if sig else "none", ec=pc, lw=0.7, zorder=2))
            rec(panel="c", product=pn, depth=tn, component=comp, plot="rainfed - irrigated", window_days=15, metric="dR (paired)",
                estimate=round(ct.R, 4), ci_lo=round(ct.R_lo, 4), ci_hi=round(ct.R_hi, 4), note="gap filled" if sig else "gap outlined")
            for r_, lab, dx, mk, mf in ((rf, "rainfed", -0.09, "o", pc), (ir, "irrigated", 0.09, "D", "white")):
                ax.plot([xi + dx] * 2, [r_.R_lo, r_.R_hi], color=pc, lw=0.8, zorder=3)
                ax.plot(xi + dx, r_.R, marker=mk, ms=4.3 if mk == "o" else 3.9, mfc=mf, mec=pc, mew=1.0, zorder=4)
                rec(panel="c", product=pn, depth=tn, component=comp, plot=lab, window_days=15, metric="R pooled",
                    estimate=round(r_.R, 4), ci_lo=round(r_.R_lo, 4), ci_hi=round(r_.R_hi, 4), n=int(r_.n))
        for lab, ls, dx in (("rainfed", "-", -0.09), ("irrigated", (0, (3, 1.5)), 0.09)):
            for W in (7, 31):
                ys = [g(W, c, tk, pk, "regime", lab).R for c in ("seasonal", "event")]
                ax.plot([dx, 1 + dx], ys, color=pc, lw=0.6, ls=ls, alpha=0.5, zorder=2)
                for c, y_ in zip(("seasonal", "event"), ys):
                    rec(panel="c", product=pn, depth=tn, component=c, plot=lab, window_days=W, metric="R pooled (window line)", estimate=round(y_, 4))
            ys = [g(15, c, tk, pk, "regime", lab).R for c in ("seasonal", "event")]
            ax.plot([dx, 1 + dx], ys, color=pc, lw=1.2, ls=ls, zorder=3)
BG.text(0.2, CTOP + 1.2, "(c)", ha="left", va="bottom", fontweight="bold")

# ------------------------------------------------------------------ legend (LRN-004/007)
fig.canvas.draw(); R_ = fig.canvas.get_renderer()
def tw(t):
    x = BG.text(0, 0, t); w = x.get_window_extent(R_).width / fig.dpi * 25.4; x.remove(); return w
lowest = min(a.get_tightbbox(R_).y0 for a in fig.axes if a is not BG) / fig.dpi * 25.4
yL = lowest - 8.5 - 2.0
E = [[("line", "black", "Probe"), ("line", C["smap"], "SMAP L4"), ("line", C["era5"], "ERA5-Land"), ("line", C["gldas"], "GLDAS-Noah"), ("hatch", None, "No Record"), ("ghost", None, "7 and 31 d Windows")],
     [("rf", None, "Rainfed (D)"), ("ir", None, "Irrigated (A + W)"), ("gap", None, "Gap, CI Excludes 0"), ("gapo", None, "Gap, CI Includes 0")],
     [(p, None, p) for p in PLOTS] + [(y, None, y) for y in YEARS]]
for r, row in enumerate(E):
    wsum = sum(5 + 1.6 + tw(t) for _, _, t in row) + 6.0 * (len(row) - 1); x = (W_ - wsum) / 2; y = yL - r * 6.0
    for k, c, t in row:
        if k == "line": BG.plot([x, x + 5], [y, y], color=c, lw=1.4)
        elif k == "hatch": BG.add_patch(Rectangle((x, y - 2), 5, 4, fc="white", ec=NOREC, hatch="//////", lw=0))
        elif k == "rf": BG.plot([x, x + 5], [y, y], color="#555555", lw=1.2); BG.plot(x + 2.5, y, marker="o", ms=4.3, mfc="#555555", mec="#555555")
        elif k == "ir": BG.plot([x, x + 5], [y, y], color="#555555", lw=1.2, ls=(0, (3, 1.5))); BG.plot(x + 2.5, y, marker="D", ms=3.9, mfc="white", mec="#555555", mew=1.0)
        elif k == "gap": BG.add_patch(Rectangle((x + 1.6, y - 2), 1.8, 4, fc="#777777", ec="#777777", lw=0.7))
        elif k == "gapo": BG.add_patch(Rectangle((x + 1.6, y - 2), 1.8, 4, fc="none", ec="#777777", lw=0.7))
        elif k == "ghost": BG.plot([x, x + 5], [y, y], color="#555555", lw=0.6, alpha=0.5)
        elif k in MK: BG.plot(x + 2.5, y, marker=MK[k], ms=4.0, mfc="white", mec="black", mew=0.7)
        else: BG.plot(x + 2.5, y, marker="o", ms=4.0, mfc=SHADE[k], mec="black", mew=0.4)
        BG.text(x + 6.6, y, t, ha="left", va="center"); x += 5 + 1.6 + tw(t) + 6.0
    rec(panel="legend", metric="row_extent_mm", ci_lo=round((W_ - wsum) / 2, 1), ci_hi=round((W_ + wsum) / 2, 1))
rec(panel="legend", metric="lowest_text_to_first_row_mm", estimate=round(lowest - (yL + 2.0), 1), note=f"bottom row y = {yL - 12:.1f} mm")

pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME, "| bottom legend row y =", round(yL - 12, 1), "mm")
