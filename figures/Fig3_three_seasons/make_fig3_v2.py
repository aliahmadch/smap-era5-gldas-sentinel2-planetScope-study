"""AquaFuse Fig. 3 - the three seasons at a glance (v2, 13 Dec 2026). Concept v2 ('season score').
v2: more vertical room between rows (panel letters), more room under the season titles,
(f) letter moved above the first comparator panel, wider legend spacing and more room above the legend; PNG only.

Columns: seasons 2023-2025 on one calendar window (1 Jun - 15 Oct). Rows (shared axes across seasons):
  (a) daily rain (bars) and logged irrigation per irrigated plot (hatched, below the axis; no log in 2023)
  (b) cumulative rain (+ irrigation) minus reference ET per plot
  (c) probe water content at six depths (10-60 cm), daily UTC means, Dryland / AquaSpy / Water Schedule,
      one shared scale; hatching = no record in the season span or excluded sensor (2025 Dryland 10 cm)
  (d) product root-zone water content (SMAP L4, ERA5-Land, GLDAS-Noah)
  (e) plot NDVI from PlanetScope and Sentinel-2; bar = plot-mean PlanetScope NDVI >= half its seasonal amplitude
  (f) season comparator: end-of-season balance, mean depth profiles, product season mean and 5-95 % range, peak NDVI
Storm layer: rain days >= 5 mm as hairlines (thicker >= 20 mm) and ticks above (c); irrigation ticks above (c).
Inputs (inputs/): master v3, RQ3 image tables, probe_daily_by_depth (built from the raw AquaSpy file, read only,
VWC = 0.157 + 0.063 x M/100, verified identical to master v3 10 cm and trapezoidal 10-60 cm values).
Outputs beside this script: Fig3_three_seasons_v2.png (600 dpi), _plotted_values.csv, _caption.txt.
Set AQF_CHECK_PDF=<path> to also write a PDF for the Brain text check only (kept outside the figure folder).
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image

HERE = Path(__file__).resolve().parent
INP = HERE / "inputs"
sys.path.insert(0, str(INP))
BRAIN = HERE.parents[2] / "Research Brain" / "templates"
if BRAIN.exists(): sys.path.insert(0, str(BRAIN))
for f in list((INP / "fonts").glob("*.ttf")) + (list((BRAIN / "fonts").glob("*.ttf")) if BRAIN.exists() else []):
    matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
plt.rcParams.update({"hatch.linewidth": 0.45})
NOREC = "#A0A0A0"
NAME = "Fig3_three_seasons_v2"
C = dict(smap="#56B4E9", era5="#E69F00", gldas="#CC79A7", s2="#6E6E6E", ps="#009E73", water="#0072B2")
SHADE = {2023: "#B0B0B0", 2024: "#6A6A6A", 2025: "#000000"}            # season shade, used only in (f)
YEARS = (2023, 2024, 2025)
TR = ["Dryland", "AquaSpy", "Water Schedule"]; LET = {"Dryland": "D", "AquaSpy": "A", "Water Schedule": "W"}
LS = {"Dryland": "-", "AquaSpy": (0, (4.0, 1.6)), "Water Schedule": (0, (1.0, 1.3))}
MK = {"Dryland": "o", "AquaSpy": "s", "Water Schedule": "^"}
PROD = [("smap_l4", "SMAP L4", C["smap"]), ("era5_land", "ERA5-Land", C["era5"]), ("gldas_noah_v21", "GLDAS-Noah", C["gldas"])]
DEP = [f"vwc_{k}cm" for k in range(10, 70, 10)]
VMIN, VMAX = 0.175, 0.215
GREYS = LinearSegmentedColormap.from_list("probe", ["#E4E4E4", "#000000"])   # stops short of white
REC = []
def rec(panel, season, item, **kv): REC.append(dict(panel=panel, season=season, item=item, **kv))

# ------------------------------------------------------------------ data
M = pd.read_csv(INP / "AquaFuse_Master_Matched_v3_2023-2025.csv", parse_dates=["date_utc"])
P = M[M.target == "profile"].copy()
PS = pd.read_csv(INP / "rq3_ps_plot_day_v1.csv", parse_dates=["date_utc"])
S2 = pd.read_csv(INP / "rq3_s2_plot_day_v1.csv", parse_dates=["date_utc"])
S2["ndvi"] = (S2.s2_sr_B08 - S2.s2_sr_B04) / (S2.s2_sr_B08 + S2.s2_sr_B04)
DPATH = INP / "probe_daily_by_depth_2023-2025.csv"
if not DPATH.exists():      # rebuild from the raw AquaSpy workbook (read only)
    raw = HERE.parents[1] / "0_data_raw" / "aquaspy_probe_15min_2023-2025.xlsx"
    parts = []
    for nm, df in pd.read_excel(raw, sheet_name=None).items():
        t = {"A": "AquaSpy", "D": "Dryland", "W": "Water Schedule"}[nm.split()[1][1]]
        df["date_utc"] = pd.to_datetime(df["Read Timestamp"]).dt.floor("D")
        g = df.groupby("date_utc")[[f"M0{k}" for k in range(1, 7)]].mean()
        d = pd.DataFrame({f"vwc_{10 * k}cm": 0.157 + g[f"M0{k}"] / 100 * 0.063 for k in range(1, 7)})
        d["year"] = int(nm[:4]); d["treatment"] = t; parts.append(d.reset_index())
    pd.concat(parts).to_csv(DPATH, index=False)
D = pd.read_csv(DPATH, parse_dates=["date_utc"])
# keep only probe days that are in master v3 (same completeness rule)
D = D.merge(P[["date_utc", "treatment"]], on=["date_utc", "treatment"])
D.loc[(D.year == 2025) & (D.treatment == "Dryland"), "vwc_10cm"] = np.nan     # decision 11: excluded sensor

def season_days(y):
    one = P[P.year == y].drop_duplicates("date_utc").sort_values("date_utc").set_index("date_utc")
    return one
def storms(y):
    one = season_days(y); s = one[one.kensington_rain_utc_day_mm >= 5].kensington_rain_utc_day_mm
    return s

# ------------------------------------------------------------------ layout (mm)
W, H = 190.0, 206.0
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
def axmm(x, y, w, h): return fig.add_axes([x / W, y / H, w / W, h / H])
X0, CW, GAP = 17.0, 45.0, 2.6
MX, MW = 163.0, 26.5
ROWS = [("a", 16.0), ("b", 23.0), ("c", 52.0), ("d", 24.0), ("e", 24.0)]
RGAP = 6.2
TOP = H - 10.5
Y = {}; yy = TOP
for lab, h in ROWS:
    yy -= h; Y[lab] = (yy, h); yy -= RGAP
BOTTOM_PANEL = Y["e"][0]
A = {}
for lab, h in ROWS:
    for k, y in enumerate(YEARS):
        ax = axmm(X0 + k * (CW + GAP), Y[lab][0], CW, h); A[(lab, y)] = ax
        ax.set_xlim(pd.Timestamp(f"{y}-06-01"), pd.Timestamp(f"{y}-10-15"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[7, 8, 9, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        for mth in (7, 8, 9, 10): ax.axvline(pd.Timestamp(f"{y}-{mth:02d}-01"), color="#EBEBEB", lw=0.5, zorder=-2)
        if lab != "e": ax.tick_params(labelbottom=False)
        if k: ax.tick_params(labelleft=False)
        if lab == "a": ax.set_title(str(y), fontweight="bold", pad=8)
for lab, _ in ROWS:      # panel letters sit in the gap above each row, clear of the y-axis titles
    fig.text(0.2 / W, (Y[lab][0] + Y[lab][1] + (0.4 if lab != "a" else 0.0)) / H, f"({lab})", fontweight="bold",
             va="bottom" if lab != "a" else "top", ha="left")

def hairlines(ax, s):
    for dt, v in s.items(): ax.axvline(dt, color=C["water"], lw=0.45 if v < 20 else 1.1, alpha=0.28, zorder=-1)

# ------------------------------------------------------------------ rows
for y in YEARS:
    one = season_days(y); st = storms(y)
    for dt, v in st.items(): rec("storm", y, "rain_ge5mm", date=dt.date(), value=v)
    # (a) water in
    a = A[("a", y)]
    a.bar(one.index, one.kensington_rain_utc_day_mm, width=1.0, color=C["water"], lw=0, zorder=2)
    for dt, v in one.kensington_rain_utc_day_mm.items(): rec("a", y, "rain_mm", date=dt.date(), value=v)
    for j, t in enumerate(["AquaSpy", "Water Schedule"]):
        q = P[(P.year == y) & (P.treatment == t) & (P.irrigation_mm > 0)]
        a.bar(q.date_utc + pd.Timedelta(hours=11 * j), -q.irrigation_mm, width=0.85, color="white", edgecolor=C["water"],
              hatch="//////" if j == 0 else "\\\\\\\\\\\\", lw=0.5, zorder=2)
        for _, r in q.iterrows(): rec("a", y, "irrigation_mm", plot=t, date=r.date_utc.date(), value=r.irrigation_mm)
    if y == 2023: a.text(pd.Timestamp("2023-07-27"), -21, "No Log", ha="center", va="center", color="#555555")
    a.axhline(0, color="k", lw=0.5, zorder=3); a.set_ylim(-42, 82); a.set_yticks([-25, 0, 25, 50, 75])
    a.set_yticklabels(["25", "0", "25", "50", "75"])
    hairlines(a, st)
    # (b) cumulative supply minus demand
    b = A[("b", y)]
    for t in TR:
        if y == 2023 and t != "Dryland": continue
        q = P[(P.year == y) & (P.treatment == t)].set_index("date_utc").reindex(one.index)
        irr = q.irrigation_mm.fillna(0) if y > 2023 else 0.0
        cb = (one.kensington_rain_utc_day_mm + irr - one.eto_mm).cumsum()
        b.plot(cb.index, cb.values, color="k", ls=LS[t], lw=1.0, zorder=3)
        for dt, v in cb.items(): rec("b", y, "cum_rain_irr_minus_eto_mm", plot=t, date=dt.date(), value=round(v, 1))
    b.axhline(0, color="k", lw=0.4, zorder=2); b.set_ylim(-330, 240); b.set_yticks([-300, -150, 0, 150])
    hairlines(b, st)
    # (c) probe fingerprints
    c = A[("c", y)]; c.set_ylim(0, 3.42); c.set_yticks([])
    span = pd.date_range(one.index.min(), one.index.max()); x = mdates.date2num(span)
    for j, t in enumerate(TR):
        yb = 2 - j
        c.add_patch(Rectangle((x[0] - 0.5, yb + 0.04), len(x), 0.92, fc="white", ec=NOREC, hatch="//////", lw=0, zorder=0))
        q = D[(D.year == y) & (D.treatment == t)].set_index("date_utc").reindex(span)
        Z = q[DEP].T.values.astype(float)
        c.pcolormesh(np.r_[x, x[-1] + 1] - 0.5, yb + np.linspace(0.04, 0.96, 7)[::-1], np.ma.masked_invalid(Z),
                     cmap=GREYS, vmin=VMIN, vmax=VMAX, shading="flat", zorder=1, rasterized=True)
        for dt, r in q.dropna(how="all", subset=DEP).iterrows():
            rec("c", y, "probe_vwc_m3m3", plot=t, date=dt.date(), **{k: (None if pd.isna(r[k]) else round(r[k], 4)) for k in DEP})
        if t != "Dryland":
            irr = P[(P.year == y) & (P.treatment == t) & (P.irrigation_mm > 0)].date_utc
            c.vlines(mdates.date2num(irr), yb + 0.965, yb + 1.035, color=C["water"], lw=1.0, zorder=3)
    c.vlines(mdates.date2num(st.index), 3.06, 3.38, color=C["water"], lw=[0.6 if v < 20 else 1.5 for v in st.values], zorder=3)
    for s_ in ("left", "bottom"): c.spines[s_].set_visible(False)
    c.tick_params(axis="x", length=0)
    # (d) products
    d = A[("d", y)]
    for p, nm, col in PROD:
        d.plot(one.index, one[p + "_vwc_m3_m3"], color=col, lw=1.0, zorder=3)
        for dt, v in one[p + "_vwc_m3_m3"].items(): rec("d", y, "root_zone_vwc_m3m3", product=nm, date=dt.date(), value=round(v, 4))
    d.set_ylim(0.05, 0.42); d.set_yticks([0.1, 0.2, 0.3, 0.4])
    hairlines(d, st)
    # (e) canopy
    e = A[("e", y)]
    for t in TR:
        q = PS[(PS.season == y) & (PS.treatment == t)]
        e.plot(q.date_utc, q.ps_ndvi_mean, MK[t], ms=2.5, mfc=C["ps"], mec=C["ps"], mew=0.5, ls="none", zorder=4)
        for _, r in q.iterrows(): rec("e", y, "ndvi_planetscope", plot=t, date=r.date_utc.date(), value=round(r.ps_ndvi_mean, 4))
        s = S2[(S2.season == y) & (S2.treatment == t)]
        e.plot(s.date_utc, s.ndvi, MK[t], ms=2.7, mfc="white", mec=C["s2"], mew=0.7, ls="none", zorder=5)
        for _, r in s.iterrows(): rec("e", y, "ndvi_sentinel2", plot=t, date=r.date_utc.date(), value=round(r.ndvi, 4))
    nd = PS[PS.season == y].groupby("date_utc").ps_ndvi_mean.mean().rolling(3, center=True, min_periods=1).median()
    pk = nd.idxmax(); half = nd.min() + 0.5 * (nd.max() - nd.min())
    up = nd[:pk][nd[:pk] >= half].index.min(); dn = nd[pk:][nd[pk:] < half].index.min()
    dn_end = dn if pd.notna(dn) else nd.index.max()
    e.plot([up, dn_end], [0.075, 0.075], color=C["ps"], lw=2.6, solid_capstyle="butt", zorder=3)
    rec("e", y, "full_canopy_bar", start=up.date(), end=dn_end.date(), closes_in_record=bool(pd.notna(dn)),
        rule="plot-mean PlanetScope NDVI, 3-image running median >= min + 0.5 x (max - min)")
    e.set_ylim(0.0, 1.0); e.set_yticks([0.25, 0.5, 0.75, 1.0])
    hairlines(e, st)

A[("a", 2023)].set_ylabel("Water (mm)")
A[("b", 2023)].set_ylabel("Balance (mm)")
A[("c", 2023)].set_ylabel("Probe Depth", labelpad=13)
A[("d", 2023)].set_ylabel("VWC (m³/m³)")
A[("e", 2023)].set_ylabel("NDVI")
c0 = A[("c", 2023)]
for j, t in enumerate(TR):
    c0.text(-0.035, 2.5 - j, LET[t], transform=c0.get_yaxis_transform(), ha="right", va="center", fontweight="bold")

# ------------------------------------------------------------------ (f) season comparator
fig.text((MX - 5.0) / W, (Y["b"][0] + Y["b"][1] + 0.4) / H, "(f)", fontweight="bold", va="bottom", ha="left")
def season_axis(ax, labels=True):
    ax.set_xlim(-0.55, 2.55); ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["2023", "2024", "2025"] if labels else [])
    ax.tick_params(labelleft=False)
# (f-b) end-of-season balance per plot
fb = axmm(MX, *Y["b"][:1], MW, Y["b"][1]) if False else axmm(MX, Y["b"][0], MW, Y["b"][1])
for k, y in enumerate(YEARS):
    one = season_days(y)
    for i, t in enumerate(TR):
        if y == 2023 and t != "Dryland": continue
        q = P[(P.year == y) & (P.treatment == t)]
        v = one.kensington_rain_utc_day_mm.sum() + (q.irrigation_mm.sum() if y > 2023 else 0) - one.eto_mm.sum()
        fb.plot(k + (i - 1) * 0.22, v, MK[t], ms=3.6, mfc=SHADE[y], mec="k", mew=0.5)
        rec("f", y, "season_balance_mm", plot=t, value=round(v, 1))
fb.axhline(0, color="k", lw=0.4); fb.set_ylim(-330, 240); fb.set_yticks([-300, -150, 0, 150]); season_axis(fb, labels=False)
# (f-c) mean depth profiles per plot (seasons by shade)
hc = Y["c"][1] / 3.42
for j, t in enumerate(TR):
    ax = axmm(MX, Y["c"][0] + (2 - j) * hc + 0.04 * hc, MW, 0.92 * hc)
    for y in YEARS:
        q = D[(D.year == y) & (D.treatment == t)]
        prof = q[DEP].mean().values
        ax.plot(prof, np.arange(10, 70, 10), "-o", color=SHADE[y], ms=1.9, lw=0.9, zorder=3)
        rec("f", y, "mean_depth_profile", plot=t, **{k: (None if np.isnan(v) else round(v, 4)) for k, v in zip(DEP, prof)})
    ax.set_ylim(66, 4); ax.set_yticks([10, 60]); ax.set_xlim(VMIN, VMAX)
    ax.tick_params(axis="y", labelleft=True, pad=1.0)
    ax.set_xticks([0.18, 0.20]); ax.tick_params(labelbottom=(j == 2))
    if j == 2: ax.set_xticklabels(["0.18", "0.20"])
# (f-d) product season mean and 5-95 % range
fd = axmm(MX, Y["d"][0], MW, Y["d"][1])
for i, (p, nm, col) in enumerate(PROD):
    for k, y in enumerate(YEARS):
        v = season_days(y)[p + "_vwc_m3_m3"]; xx = i + (k - 1) * 0.27
        lo, hi = v.quantile([0.05, 0.95])
        fd.plot([xx, xx], [lo, hi], color=col, lw=1.1, solid_capstyle="butt")
        fd.plot(xx, v.mean(), "o", ms=3.0, mfc=SHADE[y], mec=col, mew=0.9, zorder=4)
        rec("f", y, "product_season_summary", product=nm, mean=round(v.mean(), 4), p05=round(lo, 4), p95=round(hi, 4))
fd.set_ylim(0.05, 0.42); fd.set_yticks([0.1, 0.2, 0.3, 0.4]); fd.set_xlim(-0.6, 2.6); fd.set_xticks([]); fd.tick_params(labelleft=False)
# (f-e) peak plot NDVI (PlanetScope) per season
fe = axmm(MX, Y["e"][0], MW, Y["e"][1])
for k, y in enumerate(YEARS):
    for i, t in enumerate(TR):
        q = PS[(PS.season == y) & (PS.treatment == t)].ps_ndvi_mean
        fe.plot(k + (i - 1) * 0.22, q.max(), MK[t], ms=3.4, mfc=SHADE[y], mec=C["ps"], mew=0.8)
        rec("f", y, "peak_ndvi_planetscope", plot=t, value=round(q.max(), 4))
fe.set_ylim(0.0, 1.0); fe.set_yticks([0.25, 0.5, 0.75, 1.0]); season_axis(fe)

# ------------------------------------------------------------------ legend (about 6 mm below the x labels' baseline area, rule LRN-004)
def handle_line(**k): return Line2D([], [], **k)
def rect(**k): return Rectangle((0, 0), 1, 1, **k)
ROWS_L = [
    [(rect(fc=C["water"], ec="none"), "Rain"), (rect(fc="white", ec=C["water"], hatch="//////", lw=0.5), "Irrigation"),
     (handle_line(color=C["water"], lw=1.1, alpha=0.5), "Rain ≥ 5 mm"), (rect(fc="white", ec=NOREC, hatch="//////", lw=0.5), "No Record")],
    [(handle_line(color="k", ls=LS[t], marker=MK[t], ms=3.2, mfc="white", lw=1.0), t) for t in TR]
    + [(handle_line(color=SHADE[y], marker="o", ls="none", ms=3.6), str(y)) for y in YEARS],
    [(handle_line(color=c, lw=1.4), n) for _, n, c in PROD]
    + [(handle_line(color=C["ps"], marker="o", ls="none", ms=3.4), "PlanetScope"),
       (handle_line(color=C["s2"], marker="o", mfc="white", ls="none", ms=3.6, mew=0.8), "Sentinel-2"),
       (handle_line(color=C["ps"], lw=2.6, solid_capstyle="butt"), "Full Canopy")]]
yL = BOTTOM_PANEL - 6.0 - 9.0           # first legend row: x tick labels (~4.5 mm) + ~8.5 mm clear (v2: more room)
XC = W / 2              # v2: legend rows centred on the page (wider spacing)
LEG = []
X_ROW0 = 11.0        # row 1 + colour-bar group centred on the page; checked in the CSV row extents
for r, hh in enumerate(ROWS_L):
    lg = fig.legend([h for h, _ in hh], [l for _, l in hh], loc="center left" if r == 0 else "center",
                    bbox_to_anchor=((X_ROW0 if r == 0 else XC) / W, (yL - r * 5.8) / H),
                    ncol=len(hh), frameon=False, handlelength=1.6, handletextpad=0.45, columnspacing=1.7, borderaxespad=0)
    LEG.append(lg)
fig.canvas.draw()
bb = LEG[0].get_window_extent(); x_end = bb.x1 / fig.dpi * 25.4
cax = axmm(x_end + 36.0, yL - 1.1, 22.0, 2.2)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(VMIN, VMAX), cmap=GREYS), cax=cax, orientation="horizontal")
cb.set_ticks([]); cb.outline.set_linewidth(0.5)
cax.text(-0.04, 0.5, "0.18", transform=cax.transAxes, ha="right", va="center")
cax.text(1.04, 0.5, "0.21", transform=cax.transAxes, ha="left", va="center")
fig.text((x_end + 6.8) / W, yL / H, "Probe VWC", ha="left", va="center")
rec("legend", None, "colour_scale", vmin=VMIN, vmax=VMAX, note="2nd-98th percentile range of daily depth values; outside values clipped; end labels rounded")
for lg in LEG:
    b_ = lg.get_window_extent(); rec("legend", None, "row_extent_mm", x0=round(b_.x0 / fig.dpi * 25.4, 1), x1=round(b_.x1 / fig.dpi * 25.4, 1))
rec("legend", None, "colour_bar_group_end_mm", x1=round(x_end + 36.0 + 22.0 + 6.5, 1))

# ------------------------------------------------------------------ save
pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
import os
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME)
