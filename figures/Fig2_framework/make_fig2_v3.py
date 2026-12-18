"""AquaFuse Fig. 2 - framework and methodology (v3, 17 Dec 2026: research-question labels and figure tags removed; rows and pins now name panels c-e). From v2 (12 Dec 2026). v2: more space above the legend.

Layout:
  (a) data foundation: six sources ordered by support (as Fig. 1e), real data miniatures, role matrix RQ1-RQ3
  (b) harmonisation: UTC day, depth pairing, plot pixels, anomaly and seasonal/event split; master-table spine
  (c) RQ1, (d) RQ2, (e) RQ3 lanes: method glyphs (schematic, no results) with tags to Figs 3-14
  (f) safeguards with RQ pins
Real data in (a) and (b): master v3, raw AquaSpy file (read only), PlanetScope 2024-08-30 scene, Sentinel-2
2024-08-30 (fetch_fig2_data_v1.py), product cells, plot polygons, RQ3 image tables. Lanes (c-e) are method
schematics drawn from fixed synthetic curves (marked 'schematic' in the plotted-values CSV); they show no results.
Outputs (beside this script): Fig2_framework_v1.{pdf,svg,png,tif}, _plotted_values.csv, _caption.txt.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd, geopandas as gpd, rasterio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyBboxPatch
from rasterio.features import rasterize
from PIL import Image

HERE = Path(__file__).resolve().parent
INP, DL = HERE / "inputs", HERE / "downloads"
sys.path.insert(0, str(INP))
BRAIN = HERE.parents[2] / "Research Brain" / "templates"
if BRAIN.exists(): sys.path.insert(0, str(BRAIN))
for f in list((INP / "fonts").glob("*.ttf")) + (list((BRAIN / "fonts").glob("*.ttf")) if BRAIN.exists() else []):
    matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
plt.rcParams.update({"hatch.linewidth": 0.6})
NAME = "Fig2_framework_v3"
UTM = "EPSG:32620"
W, H = 190.0, 230.0
C = dict(smap="#56B4E9", era5="#E69F00", gldas="#CC79A7", s2="#6E6E6E", ps="#009E73", probe="#000000",
         water="#0072B2", site="#E0303F", frame="#222222", head="#E8E8E8", train="#CFCFCF", band="#DDDDDD")
REC = []
def rec(panel, item, **kv): REC.append(dict(panel=panel, item=item, **kv))

fig = plt.figure(figsize=(W / 25.4, H / 25.4))
O = fig.add_axes([0, 0, 1, 1], zorder=-5); O.set_xlim(0, W); O.set_ylim(0, H); O.axis("off")
def axmm(x, y, w, h, z=1):
    a = fig.add_axes([x / W, y / H, w / W, h / H], zorder=z); return a
def blank(a):
    a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]; a.patch.set_alpha(0); return a
def T(x, y, s, bold=False, ha="left", va="center", col="k", **k):
    return O.text(x, y, s, ha=ha, va=va, color=col, fontweight="bold" if bold else "normal", **k)
def frame(x, y, w, h, ec=C["frame"], lw=0.8, fc="none", ls="-", z=0, r=1.0):
    O.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", ec=ec, fc=fc, lw=lw, ls=ls, zorder=z))
def arrow(x0, y0, x1, y1, col=C["frame"], lw=0.9):
    O.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, shrinkA=0, shrinkB=0,
                                                         mutation_scale=7), zorder=6)
def tag(xr, y, n):
    """Roadmap tag (v3: removed, 17 Dec 2026; figure numbers no longer drawn)."""
    return
    w, h = 12.6, 4.4; x = xr - w
    O.add_patch(Polygon([[x, y - h / 2], [x + w - 1.6, y - h / 2], [x + w, y], [x + w - 1.6, y + h / 2], [x, y + h / 2]],
                        closed=True, fc="white", ec=C["frame"], lw=0.7, zorder=7))
    T(x + (w - 1.6) / 2, y - 0.1, f"Fig. {n}", bold=True, ha="center", zorder=8)
def panel(x, y, letter, title):
    T(x, y, f"({letter})", bold=True); T(x + 6.2, y, hs.title_case(title) if hasattr(hs, "title_case") else title, bold=True)

# ------------------------------------------------------------------ data
M = pd.read_csv(INP / "AquaFuse_Master_Matched_v3_2023-2025.csv", parse_dates=["date_utc"])
prof = M[M.target == "profile"].copy()
NAME_FIX = {"DrayLand": "Dryland", "Water schedule": "Water Schedule", "AquaSpy": "AquaSpy"}
plots = gpd.read_file(INP / "cav2025_wgs84.geojson"); plots = plots[plots["id"].isin([1, 2, 3])].copy()
plots["treatment"] = plots["layer"].map(NAME_FIX); plots = plots.to_crs(UTM)
cells = gpd.read_file(INP / "AquaFuse_Selected_Product_Cells_WGS84.geojson").to_crs(UTM)
cells["short"] = cells["product"].map(lambda s: "SMAP L4" if s.startswith("SMAP") else s)
PCOL = {"SMAP L4": C["smap"], "ERA5-Land": C["era5"], "GLDAS-Noah": C["gldas"]}
site = plots.union_all().centroid
PS_TIF = INP / "20240830_153442_49_2490_3B_AnalyticMS_SR_8b_clip_file_format.tif"
S2_TIF = DL / "S2B_20TMS_20240830_L2A_10m_plots.tif"
PSD = pd.read_csv(INP / "rq3_ps_plot_day_v1.csv"); S2D = pd.read_csv(INP / "rq3_s2_plot_day_v1.csv")
SEAS = {2023: ("2023-06-09", "2023-09-20"), 2024: ("2024-06-08", "2024-09-20"), 2025: ("2025-06-29", "2025-10-12")}

# ================================================================== (a) data foundation
yA = 228.0
panel(0, yA, "a", "Data Foundation")
X0, GAP = 10.0, 1.6
CW = (W - X0 - 5 * GAP) / 6
FB, FT = 189.0, 224.0                       # column frame bottom / top
cols = [("Products", "77–533 km²", C["smap"]), ("Weather", "Gauge, 4.3 km", C["water"]), ("Sentinel-2", "10 m, 25 Dates", C["s2"]),
        ("PlanetScope", "3 m, 89 Days", C["ps"]), ("Probes", "6 Depths, 15 min", C["probe"]), ("Irrigation Log", "47 Plot-Days", C["water"])]
CX = [X0 + i * (CW + GAP) for i in range(6)]
for i, (nm, sub, col) in enumerate(cols):
    frame(CX[i], FB, CW, FT - FB, ec=col, lw=1.1)
    T(CX[i] + CW / 2, FT - 3.0, nm, bold=True, ha="center")
    T(CX[i] + CW / 2, FT - 7.4, sub, ha="center")
mx, my, mw, mh = 1.3, FB + 1.3, CW - 2.6, FT - FB - 11.6     # miniature box inside a column

# a1 product cells at true relative size
a = blank(axmm(CX[0] + mx, my, mw, mh))
for _, r in cells.sort_values("area_km2" if "area_km2" in cells else "short").iterrows():
    g = r.geometry
    for gg in ([g] if g.geom_type == "Polygon" else list(g.geoms)):
        xs, ys = gg.exterior.xy
        a.plot((np.array(xs) - site.x) / 1000, (np.array(ys) - site.y) / 1000, color=PCOL[r.short], lw=1.3)
    rec("a", "product_cell", product=r.short, area_km2=round(g.area / 1e6, 1), source="AquaFuse_Selected_Product_Cells_WGS84.geojson")
a.plot(0, 0, "o", ms=3.2, mfc=C["site"], mec="white", mew=0.6, zorder=5)
a.set_aspect("equal"); a.autoscale(); a.margins(0.06)

# a2 weather: 2024 daily rain (Kensington) and ETo
a = blank(axmm(CX[1] + mx, my, mw, mh))
d = prof[(prof.treatment == "AquaSpy") & (prof.year == 2024)].sort_values("date_utc")
a.bar(d.date_utc, d.kensington_rain_utc_day_mm, width=1.0, color=C["water"], lw=0)
a.plot(d.date_utc, d.eto_mm * 4, color="k", lw=0.8)          # ETo scaled x4 for visibility (glyph only)
a.set_ylim(0, max(d.kensington_rain_utc_day_mm.max(), (d.eto_mm * 4).max()) * 1.05)
for _, r in d.iterrows(): rec("a", "weather_2024", date=r.date_utc.date(), rain_mm=r.kensington_rain_utc_day_mm, eto_mm=r.eto_mm,
                              note="ETo drawn x4", source="master v3 profile rows, AquaSpy, 2024")
a.axhline(0, color="k", lw=0.5)

# a3 / a4 image chips with plot outlines (same day, 2024-08-30)
def rgb(tif, bands, gamma=0.8):
    with rasterio.open(tif) as s:
        arr = s.read(bands).astype(float); ext = (s.bounds.left, s.bounds.right, s.bounds.bottom, s.bounds.top)
    v = arr[arr > 0]; lo, hi = np.percentile(v, [1, 99.5])
    out = np.clip((np.moveaxis(arr, 0, -1) - lo) / (hi - lo), 0, 1) ** gamma
    return out, ext
pb = plots.total_bounds; cxp, cyp = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
half = 0.5 * max(pb[2] - pb[0], pb[3] - pb[1]) + 22
def chip(i, tif, bands, label):
    a = axmm(CX[i] + mx, my, mw, mh); a.set_xticks([]); a.set_yticks([])
    im, ext = rgb(tif, bands); a.imshow(im, extent=ext, interpolation="nearest")
    for _, r in plots.iterrows():
        xs, ys = r.geometry.exterior.xy; a.plot(xs, ys, color=C["site"], lw=1.1)
    ar = mw / mh; a.set_xlim(cxp - half * ar, cxp + half * ar); a.set_ylim(cyp - half, cyp + half)
    for s in a.spines.values(): s.set_linewidth(0.5)
    rec("a", "image_chip", image=tif.name, bands=str(bands), extent_m=round(2 * half), source=label)
chip(2, S2_TIF, [1, 2, 3], "Sentinel-2 L2A B04/B03/B02, sentinel-cogs, 2024-08-30")
chip(3, PS_TIF, [6, 4, 2], "PlanetScope SR 8-band red/green/blue, 2024-08-30 15:34 UTC")

# a5 probe depth x time (raw AquaSpy channels M01-M06, AquaSpy scale, daily UTC mean), AquaSpy plot 2024
RAW = HERE.parents[1] / "0_data_raw" / "aquaspy_probe_15min_2023-2025.xlsx"   # read only
if not RAW.exists(): RAW = INP / RAW.name
cache = HERE / "inputs" / "probe_2024_aquaspy_daily_M01-M06.csv"
if cache.exists():
    PD = pd.read_csv(cache, index_col=0, parse_dates=True)
else:
    xl = pd.read_excel(RAW, sheet_name="2024 5A Aqua Spy ")
    xl["day"] = pd.to_datetime(xl["Read Timestamp"]).dt.floor("D")
    PD = xl.groupby("day")[[f"M0{k}" for k in range(1, 7)]].mean()
    PD = PD.loc[SEAS[2024][0]:SEAS[2024][1]]; PD.to_csv(cache)
a = axmm(CX[4] + mx, my, mw, mh); a.set_xticks([]); a.set_yticks([])
PZ = (PD - PD.mean()) / PD.std()
a.imshow(PZ.T.values, aspect="auto", cmap="Greys", vmin=-2.2, vmax=2.2, interpolation="nearest", extent=(0, len(PD), 60 + 5, 10 - 5))
for s in a.spines.values(): s.set_linewidth(0.5)
for dday, r in PD.iterrows(): rec("a", "probe_heatmap", date=dday.date(), **{k: round(v, 2) for k, v in r.items()},
                                  units="AquaSpy scale (drawn as per-depth z-score)", source=f"{RAW.name} sheet '2024 5A Aqua Spy', daily UTC mean")

# a6 irrigation log: AquaSpy and Water Schedule, 2024 | 2025 (stems, mm)
a = blank(axmm(CX[5] + mx, my, mw, mh))
off = 0
for y in (2024, 2025):
    t0 = pd.Timestamp(f"{y}-06-01")
    for j, t in enumerate(["AquaSpy", "Water Schedule"]):
        d = prof[(prof.year == y) & (prof.treatment == t) & (prof.irrigation_mm > 0)]
        x = off + (d.date_utc - t0).dt.days + (j * 1.2)
        a.vlines(x, 0, d.irrigation_mm, color=C["water"], lw=0.7)
        a.plot(x, d.irrigation_mm, "o", ms=2.2, mfc=C["water"] if j == 0 else "white", mec=C["water"], mew=0.6)
        for _, r in d.iterrows(): rec("a", "irrigation", year=y, treatment=t, date=r.date_utc.date(), mm=r.irrigation_mm, source="master v3 profile rows")
    a.axvspan(off, off + 136, ymin=0, ymax=0.02, color="k", lw=0)
    off += 146
a.set_xlim(-4, off - 6); a.set_ylim(0, prof.irrigation_mm.max() * 1.18)
rec("a", "irrigation_total", n_plot_days=int((prof.irrigation_mm > 0).sum()), source="master v3 profile rows")

# role matrix
ROLES = {1: ["Evaluated", "Driver", "-", "-", "Reference", "Event Timing"],
         2: ["Evaluated", "Baseline", "-", "-", "Evaluated", "Reference"],
         3: ["Predictor", "Predictor", "Benchmark", "Predictor", "Reference", "Ablation"]}
RH = 4.3
for k in (1, 2, 3):
    yy = FB - 1.2 - k * (RH + 0.6) + 0.6
    T(0.3, yy + RH / 2, "(" + "cde"[k - 1] + ")", bold=True)
    for i, v in enumerate(ROLES[k]):
        fc = {"Reference": "#1A1A1A", "Evaluated": "#C9C9C9"}.get(v, "white")
        ls = (0, (2.0, 1.2)) if v == "Ablation" else "-"
        lw = 1.1 if v == "Predictor" else 0.5
        ec = C["frame"] if v in ("Predictor", "Ablation") else "#8A8A8A"
        if v == "-": ec, fc = "#D0D0D0", "white"
        O.add_patch(Rectangle((CX[i], yy), CW, RH, fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
        T(CX[i] + CW / 2, yy + RH / 2 - 0.05, "" if v == "-" else v, ha="center", col="white" if v == "Reference" else "k", zorder=3)
        rec("a", "role", rq=k, source_col=cols[i][0], role=v)
ROLE_BOTTOM = FB - 1.2 - 3 * (RH + 0.6) + 0.6

# ================================================================== (b) harmonisation
yB = ROLE_BOTTOM - 4.6
for i in range(6): arrow(CX[i] + CW / 2, ROLE_BOTTOM - 0.4, CX[i] + CW / 2, yB + 2.6, col="#7A7A7A", lw=0.7)
panel(0, yB, "b", "Harmonisation")
bt, bb = yB - 4.2, yB - 31.2                # sub-panel title line / bottom
subs = [(0.0, 47.0, "UTC Day"), (51.0, 38.0, "Depth Pairing"), (93.0, 34.0, "Plot Pixels"), (131.0, 59.0, "Anomaly and Split")]
for x, w, t in subs: T(x + 0.3, bt, t, bold=True)

# b1 clock: sampling instants within one UTC day (counts from master v3; PlanetScope times from the 89 scenes)
a = axmm(subs[0][0] + 1.0, bb + 4.0, subs[0][1] - 6.7, bt - bb - 7.0)
rows = [("Probe", 96, C["probe"]), ("ERA5-Land", 24, C["era5"]), ("SMAP L4", 8, C["smap"]), ("GLDAS-Noah", 8, C["gldas"])]
for j, (nm, n, col) in enumerate(rows):
    tt = np.arange(n) * 24 / n + (24 / n) / 2 * (nm != "Probe")
    a.vlines(tt, 4.6 - j - 0.32, 4.6 - j + 0.32, color=col, lw=0.6 if n > 24 else 1.0)
    rec("b", "clock", source=nm, steps_per_day=n, note="Probe 15 min, ERA5 hourly, SMAP/GLDAS 3-hourly (master v3 counts)")
pst = pd.to_datetime(PSD.drop_duplicates("ps_scene_id").ps_acquired_utc)
hrs = pst.dt.hour + pst.dt.minute / 60
a.vlines(hrs, 0.6 - 0.32, 0.6 + 0.32, color=C["ps"], lw=0.8)
for h_ in hrs: rec("b", "clock", source="PlanetScope", utc_hour=round(h_, 2), note="scene acquisition time, rq3_ps_plot_day_v1.csv")
a.set_xlim(0, 24); a.set_ylim(0.0, 5.2); a.set_yticks([]); a.set_xticks([0, 12, 24])
a.set_xlabel("Hour (UTC)", labelpad=1.0)
for s in ("left",): a.spines[s].set_visible(False)
O.annotate("", (subs[0][0] + subs[0][1] - 0.6, bb + 4.0 + (bt - bb - 7) * 0.55), (subs[0][0] + subs[0][1] - 5.0, bb + 4.0 + (bt - bb - 7) * 0.55),
           arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8, mutation_scale=7))

# b2 depth pairing ladder: probe sensors and product layers; overlap weights with 10-60 cm drawn as layer shading
a = axmm(subs[1][0] + 7.5, bb, subs[1][1] - 8.0, bt - bb - 3.0)
LAY = {"SMAP L4": ((0, 5), [(0, 100, 1.0)]), "ERA5-Land": ((0, 7), [(7, 28, 0.36), (28, 100, 0.64)]),
       "GLDAS-Noah": ((0, 10), [(10, 40, 0.6), (40, 100, 0.4)])}
a.axhspan(10, 60, xmin=0, xmax=0.2, color="#EDEDED", lw=0)
a.plot([0.5] * 6, [10, 20, 30, 40, 50, 60], "o", ms=2.6, color="k")
for j, (p, (sh, pr)) in enumerate(LAY.items()):
    x = 1.6 + j * 1.15
    a.add_patch(Rectangle((x, sh[0]), 0.42, sh[1] - sh[0], fc=PCOL[p], ec="none"))
    for (t0, t1, wgt) in pr:
        a.add_patch(Rectangle((x + 0.5, t0), 0.42, t1 - t0, fc=PCOL[p], ec="white", lw=0.4, alpha=0.35 + 0.6 * wgt))
    rec("b", "depth_layer", product=p, shallow_cm=f"{sh[0]}-{sh[1]}", profile=";".join(f"{u}-{v}cm w{w_}" for u, v, w_ in pr))
rec("b", "depth_layer", product="Probe", sensors_cm="10;20;30;40;50;60", targets="10 cm; trapezoidal 10-60 cm")
a.set_xlim(0, 5.2); a.set_ylim(102, 0); a.set_yticks([0, 50, 100]); a.set_xticks([])
a.set_ylabel("Depth (cm)", labelpad=1.0); a.spines["bottom"].set_visible(False)

# b3 plot pixels: PlanetScope 3 m pixels >= 50 % inside each plot (filled), Sentinel-2 10 m grid (lines)
def pixel_cells(tif, geom, frac=0.5, sub=10):
    with rasterio.open(tif) as src: tr, shp = src.transform, src.shape
    fine = rasterio.Affine(tr.a / sub, tr.b, tr.c, tr.d, tr.e / sub, tr.f)
    m = rasterize([(geom, 1)], out_shape=(shp[0] * sub, shp[1] * sub), transform=fine, dtype="uint8")
    f = m.reshape(shp[0], sub, shp[1], sub).mean(axis=(1, 3)); rr, cc = np.where(f >= frac)
    return [(tr.c + c * tr.a, tr.f + (r + 1) * tr.e, tr.a) for r, c in zip(rr, cc)], tr
a = blank(axmm(subs[2][0] + 0.3, bb, subs[2][1] - 0.6, bt - bb - 3.0))
for _, r in plots.iterrows():
    px, _ = pixel_cells(PS_TIF, r.geometry)
    for (x0, y0, res) in px: a.add_patch(Rectangle((x0, y0), res, res, fc=C["ps"], ec="white", lw=0.25, alpha=0.75))
    s2px, s2tr = pixel_cells(S2_TIF, r.geometry)
    for (x0, y0, res) in s2px: a.add_patch(Rectangle((x0, y0), res, res, fc="none", ec=C["s2"], lw=0.9))
    xs, ys = r.geometry.exterior.xy; a.plot(xs, ys, color=C["site"], lw=1.0)
    rec("b", "plot_pixels", treatment=r.treatment, ps_px_ge50=len(px), s2_px_ge50=len(s2px), source=f"{PS_TIF.name}; {S2_TIF.name}")
a.set_aspect("equal"); a.set_xlim(pb[0] - 4, pb[2] + 4); a.set_ylim(pb[1] - 4, pb[3] + 4)

# b4 anomaly and seasonal/event split on a real series (AquaSpy plot, 2024, 10-60 cm)
d = prof[(prof.treatment == "AquaSpy") & (prof.year == 2024)].set_index("date_utc").aquaspy_vwc_m3_m3.asfreq("D")
mean = d.mean(); an = d - mean
sea = an.rolling(15, center=True, min_periods=8).mean(); ev = an - sea
a = blank(axmm(subs[3][0] + 0.3, bb, subs[3][1] - 22.0, bt - bb - 3.0))
k = 1.0 / np.nanmax(np.abs(an))
a.plot(d.index, an * k + 2.6, color="k", lw=0.7); a.axhline(2.6, color="k", lw=0.5, ls=(0, (2, 1.5)))
a.plot(d.index, sea * k + 2.6, color="k", lw=1.6, alpha=0.45)
a.plot(d.index, ev * k * 1.0, color="k", lw=0.7); a.axhline(0, color="k", lw=0.5, ls=(0, (2, 1.5)))
a.set_ylim(-1.3, 3.9)
xr = subs[3][0] + subs[3][1] - 21.0
T(xr, bb + (bt - bb - 3) * (2.6 + 1.3) / 5.2, "Anomaly", va="center"); T(xr, bb + (bt - bb - 3) * (1.3) / 5.2, "Event", va="center")
T(xr, bb + (bt - bb - 3) * (2.6 + 1.3) / 5.2 + 4.2, "15-Day Mean", va="center", col="#6A6A6A")
for t_, v, s_, e_ in zip(d.index, an, sea, ev):
    rec("b", "decomposition", date=t_.date(), anomaly=None if pd.isna(v) else round(v, 4), seasonal_15d=None if pd.isna(s_) else round(s_, 4),
        event=None if pd.isna(e_) else round(e_, 4), source="master v3, AquaSpy 2024 profile; rolling(15, center, min 8)")

# spine: master table = probe days per plot and season, irrigation ticks, image days
ySp = bb - 17.2; hSp = 7.2
T(0.3, ySp + hSp / 2, "Master", bold=True)
sx0, sx1 = 15.0, 150.0; sgap = 3.0
L = {y: (pd.Timestamp(b) - pd.Timestamp(a_)).days + 1 for y, (a_, b) in SEAS.items()}
scale = (sx1 - sx0 - 2 * sgap) / sum(L.values())
xs0 = {}; xc = sx0
for y in (2023, 2024, 2025): xs0[y] = xc; xc += L[y] * scale + sgap
for y in (2023, 2024, 2025):
    t0 = pd.Timestamp(SEAS[y][0])
    T(xs0[y] + L[y] * scale / 2, ySp + hSp + 2.1, str(y), bold=True, ha="center")
    for j, t in enumerate(["Dryland", "AquaSpy", "Water Schedule"]):
        d = prof[(prof.year == y) & (prof.treatment == t)]
        yy = ySp + hSp - (j + 1) * (hSp / 3)
        for dd in d.date_utc:
            O.add_patch(Rectangle((xs0[y] + (dd - t0).days * scale, yy + 0.25), scale, hSp / 3 - 0.5, fc=C["band"], ec="none", zorder=2))
        for dd in d[d.irrigation_mm > 0].date_utc:
            O.plot([xs0[y] + ((dd - t0).days + 0.5) * scale] * 2, [yy + 0.1, yy + hSp / 3 - 0.1], color=C["water"], lw=0.9, zorder=3)
        rec("b", "master_spine", year=y, treatment=t, probe_days=len(d), irrigation_days=int((d.irrigation_mm > 0).sum()), source="master v3 profile rows")
    for dd in pd.to_datetime(PSD[PSD.season == y].date_utc.unique()):
        O.plot([xs0[y] + ((dd - t0).days + 0.5) * scale] * 2, [ySp - 1.7, ySp - 0.3], color=C["ps"], lw=0.8, zorder=3)
    for dd in pd.to_datetime(S2D[S2D.season == y].date_utc.unique()):
        O.plot([xs0[y] + ((dd - t0).days + 0.5) * scale] * 2, [ySp - 3.4, ySp - 2.0], color=C["s2"], lw=0.8, zorder=3)
npd = int(prof.groupby(["year", "treatment"]).date_utc.nunique().sum())
T(sx1 + 3.0, ySp + hSp / 2 + 0.2, f"{npd} Plot-Days\n× 2 Depths", bold=False, va="center", linespacing=1.1)
rec("b", "master_total", plot_days=npd, rows=len(M), ps_days=PSD.date_utc.nunique(), s2_days=S2D.date_utc.nunique(), source="master v3; RQ3 image tables")
tag(W, ySp + hSp / 2, 3)

# ================================================================== (c-e) RQ lanes
yLt = ySp - 9.0                             # lane top
yLb = 34.0                                  # lane bottom
LANES = [(0.0, 59.0, "c", "Agreement"), (62.0, 50.0, "d", "Dry-Alarm Timing"), (115.0, 75.0, "e", "Field-Scale Prediction")]
for (x, w, l, t) in LANES:
    frame(x, yLb, w, yLt - yLb, lw=0.9)
    O.add_patch(Rectangle((x + 0.45, yLt - 6.4), w - 0.9, 5.95, fc=C["head"], ec="none", zorder=1))
    panel(x + 1.2, yLt - 3.3, l, t)
    arrow(x + w / 2, ySp - 4.0, x + w / 2, yLt + 0.1, lw=1.0)
inner_top = yLt - 7.6

def lane_axes(x, y, w, h): return blank(axmm(x, y, w, h))
tt = np.linspace(0, 1, 200)
def sig(seed=0):
    rng = np.random.default_rng(seed)
    base = 0.6 * np.cos(2.2 * np.pi * tt) + 0.25 * tt
    ev_ = np.zeros_like(tt)
    for c0 in rng.uniform(0.05, 0.95, 6): ev_ += 0.55 * np.exp(-(tt - c0) / 0.035) * (tt >= c0)
    return base + ev_
def srec(panel_, item): rec(panel_, item, note="schematic glyph (fixed synthetic curve), no data or results")

# ---- RQ1
x, w = LANES[0][0] + 1.6, LANES[0][1] - 3.2
yy = inner_top
T(x, yy - 2.0, "Three Views", bold=True); tag(x + w, yy - 2.0, 4)
s1, s2_ = sig(1), sig(1) * 0.7 + 0.5
for j, lab in enumerate(["Value", "Change", "Anomaly"]):
    a = lane_axes(x + j * (w / 3), yy - 15.6, w / 3 - 1.4, 9.6)
    if j == 0: a.plot(tt, s1, color="k", lw=0.8); a.plot(tt, s2_ + 0.6, color=C["smap"], lw=0.9)
    if j == 1:
        a.bar(tt[::8], np.diff(s1, prepend=s1[0])[::8] * 8, width=0.03, color="k"); a.bar(tt[::8] + 0.015, np.diff(s2_, prepend=s2_[0])[::8] * 8, width=0.03, color=C["smap"])
    if j == 2: a.plot(tt, s1 - s1.mean(), color="k", lw=0.8); a.plot(tt, s2_ - s2_.mean(), color=C["smap"], lw=0.9); a.axhline(0, color="k", lw=0.4, ls=(0, (2, 1.5)))
    T(x + j * (w / 3) + (w / 3 - 1.4) / 2, yy - 18.0, lab, ha="center")
srec("c", "three_views")
yy -= 21.0
T(x, yy - 2.0, "Seasonal vs Event", bold=True); tag(x + w, yy - 2.0, 5)
a = lane_axes(x, yy - 13.5, w, 9.5)
s = sig(2); se = pd.Series(s).rolling(30, center=True, min_periods=15).mean().values
a.plot(tt, s + 1.6, color="k", lw=0.7); a.plot(tt, se + 1.6, color="k", lw=1.8, alpha=0.45); a.plot(tt, s - se - 0.6, color="k", lw=0.7)
srec("c", "seasonal_event")
yy -= 15.5
half_w = w / 2 - 0.8
T(x, yy - 2.0, "Events", bold=True); tag(x + half_w, yy - 2.0, 6)
T(x + w / 2 + 0.8, yy - 2.0, "Irrigation", bold=True); tag(x + w, yy - 7.2, 7)
a = lane_axes(x, yy - 16.5, half_w, 12.0)
t2 = np.linspace(0, 1, 120); step = np.where(t2 < 0.3, 0.2, 1.0 * np.exp(-(t2 - 0.3) / 0.25) + 0.2)
a.bar([0.27], [0.9], width=0.06, color=C["water"], bottom=1.35); a.plot(t2, step, color="k", lw=0.9)
a.annotate("", (0.36, 1.2), (0.36, 0.22), arrowprops=dict(arrowstyle="<->", lw=0.6)); a.set_ylim(0, 2.3); a.set_xlim(0, 1)
a = lane_axes(x + w / 2 + 0.8, yy - 16.5, half_w - 13.5, 12.0)
a.plot(t2, np.where(t2 < 0.5, 0.5 - 0.3 * t2, 1.15 - 0.3 * t2), color="k", lw=0.9)
a.plot(t2, 0.95 - 0.2 * t2, color=C["era5"], lw=0.9)
a.vlines([0.5], 1.35, 1.95, color=C["water"], lw=1.6); a.set_ylim(0, 2.3); a.set_xlim(0, 1)
srec("c", "events_irrigation")
yy -= 18.5
T(x, yy - 2.0, "Rainfed vs Irrigated", bold=True)
a = lane_axes(x, yLb + 1.2, w, yy - 4.2 - yLb - 1.2)
a.add_patch(Rectangle((0.02, 0.06), 0.96, 0.88, fc="none", ec=C["smap"], lw=1.2))
for j, (lab, hatch) in enumerate([("D", None), ("A", "////"), ("W", "////")]):
    a.add_patch(Rectangle((0.2 + j * 0.24, 0.24), 0.14, 0.52, fc="white", ec=C["site"], lw=1.0, hatch=hatch))
    a.text(0.27 + j * 0.24, 0.5, lab, ha="center", va="center", fontweight="bold", bbox=dict(fc="white", ec="none", pad=0.4))
a.annotate("", (0.42, 0.84), (0.32, 0.84), arrowprops=dict(arrowstyle="<->", lw=0.7))
a.set_xlim(0, 1); a.set_ylim(0, 1)
srec("c", "regime_contrast")

# ---- RQ2
x, w = LANES[1][0] + 1.6, LANES[1][1] - 3.2
yy = inner_top
T(x, yy - 2.0, "Dry Alarm", bold=True)
a = axmm(x + 1.0, yy - 20.5, w - 3.0, 15.0)
dd_ = np.arange(-7, 1); v = np.array([0.80, 0.70, 0.62, 0.50, 0.42, 0.33, 0.22, 0.60])
a.axhspan(0, 0.3, color="#E3E3E3", lw=0); a.plot(dd_, v, "-", color="k", lw=0.9)
a.plot(dd_[:-1], v[:-1], "o", ms=2.2, color="k"); a.plot([-1], [v[-2]], "v", ms=5.5, color="k", zorder=5)
a.vlines([0], 0, 1.0, color=C["water"], lw=1.6); a.set_xlim(-8.4, 0.6); a.set_ylim(0, 1.0)
a.set_xticks([-7, -1, 0]); a.set_xticklabels(["Day \u22127", "\u22121", "0"]); a.set_yticks([]); a.spines["left"].set_visible(False)
a.text(-7.3, 0.15, "30th Percentile", va="center", color="#555555")
srec("d", "event_aligned_alarm")
tag(x + w, yy - 2.0, 8)
yy -= 28.5
T(x, yy - 2.0, "Signals Tested", bold=True)
ROWS = [("Products", [C["smap"], C["era5"], C["gldas"]], "-"), ("Probe", [C["probe"]], "-"), ("Water Balance", [C["water"]], "-"),
        ("Bucket", [C["water"]], (0, (2.2, 1.2))), ("Chance", ["#8A8A8A"], (0, (0.8, 1.2)))]
for j, (lab, cl, ls) in enumerate(ROWS):
    y_ = yy - 6.2 - j * 4.3
    for q, c_ in enumerate(cl): O.plot([x + 0.6, x + 7.6], [y_ + (q - (len(cl) - 1) / 2) * 0.9] * 2, color=c_, lw=1.2, ls=ls)
    T(x + 9.4, y_, lab)
srec("d", "signals_tested")
yy -= 26.0
T(x, yy - 2.0, "Threshold Sensitivity", bold=True)
a = axmm(x + 1.0, yLb + 5.4, w - 3.0, yy - 4.6 - yLb - 5.4)
g = np.linspace(0, 60, 200); a.fill_between(g, 0, g / 60, color="#E3E3E3", lw=0); a.plot(g, g / 60, color="k", lw=0.9)
for q in (20, 30, 40): a.vlines([q], 0, q / 60, color="k", lw=1.4 if q == 30 else 0.7)
a.set_xlim(0, 60); a.set_ylim(0, 1.0); a.set_xticks([20, 30, 40]); a.set_yticks([]); a.spines["left"].set_visible(False)
a.tick_params(axis="x", pad=1.0)
srec("d", "percentile_sensitivity")

# ---- RQ3: 2 x 3 grid, ordered by figure number
x, w = LANES[2][0] + 1.6, LANES[2][1] - 3.2
cw3 = w / 2 - 1.0
hs3 = [(inner_top, 24.0), (inner_top - 25.5, 22.5), (inner_top - 49.5, inner_top - 49.5 - yLb - 0.8)]
def cell(r, c, title, n):
    x_ = x + c * (cw3 + 2.0); y_top, h_ = hs3[r]
    T(x_, y_top - 2.0, title, bold=True); tag(x_ + cw3, y_top - 2.0, n)
    return x_, y_top - h_, cw3, h_ - 4.6
# e1 image record: PS and S2 days (real), the pairs within +/-1 day joined
x_, y_, w_, h_ = cell(0, 0, "Image Record", 9)
a = lane_axes(x_, y_, w_, h_ - 1.0)
for k_, yv in enumerate((2023, 2024, 2025)):
    t0 = pd.Timestamp(SEAS[yv][0]); L_ = L[yv]; y0 = 2 - k_
    psd = pd.to_datetime(PSD[PSD.season == yv].date_utc.unique()); s2d = pd.to_datetime(S2D[S2D.season == yv].date_utc.unique())
    a.vlines([(dd - t0).days / L_ for dd in psd], y0 + 0.05, y0 + 0.42, color=C["ps"], lw=0.8)
    a.vlines([(dd - t0).days / L_ for dd in s2d], y0 - 0.42, y0 - 0.05, color=C["s2"], lw=1.0)
    for dd in s2d:
        if any(abs((p - dd).days) <= 1 for p in psd): a.plot([(dd - t0).days / L_] * 2, [y0 - 0.05, y0 + 0.05], color="k", lw=1.6)
a.set_xlim(-0.02, 1.02); a.set_ylim(-0.55, 2.55)
rec("e", "image_record", ps_days=int(PSD.date_utc.nunique()), s2_days=int(S2D.date_utc.nunique()), source="rq3_ps_plot_day_v1.csv; rq3_s2_plot_day_v1.csv")
# e2 model ladder: nested feature blocks (colour = source)
x_, y_, w_, h_ = cell(0, 1, "Model Ladder", 10)
LAD = [("M0", ["#BDBDBD"], "-"), ("M1", ["#BDBDBD", C["smap"], C["era5"], C["gldas"], C["water"]], "-"),
       ("M2", ["#BDBDBD", C["smap"], C["era5"], C["gldas"], C["water"], C["ps"]], "-"),
       ("M3", ["#BDBDBD", C["smap"], C["era5"], C["gldas"], C["water"], C["ps"], C["s2"]], "-"),
       ("Abl.", ["#BDBDBD", C["smap"], C["era5"], C["gldas"], C["water"], "IRR"], (0, (2.0, 1.2)))]
rh = (h_ - 0.4) / len(LAD)
for j, (lab, segs, ls) in enumerate(LAD):
    yb_ = y_ + h_ - (j + 1) * rh + 0.45
    T(x_ + 0.2, yb_ + (rh - 0.9) / 2, lab)
    sw_ = (w_ - 8.2) / 7
    for q, c_ in enumerate(segs):
        if c_ == "IRR":
            O.add_patch(Rectangle((x_ + 8.0 + q * sw_, yb_), sw_, rh - 0.9, fc="white", ec=C["water"], lw=0.9, ls=ls, hatch="////", zorder=3))
        else:
            O.add_patch(Rectangle((x_ + 8.0 + q * sw_, yb_), sw_, rh - 0.9, fc=c_, ec="white", lw=0.4, zorder=3))
    rec("e", "model_ladder", model=lab, blocks=len(segs), note="M0 season; M1 + products + rain/ETo; M2 + PlanetScope; M3 + S2 SWIR; ablation + irrigation record")
# e3 year hold-out (LOYO): rows = folds, columns = seasons; test black, train grey; fitting on train only
x_, y_, w_, h_ = cell(1, 0, "Validation", 11)
a = lane_axes(x_, y_, w_, h_)
for f_ in range(3):
    for c_ in range(3):
        a.add_patch(Rectangle((c_ * 1.0 + 0.04, 2 - f_ + 0.08), 0.92, 0.84, fc="#1A1A1A" if c_ == f_ else C["train"], ec="none"))
        a.text(c_ + 0.5, 2 - f_ + 0.5, str(2023 + c_), ha="center", va="center", color="white" if c_ == f_ else "k")
a.set_xlim(0, 3); a.set_ylim(0, 3)
rec("e", "loyo", folds=3, note="test season black, training seasons grey; scaler and ridge alpha fitted on training seasons")
# e4 OPTRAM trapezoid (schematic): wet and dry edges in NDVI-STR space
x_, y_, w_, h_ = cell(1, 1, "OPTRAM", 12)
a = axmm(x_ + 4.6, y_ + 4.6, w_ - 5.2, h_ - 5.0); a.set_xticks([]); a.set_yticks([])
nd = np.linspace(0, 1, 50); a.plot(nd, 0.9 * np.exp(0.6 * nd), color="k", lw=0.9); a.plot(nd, 0.15 * np.exp(0.9 * nd), color="k", lw=0.9, ls=(0, (2, 1.2)))
a.fill_between(nd, 0.15 * np.exp(0.9 * nd), 0.9 * np.exp(0.6 * nd), color=C["s2"], alpha=0.18, lw=0)
a.set_xlim(0, 1); a.set_ylim(0, 1.75); a.set_xlabel("NDVI", labelpad=0.8); a.set_ylabel("STR", labelpad=0.8)
srec("e", "optram")
# e5 drivers: permutation of one feature block
x_, y_, w_, h_ = cell(2, 0, "Drivers", 13)
a = lane_axes(x_, y_ + 0.4, w_, h_ - 0.4)
blocks = ["#BDBDBD", C["smap"], C["era5"], C["gldas"], C["water"], C["ps"]]
rng = np.random.default_rng(3); n_r = 6
for q, c_ in enumerate(blocks):
    for r_ in range(n_r):
        sh_ = 0.0 if q != 5 else 0.0
        a.add_patch(Rectangle((q + 0.08, r_ + 0.1), 0.84, 0.8, fc=c_, ec="none", alpha=1.0 if q != 5 else 0.35 + 0.65 * ((rng.permutation(n_r)[r_]) / (n_r - 1))))
a.annotate("", (5.5, -0.15), (5.5, n_r + 0.15), arrowprops=dict(arrowstyle="<->", lw=0.7, connectionstyle="arc3,rad=0.6"))
a.set_xlim(0, 6.9); a.set_ylim(-0.3, n_r + 0.3)
srec("e", "permutation_importance")
# e6 canopy diagnostics: three plots ranked by NDVI; irrigated-minus-Dryland NDVI vs moisture difference
x_, y_, w_, h_ = cell(2, 1, "Canopy", 14)
a = axmm(x_ + 4.0, y_ + 4.2, w_ - 4.6, h_ - 4.6); a.set_xticks([]); a.set_yticks([])
a.axhline(0, color="k", lw=0.5); a.axvline(0, color="k", lw=0.5)
u = np.linspace(-1, 1, 10); a.plot(u, 0.8 * u, color="k", lw=0.9); a.plot(u, -0.8 * u, color="k", lw=0.9, ls=(0, (2, 1.2)))
a.set_xlim(-1, 1); a.set_ylim(-1, 1); [s.set_visible(False) for s in a.spines.values()]
a.set_xlabel("ΔNDVI", labelpad=0.8); a.set_ylabel("Δθ", labelpad=0.8)
srec("e", "canopy_sign")

# ================================================================== (f) safeguards
yF = yLb - 4.4
panel(0, yF, "f", "Safeguards")
SG = [("Block\nBootstrap", (1, 2)), ("Cluster\nBootstrap", (3,)), ("Year\nHold-Out", (3,)), ("Season\nAnomaly", (1, 3)),
      ("Clock\nTest", (1, 2, 3)), ("Sensitivity\nTests", (1, 2)), ("Exclusions", (1, 2, 3)), ("Forest\nCheck", (3,))]
sw = W / len(SG); fb, ft = 11.0, yF - 2.8
for i, (lab, pins) in enumerate(SG):
    x_ = i * sw
    frame(x_ + 0.5, fb, sw - 1.0, ft - fb, ec="#8A8A8A", lw=0.6)
    T(x_ + sw / 2, ft - 4.6, lab, ha="center", va="center", linespacing=1.0)
    for k in range(3):
        on = (k + 1) in pins; px_ = x_ + sw / 2 - 6.3 + k * 4.3
        O.add_patch(Rectangle((px_, fb + 1.0), 3.9, 3.9, fc="#1A1A1A" if on else "white", ec="#1A1A1A", lw=0.6, zorder=3))
        T(px_ + 1.95, fb + 2.9, "cde"[k], ha="center", col="white" if on else "k", zorder=4)
    rec("f", "safeguard", name=lab.replace("\n", " "), rqs=";".join(map(str, pins)))

# legend: source colours (one colour = one source across Figs 1-14)
LEG = [("SMAP L4", C["smap"]), ("ERA5-Land", C["era5"]), ("GLDAS-Noah", C["gldas"]), ("Sentinel-2", C["s2"]),
       ("PlanetScope", C["ps"]), ("Probe", C["probe"]), ("Water Input", C["water"]), ("Plots", C["site"])]
xl = 0.5; yl_ = 3.4   # v2: about 6 mm clear above the legend
for lab, c_ in LEG:
    O.plot([xl, xl + 5.0], [yl_, yl_], color=c_, lw=2.0, solid_capstyle="butt")
    t_ = T(xl + 6.2, yl_, lab)
    fig.canvas.draw(); bbx = t_.get_window_extent(); wmm = bbx.width / fig.dpi * 25.4
    xl += 6.2 + wmm + 2.6
rec("legend", "width_mm", value=round(xl, 1))

# ------------------------------------------------------------------ save
pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.pdf"); fig.savefig(HERE / f"{NAME}.svg")
fig.savefig(HERE / f"{NAME}.png", dpi=600)
Image.open(HERE / f"{NAME}.png").save(HERE / f"{NAME}.tif", compression="tiff_lzw", dpi=(600, 600))
print("saved", NAME, "legend width", round(xl, 1))
