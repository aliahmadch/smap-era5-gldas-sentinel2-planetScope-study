"""AquaFuse Fig. 1 - study area as a space-depth-time support frame (make_fig1_v2.py).

Purpose : (a) locator, (b) Prince Edward Island, (c) the GLDAS-Noah, ERA5-Land and SMAP L4 cells that contain the probes
          and the Kensington rain station, (d) the three treatment plots on sub-metre imagery with the Sentinel-2 10 m grid
          and the PlanetScope 3 m pixels used in RQ3; (e) a log-area ruler placing every horizontal support and each map
          panel; (f) a to-scale depth column with probe sensors and product layers. (e) turns into (f) at the probe.
          Concept of 12 Dec 2026.
Inputs  : inputs/cav2025_wgs84.geojson (plots, ids 1-3), inputs/probe_sites.md (probe coordinates),
          inputs/AquaFuse_Selected_Product_Cells_WGS84.geojson, inputs/*_SR_8b_clip_file_format.tif (PlanetScope grid),
          inputs/S2A_20TMS_20230413_0_L2A_10m.tif (Sentinel-2 grid), inputs/kensington_station.csv,
          downloads/ (fetch_fig1_data_v1.py: Sentinel-2 2024-08-30, Natural Earth, Esri World Imagery).
Outputs : Fig1_study_area_v1.{pdf,png,tif}, _plotted_values.csv, _caption.txt
          (g) the data record of each source over the three seasons, with its sampling interval (time support);
          (h) seasonal water input per plot (rain, logged irrigation) against reference evapotranspiration.
          Extra inputs for (g)/(h): inputs/AquaFuse_Master_Matched_v3_2023-2025.csv (master v3), inputs/rq3_ps_plot_day_v1.csv,
          inputs/rq3_s2_plot_day_v1.csv (the image days used by the RQ3 models).
Version : v2, 2026-12-12. v1 + panels (g), (h) ; more space above and
          below the ruler title. Panels (a)-(f) otherwise unchanged.
Style   : Research Brain templates/house_style.py + map_helpers.py (TNR 10 pt, mm layout, 600 dpi).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import Point, box
from pyproj import Transformer, Geod
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon as MplPolygon, ConnectionPatch
from matplotlib.lines import Line2D
from matplotlib.collections import PatchCollection, LineCollection

HERE = Path(__file__).resolve().parent                        
INP, DL, OUT = HERE / "inputs", HERE / "downloads", HERE        # figure files sit next to this script (FIG-WF-003)
BRAIN = HERE.parents[2] / "Research Brain" / "templates"      # optional shared style folder; inputs/ already holds the copies
sys.path[:0] = [str(INP), str(BRAIN)]                         # house_style / map_helpers: local copy first, else the Brain
import house_style as hs          # noqa: E402
import map_helpers as mh          # noqa: E402

for f in list((INP / "fonts").glob("*.ttf")) + list((BRAIN / "fonts").glob("*.ttf")):
    matplotlib.font_manager.fontManager.addfont(str(f))
hs.standard()
VERSION = "v2"
STEM = f"Fig1_study_area_{VERSION}"
UTM = "EPSG:32620"
LCC = "+proj=lcc +lat_1=44 +lat_2=49 +lat_0=46 +lon_0=-65 +datum=WGS84 +units=m +no_defs"
to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
to_ll = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
to_lcc = Transformer.from_crs("EPSG:4326", LCC, always_xy=True)
utm_to_lcc = Transformer.from_crs(UTM, LCC, always_xy=True)
GEOD = Geod(ellps="WGS84")
rec = mh.rec

# ------------------------------------------------------------------ colours: one meaning each, kept for the whole paper
SITE = hs.SITE_RED                                                    # plots / study site
COL = {"SMAP L4": "#56B4E9", "ERA5-Land": "#E69F00", "GLDAS-Noah": "#CC79A7"}   # Okabe-Ito
S2C, PSC = "#6E6E6E", "#009E73"                                       # Sentinel-2 grey, PlanetScope bluish green

# ------------------------------------------------------------------ data
PROBES = {}
for m in re.finditer(r"^\|\s*([A-Za-z ]+?)\s*\|\s*([\d.]+)\s*\|\s*(-?[\d.]+)\s*\|", (INP / "probe_sites.md").read_text(), re.M):
    PROBES[m.group(1)] = (float(m.group(2)), float(m.group(3)))         # name -> (lat, lon)
NAME_FIX = {"DrayLand": "Dryland", "Water schedule": "Water Schedule", "AquaSpy": "AquaSpy"}
plots = gpd.read_file(INP / "cav2025_wgs84.geojson")
plots = plots[plots["id"].isin([1, 2, 3])].copy()
plots["treatment"] = plots["layer"].map(NAME_FIX)
plots = plots.to_crs(UTM)
cells_ll = gpd.read_file(INP / "AquaFuse_Selected_Product_Cells_WGS84.geojson")
cells_ll["short"] = cells_ll["product"].map(lambda s: "SMAP L4" if s.startswith("SMAP") else s)
cells = cells_ll.to_crs(UTM)
st = pd.read_csv(INP / "kensington_station.csv").iloc[0]
st_xy = to_utm.transform(st.longitude, st.latitude)
site_ll = (np.mean([v[1] for v in PROBES.values()]), np.mean([v[0] for v in PROBES.values()]))
site_xy = to_utm.transform(*site_ll)
_, _, st_dist = GEOD.inv(site_ll[0], site_ll[1], st.longitude, st.latitude)
rec("rain_station", st.station_name, lat=st.latitude, lon=st.longitude, utm_e=round(st_xy[0], 1), utm_n=round(st_xy[1], 1),
    station_id=st.station_id, dist_to_probe_centroid_km=round(st_dist / 1000, 2), source=st.source_1)
rec("site_marker", "probe centroid", lat=round(site_ll[1], 6), lon=round(site_ll[0], 6), utm_e=round(site_xy[0], 1),
    utm_n=round(site_xy[1], 1), source="mean of probe_sites probe coordinates")
for name, (lat, lon) in PROBES.items():
    x, y = to_utm.transform(lon, lat)
    rec("probe", name, lat=lat, lon=lon, utm_e=round(x, 2), utm_n=round(y, 2), source="probe_sites.md")
for _, r in plots.iterrows():
    rec("plot", r.treatment, polygon_id=int(r.id), area_m2=round(r.geometry.area, 1), source="cav2025_wgs84.geojson")
for _, r in cells.iterrows():
    rec("product_cell", r.short, area_m2=round(float(r.area_km2) * 1e6), area_km2=round(float(r.area_km2), 1),
        contains_all_probes=all(cells_ll.loc[_].geometry.contains(Point(v[1], v[0])) for v in PROBES.values()),
        contains_station=bool(r.geometry.contains(Point(*st_xy))), source="AquaFuse_Selected_Product_Cells_WGS84.geojson")

# pixel grids
S2_TIF = INP / "S2A_20TMS_20230413_0_L2A_10m.tif"
PS_TIF = sorted(INP.glob("*SR_8b_clip_file_format.tif"))[0]


def pixel_cells(tif, geom, frac=0.5, sub=10):
    """Pixels of the image grid with >= frac of their area inside geom; returns list of (x0, y0, res)."""
    with rasterio.open(tif) as src:
        tr, shp = src.transform, src.shape
    fine = rasterio.Affine(tr.a / sub, tr.b, tr.c, tr.d, tr.e / sub, tr.f)
    m = rasterize([(geom, 1)], out_shape=(shp[0] * sub, shp[1] * sub), transform=fine, dtype="uint8")
    f = m.reshape(shp[0], sub, shp[1], sub).mean(axis=(1, 3))
    rr, cc = np.where(f >= frac)
    return [(tr.c + c * tr.a, tr.f + (r + 1) * tr.e, tr.a) for r, c in zip(rr, cc)]


PS_PIX = {}
for _, r in plots.iterrows():
    PS_PIX[r.treatment] = pixel_cells(PS_TIF, r.geometry)
    rec("pixel_count", r.treatment, ps_3m_px_ge50=len(PS_PIX[r.treatment]),
        s2_10m_px_ge50=len(pixel_cells(S2_TIF, r.geometry)), source=f"{PS_TIF.name}; {S2_TIF.name}")
with rasterio.open(PS_TIF) as src:
    PS_RES = abs(src.transform.a)
with rasterio.open(S2_TIF) as src:
    S2_RES, S2_X0, S2_Y0 = abs(src.transform.a), src.transform.c, src.transform.f

# depth supports (cm). Product layers as paired in the master table
SENSORS_CM = [10, 20, 30, 40, 50, 60]
LAYERS = {  # product: (shallow-paired layer, [profile-paired layers])
    "SMAP L4": ((0, 5), [(0, 100)]),
    "ERA5-Land": ((0, 7), [(7, 28), (28, 100)]),
    "GLDAS-Noah": ((0, 10), [(10, 40), (40, 100)]),
}
for p, (sh, prof) in LAYERS.items():
    rec("depth_layer", p, shallow_cm=f"{sh[0]}-{sh[1]}", profile_cm=";".join(f"{a}-{b}" for a, b in prof))
rec("depth_layer", "probe", sensors_cm=";".join(map(str, SENSORS_CM)), profile_target_cm="10-60", shallow_target_cm="10")

# ------------------------------------------------------------------ helpers
def draw_geom(ax, geom, color, lw=1.4, halo="black", hlw=2.8, z=10, ls="-"):
    for g in ([geom] if geom.geom_type == "Polygon" else list(geom.geoms)):
        x, y = g.exterior.xy
        ax.plot(x, y, color=halo, lw=hlw, solid_joinstyle="miter", zorder=z, alpha=0.85)
        ax.plot(x, y, color=color, lw=lw, ls=ls, solid_joinstyle="miter", zorder=z + 0.1)


def tone(rgb, desat=0.25, wash=0.12):
    grey = rgb.mean(axis=2, keepdims=True)
    rgb = (1 - desat) * rgb + desat * grey
    return (1 - wash) * rgb + wash


def box_letter(ax, x, y, l, ha="center", va="bottom"):
    ax.text(x, y, f"({l})", ha=ha, va=va, fontweight="bold", zorder=30, clip_on=True,
            bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.2", fc="white", ec="none", alpha=0.95))


def area_of(ax):
    xl, yl = ax.get_xlim(), ax.get_ylim()
    return abs(xl[1] - xl[0]) * abs(yl[1] - yl[0])


# ------------------------------------------------------------------ layout (mm from lower left)
OFF = 55.0                      # height of the new bottom block (g, h and their key), mm
SP = 1.5                        # extra space above and below the ruler title
W, H = 190, 168 + OFF + 2 * SP
fig = hs.figure_mm(W, H)
U = OFF + 2 * SP                # everything of v1 above the ruler title moves up by U
A = fig.add_axes(hs.rect_mm(fig, 0.5, 106 + U, 42, 61), label="a")
B = fig.add_axes(hs.rect_mm(fig, 51, 106 + U, 89, 61), label="b")
C = fig.add_axes(hs.rect_mm(fig, 5, 45 + U, 63, 54), label="c")
D = fig.add_axes(hs.rect_mm(fig, 77, 45 + U, 63, 54), label="d")
E = fig.add_axes(hs.rect_mm(fig, 6, 17.5 + U, 134, 14), label="e")
F = fig.add_axes(hs.rect_mm(fig, 156, 45 + U, 32, 122), label="f")
G = fig.add_axes(hs.rect_mm(fig, 27, 14, 94, 36), label="g")
HH = fig.add_axes(hs.rect_mm(fig, 152, 14, 37, 36), label="h")

# ------------------------------------------------------------------ (a) locator
adm = gpd.read_file(DL / "ne/ne_50m_admin_1_states_provinces.geojson")
adm = adm[adm["admin"].isin(["Canada", "United States of America"])].to_crs(LCC)
A.set_facecolor("#EEF1F4")
adm.plot(ax=A, color="#D3D3D3", edgecolor="white", linewidth=0.5, zorder=2)
adm[adm["name"] == "Prince Edward Island"].plot(ax=A, color=SITE, edgecolor=SITE, linewidth=0.3, zorder=3)
cxm, cym = to_lcc.transform(-64.6, 46.2)
hA = 860000; wA = 42 / 61 * hA
A.set_xlim(cxm - wA / 2, cxm + wA / 2); A.set_ylim(cym - hA / 2, cym + hA / 2)
A.set_xticks([]); A.set_yticks([]); A.set_xlabel(""); A.set_ylabel("")
for s in A.spines.values():
    s.set_visible(True); s.set_linewidth(0.6)
rec("panel_extent", "a", crs="LCC 44/49 N, 65 W", area_m2=round(area_of(A)))

# ------------------------------------------------------------------ (b) Prince Edward Island
mh.show_raster(B, DL / "s2/S2_20240830_PEI_80m.tif", DL / "s2/S2_20240830_PEI_80m_SCL.tif")
bh = 128000; bw = bh * 89 / 61; bxc, byc = 478000, 5149000
B.set_xlim(bxc - bw / 2, bxc + bw / 2); B.set_ylim(byc - bh / 2, byc + bh / 2)
mh.graticule(B, [-64.0, -63.0, -62.0], [46.0, 46.5, 47.0], 1)
rec("panel_extent", "b", crs=UTM, area_m2=round(area_of(B)), basemap="Sentinel-2 L2A B04/B03/B02 2024-08-30, 80 m")
bxl, byl = B.get_xlim(), B.get_ylim()
A.add_patch(MplPolygon([utm_to_lcc.transform(x, y) for x, y in [(bxl[0], byl[0]), (bxl[1], byl[0]), (bxl[1], byl[1]), (bxl[0], byl[1])]],
                       closed=True, fc="none", ec="black", lw=0.9, zorder=5))

# ------------------------------------------------------------------ (c) product cells
cb = cells.total_bounds
pad = 1800
chh = cb[3] - cb[1] + 2 * pad; cww = chh * 63 / 54
cxc, cyc = (cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2
cxc = min(cxc, 470000 - cww / 2 - 100)            # keep inside the downloaded Sentinel-2 window
mh.show_raster(C, DL / "s2/S2_20240830_cellzoom_20m.tif", DL / "s2/S2_20240830_cellzoom_20m_SCL.tif")
C.set_xlim(cxc - cww / 2, cxc + cww / 2); C.set_ylim(cyc - chh / 2, cyc + chh / 2)
mh.graticule(C, [-63.8, -63.7, -63.6, -63.5, -63.4], [46.3, 46.4, 46.5], 1)
rec("panel_extent", "c", crs=UTM, area_m2=round(area_of(C)), pad_m=pad, basemap="Sentinel-2 L2A B04/B03/B02 2024-08-30, 20 m")
for _, r in cells.sort_values("area_km2", ascending=False).iterrows():
    draw_geom(C, r.geometry, COL[r.short], lw=1.5, hlw=2.8, z=10)
# direct labels on the cells (inside, near the top edge of each)
lab_pos = {"GLDAS-Noah": ("right", 0.975, 0.27), "ERA5-Land": ("left", 0.03, 0.04), "SMAP L4": ("left", 0.04, 0.965)}
for _, r in cells.iterrows():
    x0, y0, x1, y1 = r.geometry.bounds
    ha, fx, fy = lab_pos[r.short]
    mh.halo_text(C, x0 + fx * (x1 - x0), y0 + fy * (y1 - y0), r.short, color=COL[r.short], halo="black", lw=2.2,
                 ha=ha, va="top" if fy > 0.5 else "bottom")
mk = 900
C.add_patch(Rectangle((site_xy[0] - mk / 2, site_xy[1] - mk / 2), mk, mk, fc="none", ec="white", lw=2.4, zorder=14))
C.add_patch(Rectangle((site_xy[0] - mk / 2, site_xy[1] - mk / 2), mk, mk, fc="none", ec=SITE, lw=1.3, zorder=15))
box_letter(C, site_xy[0], site_xy[1] + mk / 2 + 350, "d", ha="center", va="bottom")
C.plot(*st_xy, marker="^", ms=7, mfc="white", mec="black", mew=0.9, zorder=16, ls="none")
mh.halo_text(C, st_xy[0] + 700, st_xy[1] + 250, "Kensington", color="white", halo="black", lw=1.8, ha="left", va="bottom")
# site and (c) box on (b)
B.plot(*site_xy, marker="o", ms=6, mfc=SITE, mec="white", mew=1.0, zorder=15, ls="none")
cxl, cyl = C.get_xlim(), C.get_ylim()
B.add_patch(Rectangle((cxl[0], cyl[0]), cxl[1] - cxl[0], cyl[1] - cyl[0], fc="none", ec="white", lw=1.0, zorder=14))
box_letter(B, cxl[0] - 1200, cyl[1], "c", ha="right", va="center")

# ------------------------------------------------------------------ (d) the field
pu = plots.union_all().centroid
dh = 132; dw = dh * 63 / 54
D_ext = (pu.x - dw / 2, pu.x + dw / 2, pu.y - dh / 2, pu.y + dh / 2)
with rasterio.open(DL / "esri/esri_world_imagery_site.tif") as src:
    img = np.moveaxis(src.read(), 0, -1) / 255.0; eb = src.bounds
D.imshow(tone(img), extent=(eb.left, eb.right, eb.bottom, eb.top), origin="upper", interpolation="bilinear", zorder=1)
D.set_xlim(D_ext[0], D_ext[1]); D.set_ylim(D_ext[2], D_ext[3])
rec("panel_extent", "d", crs=UTM, area_m2=round(area_of(D)), basemap="Esri World Imagery, level 18 (0.41 m), warped to 0.25 m")
# Sentinel-2 10 m grid (true tile grid of 20TMS)
gx = S2_X0 + S2_RES * np.arange(np.ceil((D_ext[0] - S2_X0) / S2_RES), np.floor((D_ext[1] - S2_X0) / S2_RES) + 1)
gy = S2_Y0 - S2_RES * np.arange(np.ceil((S2_Y0 - D_ext[3]) / S2_RES), np.floor((S2_Y0 - D_ext[2]) / S2_RES) + 1)
segs = [[(x, D_ext[2]), (x, D_ext[3])] for x in gx] + [[(D_ext[0], y), (D_ext[1], y)] for y in gy]
D.add_collection(LineCollection(segs, colors=S2C, linewidths=0.45, zorder=4))
D.add_collection(LineCollection(segs, colors="white", linewidths=0.9, alpha=0.35, zorder=3.9))
rec("s2_grid", "20TMS", res_m=S2_RES, n_vertical=len(gx), n_horizontal=len(gy), source=S2_TIF.name)
# PlanetScope pixels >= 50 % inside each plot
pp = [Rectangle((x0, y0), res, res) for v in PS_PIX.values() for (x0, y0, res) in v]
D.add_collection(PatchCollection(pp, fc=PSC, ec=PSC, lw=0.25, alpha=0.55, zorder=6))
for _, r in plots.iterrows():
    draw_geom(D, r.geometry, SITE, lw=1.5, halo="white", hlw=3.0, z=10)
for name, (lat, lon) in PROBES.items():
    D.plot(*to_utm.transform(lon, lat), marker="o", ms=5, mfc="white", mec="black", mew=0.9, zorder=16, ls="none")
mh.graticule(D, [-63.680, -63.679, -63.678, -63.677], [46.416, 46.417, 46.418], 3)
for _, r in plots.iterrows():
    g = r.geometry.bounds; t = r.treatment
    if t == "Dryland":
        mh.halo_text(D, g[0] - 3, g[3] + 3, t, color="black", halo="white", lw=2.2, ha="right", va="bottom")
    elif t == "AquaSpy":
        mh.halo_text(D, g[2] - 2, g[3] + 4, t, color="black", halo="white", lw=2.2, ha="center", va="bottom")
    else:
        mh.halo_text(D, (g[0] + g[2]) / 2, g[1] - 4, t, color="black", halo="white", lw=2.2, ha="center", va="top")

# ------------------------------------------------------------------ map furniture
WT = dict(style="italic", ha="center", va="center")
mh.halo_text(A, *to_lcc.transform(-62.6, 48.1), "Gulf of\nSt. Lawrence", color="#3A4B5C", halo="#EEF1F4", **WT)
mh.halo_text(A, *to_lcc.transform(-63.9, 43.5), "Atlantic\nOcean", color="#3A4B5C", halo="#EEF1F4", **WT)
mh.halo_text(A, *to_lcc.transform(-66.4, 46.65), "NB", color="#333333", halo="#D3D3D3", ha="center", va="center")
mh.halo_text(A, *to_lcc.transform(-64.0, 45.15), "NS", color="#333333", halo="#D3D3D3", ha="center", va="center")
mh.halo_text(B, *to_utm.transform(-62.95, 46.40), "PRINCE EDWARD ISLAND", color="white", halo="black", ha="center", va="center")
mh.halo_text(B, *to_utm.transform(-63.35, 46.90), "Gulf of St. Lawrence", color="white", halo="black", **WT)
mh.halo_text(B, *to_utm.transform(-63.10, 45.98), "Northumberland Strait", color="white", halo="black", **WT)
mh.north_arrow(A, 0.88, 0.87, color="black", halo="white")
for ax in (B, C, D):
    mh.north_arrow(ax, 0.92, 0.87)
mh.scale_bar(A, 0.08, 0.05, 200000, 1000, "km", color="black", halo="white")
mh.scale_bar(B, 0.05, 0.06, 40000, 1000, "km")
_gx0 = cells.loc[cells.short == "GLDAS-Noah"].total_bounds[0]
_cx = C.get_xlim()
mh.scale_bar(C, (_gx0 + 1500 - _cx[0]) / (_cx[1] - _cx[0]), 0.06, 10000, 1000, "km")   # inside the GLDAS cell, clear of outlines
mh.scale_bar(D, 0.06, 0.06, 40, 1, "m")
for ax, l in zip((A, B, C, D), "abcd"):
    mh.letter(ax, l)
for (xa, ya), (xb, yb) in [((cxl[0], cyl[0]), (0, 1)), ((cxl[1], cyl[0]), (1, 1))]:
    fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), coordsA="data", coordsB="axes fraction", axesA=B, axesB=C,
                                   ls=(0, (3, 2)), lw=0.6, color="#555555", zorder=0))
for (xa, ya), (xb, yb) in [((site_xy[0] + mk / 2, site_xy[1] + mk / 2), (0, 1)), ((site_xy[0] + mk / 2, site_xy[1] - mk / 2), (0, 0))]:
    fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), coordsA="data", coordsB="axes fraction", axesA=C, axesB=D,
                                   ls=(0, (3, 2)), lw=0.6, color="#555555", zorder=0))

# ------------------------------------------------------------------ (e) horizontal support ruler (log m2)
E.set_xscale("log"); E.set_xlim(4e12, 1.0); E.set_ylim(0, 1)
for s in ("left", "right", "top"):
    E.spines[s].set_visible(False)
E.spines["bottom"].set_linewidth(0.8)
E.set_yticks([])
# labels in plain units every two decades (no superscript exponents: one 10 pt size throughout, FIG-TXT-002)
TICKS = {0: "1 m²", 2: "100 m²", 4: "1 ha", 6: "1 km²", 8: "100 km²", 10: "10,000 km²", 12: "1,000,000 km²"}
E.set_xticks([10.0 ** k for k in TICKS]); E.set_xticklabels(list(TICKS.values()))
E.set_xticks([10.0 ** k for k in range(1, 12, 2)], minor=True)
E.tick_params(which="minor", length=2.5, width=0.6, labelbottom=False)
E.set_xlabel("Horizontal Support Area", labelpad=2 + SP / 25.4 * 72)
E.patch.set_alpha(0)
areas = {r.short: float(r.area_km2) * 1e6 for _, r in cells.iterrows()}
plot_areas = [r.geometry.area for _, r in plots.iterrows()]
entries = [  # label, area, colour, row (0 = near axis), ha
    ("GLDAS-Noah", areas["GLDAS-Noah"], COL["GLDAS-Noah"], 0, "right"),
    ("ERA5-Land", areas["ERA5-Land"], COL["ERA5-Land"], 0, "left"),
    ("SMAP L4", areas["SMAP L4"], COL["SMAP L4"], 1, "left"),
    ("Plots", None, SITE, 0, "right"),
    ("Sentinel-2 pixel", S2_RES ** 2, S2C, 1, "right"),
    ("PlanetScope pixel", PS_RES ** 2, PSC, 1, "left"),
]
ROW_Y = [0.30, 0.62]
for lab, a, c, row, ha in entries:
    if lab == "Plots":
        E.plot([min(plot_areas), max(plot_areas)], [0, 0], color=c, lw=4, solid_capstyle="butt", zorder=5, clip_on=False)
        a = float(np.sqrt(min(plot_areas) * max(plot_areas)))
    else:
        E.plot(a, 0, marker="o", ms=6, color=c, mec="white", mew=0.6, zorder=6, clip_on=False, ls="none")
    E.plot([a, a], [0.02, ROW_Y[row] - 0.04], color=c, lw=0.6, zorder=4)
    dx = {"right": 1.25, "left": 1 / 1.25, "center": 1}[ha]
    E.text(a * dx if ha != "center" else a, ROW_Y[row], lab.replace("PlanetScope ", "PlanetScope\n"), ha=ha, va="bottom",
           linespacing=0.95)
    rec("ruler_entry", lab, area_m2=round(a, 2), log10_area=round(np.log10(a), 3))
for l, ax in zip("abcd", (A, B, C, D)):
    a = area_of(ax)
    E.plot(a, 0.98, marker="v", ms=5.5, color="#777777", ls="none", zorder=5, clip_on=False)
    E.plot([a, a], [0.02, 0.93], color="#9A9A9A", lw=0.5, ls=(0, (1.5, 1.5)), zorder=3)
    E.text(a, 1.06, f"({l})", ha="center", va="bottom", fontweight="bold")
    rec("ruler_panel", l, area_m2=round(a), log10_area=round(np.log10(a), 3))
E.text(-0.035, 1.06, "(e)", transform=E.transAxes, ha="left", va="bottom", fontweight="bold")

# ------------------------------------------------------------------ (f) depth support column (cm, to scale)
F.set_ylim(100, -38); F.set_xlim(0, 33)
for s in ("right", "top", "bottom"):
    F.spines[s].set_visible(False)
F.spines["left"].set_bounds(0, 100); F.spines["left"].set_linewidth(0.8)
F.set_yticks(range(0, 101, 20)); F.set_xticks([])
F.set_ylabel("Depth (cm)", labelpad=2)
F.yaxis.set_label_coords(-0.27, 1 - (100 / 138) / 2 - 0.0)
F.patch.set_alpha(0)
PX = {"Dryland": 4, "AquaSpy": 8.5, "Water Schedule": 13}
F.add_patch(Rectangle((1.8, 10), 13.4, 50, fc="none", ec="black", lw=0.7, ls=(0, (3, 2)), zorder=3))
for t, x in PX.items():
    F.plot([x, x], [0, 63], color="#555555", lw=1.0, zorder=4, solid_capstyle="butt")
    F.plot([x] * len(SENSORS_CM), SENSORS_CM, marker="o", ms=4.2, mfc="white", mec="black", mew=0.8, ls="none", zorder=5)
    F.text(x, -2, t, rotation=90, ha="center", va="bottom")
PRX = {"SMAP L4": 19.5, "ERA5-Land": 25, "GLDAS-Noah": 30.5}
bw_ = 1.9
for p, x in PRX.items():
    (s0, s1), prof = LAYERS[p]
    F.add_patch(Rectangle((x - bw_ - 0.2, s0), bw_, s1 - s0, fc=COL[p], ec="none", zorder=4))
    for a0, a1 in prof:
        F.add_patch(Rectangle((x + 0.2, a0), bw_, a1 - a0, fc=COL[p], ec="white", lw=0.8, zorder=4))
    F.text(x, -2, p, rotation=90, ha="center", va="bottom")
F.text(-0.27, 1.0, "(f)", transform=F.transAxes, ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ L joint: ruler (e) turns up into depth axis (f)
fig.canvas.draw()
e_end = E.transData.transform((1.0, 0))
f_bot = F.transData.transform((0, 100))
inv = fig.transFigure.inverted()
(xe, ye), (xf, yf) = inv.transform(e_end), inv.transform(f_bot)
fig.add_artist(Line2D([xe, xf, xf], [ye, ye, yf], color="black", lw=0.8, solid_joinstyle="miter"))
fig.add_artist(Line2D([xf], [ye], marker="o", ms=5, mfc="white", mec="black", mew=0.8))
fig.text(xf + 0.012, ye, "Probe\n(point)", ha="left", va="center", linespacing=0.95)

# ------------------------------------------------------------------ legend row (map symbols not labelled directly)
handles = [Line2D([], [], color=SITE, lw=1.6),
           Line2D([], [], marker="o", ms=5, mfc="white", mec="black", ls="none"),
           Line2D([], [], marker="s", ms=6, mfc=PSC, mec=PSC, alpha=0.55, ls="none"),
           Line2D([], [], marker="s", ms=7, mfc="none", mec=S2C, ls="none"),
           Line2D([], [], marker="^", ms=6.5, mfc="white", mec="black", ls="none"),
           Line2D([], [], color="black", lw=0.8, ls=(0, (3, 2)))]
labels = ["Treatment plot", "Probe", "PlanetScope pixel", "Sentinel-2 pixel", "Rain station", "Profile target"]
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, OFF / H), ncol=6, frameon=False, handlelength=1.5,
           columnspacing=1.2, handletextpad=0.4)


# ------------------------------------------------------------------ (g) data record: when each source has data (time support)
RAIN_C = "#0072B2"                       # water input (rain solid, irrigation hatched/ticks); Okabe-Ito blue, new for the paper
mst = pd.read_csv(INP / "AquaFuse_Master_Matched_v3_2023-2025.csv", parse_dates=["date_utc"])
prof = mst[mst.target == "profile"].copy()
days = mst.drop_duplicates("date_utc").sort_values("date_utc")
ps_days = pd.to_datetime(pd.read_csv(INP / "rq3_ps_plot_day_v1.csv")["date_utc"]).drop_duplicates()
s2_days = pd.to_datetime(pd.read_csv(INP / "rq3_s2_plot_day_v1.csv")["date_utc"]).drop_duplicates()
YEARS = [2023, 2024, 2025]
D0, D1, GAP = 152, 289, 9               # block = 1 Jun (doy 152) to 15 Oct (doy 288) in every year; gap between blocks (days)
BL = D1 - D0


def tx(ts):
    ts = pd.DatetimeIndex(np.atleast_1d(pd.to_datetime(ts)))
    return np.array([YEARS.index(t.year) * (BL + GAP) + (t.dayofyear - D0) + 0.5 for t in ts])


ROWS = ["Rain", "Dryland", "AquaSpy", "Water Schedule", "Products", "PlanetScope", "Sentinel-2"]
RY = {"Rain": 7.6, "Dryland": 5.6, "AquaSpy": 4.6, "Water Schedule": 3.6, "Products": 2.6, "PlanetScope": 1.6, "Sentinel-2": 0.6}
G.set_xlim(-1, 3 * BL + 2 * GAP + 1); G.set_ylim(0, 8.9)
for s in G.spines.values():
    s.set_visible(False)
G.set_yticks([RY[r] for r in ROWS]); G.set_yticklabels(ROWS)
G.tick_params(axis="y", length=0, pad=3)
# rain: daily bars scaled to the 3-season maximum (bar top = 1.25 row units)
rmax = float(days.kensington_rain_utc_day_mm.max())
for _, r in days[days.kensington_rain_utc_day_mm > 0].iterrows():
    x = tx(r.date_utc)[0]
    G.add_patch(Rectangle((x - 0.45, RY["Rain"] - 0.45), 0.9, 1.6 * r.kensington_rain_utc_day_mm / rmax, fc=RAIN_C, ec="none", zorder=3))
rec("g_rain", "Kensington", max_day_mm=rmax, max_day=str(days.loc[days.kensington_rain_utc_day_mm.idxmax(), "date_utc"].date()),
    rain_days=int((days.kensington_rain_utc_day_mm > 0).sum()), source="master v3 kensington_rain_utc_day_mm")
# probes: record segments (consecutive probe days) + logged irrigation ticks
for t in ["Dryland", "AquaSpy", "Water Schedule"]:
    d = prof[prof.treatment == t].sort_values("date_utc")
    x = tx(d.date_utc.values)
    brk = np.where(np.diff(x) > 1.01)[0]
    for seg in np.split(x, brk + 1):
        G.plot([seg[0] - 0.5, seg[-1] + 0.5], [RY[t]] * 2, color="black", lw=2.2, solid_capstyle="butt", zorder=4)
    irr = d[d.irrigation_mm > 0]
    for xi in tx(irr.date_utc.values):
        G.plot([xi, xi], [RY[t] - 0.42, RY[t] + 0.42], color=RAIN_C, lw=1.0, zorder=5)
    rec("g_probe_record", t, probe_days=len(d), segments=len(brk) + 1, irrigation_days=len(irr),
        first=str(d.date_utc.min().date()), last=str(d.date_utc.max().date()), source="master v3 (profile rows)")
# products: three stripes over the days with all three present
dp = days[days.all_three_moisture_products_present == "yes"]
xp = tx(dp.date_utc.values)
brk = np.where(np.diff(xp) > 1.01)[0]
for k, p in enumerate(["SMAP L4", "ERA5-Land", "GLDAS-Noah"]):
    for seg in np.split(xp, brk + 1):
        G.plot([seg[0] - 0.5, seg[-1] + 0.5], [RY["Products"] + 0.27 - 0.27 * k] * 2, color=COL[p], lw=1.7, solid_capstyle="butt", zorder=4)
rec("g_products", "all three present", days=len(dp), source="master v3 all_three_moisture_products_present")
for row, dd, c in [("PlanetScope", ps_days, PSC), ("Sentinel-2", s2_days, S2C)]:
    for xi in tx(dd.values):
        G.plot([xi, xi], [RY[row] - 0.38, RY[row] + 0.38], color=c, lw=1.0, zorder=4)
    rec("g_image_days", row, days=len(dd), by_year=";".join(f"{y}:{int((dd.dt.year == y).sum())}" for y in YEARS),
        source="rq3_ps_plot_day_v1.csv" if row == "PlanetScope" else "rq3_s2_plot_day_v1.csv")
# time axis per block: month ticks, Jul / Sep labels, year above each block, break marks
G.set_xticks([])
for k, y in enumerate(YEARS):
    x0 = k * (BL + GAP)
    G.plot([x0, x0 + BL], [0, 0], color="black", lw=0.6, clip_on=False, zorder=2)
    for mth in range(6, 11):
        xm = tx(pd.Timestamp(y, mth, 1))[0] - 0.5
        G.plot([xm, xm], [0, -0.16], color="black", lw=0.6, clip_on=False)
        if mth in (7, 9):
            G.text(xm, -0.3, pd.Timestamp(y, mth, 1).strftime("%b"), ha="center", va="top")
    G.text(x0 + BL / 2, 8.95, str(y), ha="center", va="bottom", fontweight="bold")
# sampling interval (time support), from the master counts: 96 probe readings, 24 ERA5, 8 SMAP/GLDAS, 24 rain hours per day
iv = {"Rain": f"{24 // int(days.kensington_rain_valid_hours.median())} h",
      "Dryland": f"{24 * 60 // int(prof.aquaspy_reading_count.median())} min",
      "AquaSpy": f"{24 * 60 // int(prof.aquaspy_reading_count.median())} min",
      "Water Schedule": f"{24 * 60 // int(prof.aquaspy_reading_count.median())} min",
      "Products": f"{24 // int(days.era5_land_image_count.median())}-{24 // int(days.smap_l4_image_count.median())} h",
      "PlanetScope": "Scene", "Sentinel-2": "Scene"}
for r_, v in iv.items():
    G.text(3 * BL + 2 * GAP + 4, RY[r_], v, ha="left", va="center")
    rec("g_interval", r_, interval=v)
G.text(-0.255, 1.0, "(g)", transform=G.transAxes, ha="left", va="bottom", fontweight="bold")

# ------------------------------------------------------------------ (h) seasonal water input per plot (probe-record days)
HH.set_xlim(-0.7, 3 * 3.9 - 1.3); HH.set_ylim(0, 860)
HH.spines["top"].set_visible(False); HH.spines["right"].set_visible(False)
PLOTS = ["Dryland", "AquaSpy", "Water Schedule"]
xt_, xl_ = [], []
plt.rcParams["hatch.linewidth"] = 0.7
for k, y in enumerate(YEARS):
    eto_vals = []
    for i, t in enumerate(PLOTS):
        d = prof[(prof.treatment == t) & (prof.year == y)]
        x = k * 3.9 + i * 1.0
        rain = float(d.kensington_rain_utc_day_mm.sum()); irr = float(d.irrigation_mm.sum())
        logged = not (y == 2023 and t != "Dryland")
        HH.bar(x, rain, width=0.82, color=RAIN_C, ec=RAIN_C, lw=0.6, zorder=3)
        if logged and irr > 0:
            HH.bar(x, irr, bottom=rain, width=0.82, color="white", ec=RAIN_C, hatch="/////", lw=0.6, zorder=3)
        eto = float(d.eto_mm.sum()); eto_vals.append(eto)
        HH.plot([x - 0.41, x + 0.41], [eto, eto], color="black", lw=1.4, zorder=4, solid_capstyle="butt")
        xt_.append(x); xl_.append(t[0])
        rec("h_water", t, year=y, probe_days=len(d), rain_mm=round(rain, 1), irrigation_mm=round(irr, 1) if logged else None,
            irrigation_logged=logged, eto_mm=round(eto, 1), source="master v3 profile rows (sums over probe-record days)")
    HH.text(k * 3.9 + 1.0, 870, str(y), ha="center", va="bottom", fontweight="bold")
    if y == 2023:
        top = float(prof[(prof.year == 2023)].groupby("treatment").kensington_rain_utc_day_mm.sum().max())
        HH.text(k * 3.9 + 1.5, top + 25, "No\nlog", ha="center", va="bottom", linespacing=0.9)
HH.set_xticks(xt_); HH.set_xticklabels(xl_)
HH.tick_params(axis="x", length=0, pad=2)
HH.set_yticks([0, 200, 400, 600, 800])
HH.set_ylabel("Season Total (mm)", labelpad=2)
HH.text(-0.56, 1.0, "(h)", transform=HH.transAxes, ha="left", va="bottom", fontweight="bold")

# key for (g) and (h)
h2 = [Rectangle((0, 0), 1, 1, fc=RAIN_C, ec=RAIN_C), Rectangle((0, 0), 1, 1, fc="white", ec=RAIN_C, hatch="/////"),
      Line2D([], [], color=RAIN_C, lw=1.0, marker="|", ms=8, mew=1.0, ls="none"),
      Line2D([], [], color="black", lw=1.4)]
l2 = ["Rain", "Logged irrigation", "Irrigation day", "Reference ET"]
fig.legend(h2, l2, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, handlelength=1.5,
           columnspacing=1.2, handletextpad=0.4)

# ------------------------------------------------------------------ caption (values from the variables above)
n_ps = {k: len(v) for k, v in PS_PIX.items()}
caption = (f"Fig. 1. Study site and data supports. (a) Prince Edward Island (red). (b) Site on Sentinel-2, 30 August 2024. "
           f"(c) Product cells containing the probes; Kensington rain station "
           f"{st_dist / 1000:.1f} km away. (d) Plots on Esri World Imagery with Sentinel-2 10 m grid and PlanetScope pixels "
           f"≥50% inside plots. (e) Footprint areas. (f) Probe sensors and product layers; left bars pair with 10 cm, right "
           f"with 10–60 cm. (g) Data record, sampling interval; rain scaled to {rmax:.0f} mm/day. (h) Water input and "
           f"reference ET per probe record (D, A, W: Dryland, AquaSpy, Water Schedule). Imagery © Esri, Vantor, Earthstar Geographics.")
(OUT / f"{STEM}_caption.txt").write_text(caption + "\n")
print("caption words:", len(caption.split()))
pdf = hs.save(fig, OUT, STEM, plotted=pd.DataFrame(mh._RECORD))
print("saved", pdf)
