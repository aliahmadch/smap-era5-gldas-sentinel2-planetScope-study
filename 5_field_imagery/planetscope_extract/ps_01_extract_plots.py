"""PlanetScope plot-level extraction for RQ3 (no figures).
Input : planetscope_raw/*/ *_3B_AnalyticMS_SR_8b_clip_file_format.tif (+ matching udm2, metadata.json)
Plots : 0_data_raw/cav2025_wgs84.geojson treatment polygons 1 = AquaSpy (5A), 2 = Water Schedule (5W), 3 = Dryland (5D);
        same polygons for 2023-2025 (trial records).
Pixels: a 3 m pixel counts for a plot if >= 50 % of its area is inside the polygon (same rule as the Sentinel-2 v2 extraction);
        area fraction from 10x10 sub-pixel rasterisation.
Usable: UDM2 clear == 1 and cloud, shadow, light haze, heavy haze == 0 and unusable-data bits == 0.
SR    : surface reflectance = DN / 10000 (Planet SR scale). 8-band order: coastal blue, blue, green I, green, yellow, red, red edge, NIR.
Output: ps_plot_daily_v1.csv (one row per image x plot) with band means, index means/SD (pixel-level indices), pixel counts.
No harmonisation to Sentinel-2 is applied here (native PSB.SD SR); instrument is recorded so it can be tested later."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from affine import Affine
HERE = Path(__file__).resolve().parent; RQ3 = HERE.parent; ROOT = RQ3.parent
G = json.load(open(ROOT / "0_data_raw" / "cav2025_wgs84.geojson"))
PLOTS = {1: "AquaSpy", 2: "Water Schedule", 3: "Dryland"}
polys = {f["properties"]["id"]: f["geometry"] for f in G["features"] if f["properties"]["id"] in PLOTS}
BANDS = ["coastal_blue", "blue", "green_i", "green", "yellow", "red", "red_edge", "nir"]
def frac(geom, tr, shape, k=10):
    fine = rasterize([(geom, 1)], out_shape=(shape[0] * k, shape[1] * k), transform=tr * Affine.scale(1 / k), fill=0, dtype="uint8")
    return fine.reshape(shape[0], k, shape[1], k).mean(axis=(1, 3))
def idx(a, b): 
    with np.errstate(invalid="ignore", divide="ignore"): return (a - b) / (a + b)
rows = []
for f in sorted(glob.glob(str(RQ3 / "planetscope_raw" / "*" / "*_3B_AnalyticMS_SR_8b_clip_file_format.tif"))):
    sid = Path(f).name[:23]; folder = Path(f).parent.name
    meta = json.load(open(Path(f).parent / f"{sid}_metadata.json"))["properties"]
    with rasterio.open(f) as r, rasterio.open(f.replace("AnalyticMS_SR_8b", "udm2")) as u:
        sr = r.read().astype("float64") / 10000.0; m = u.read(); tr, crs, shape = r.transform, r.crs, (r.height, r.width)
    usable = (m[0] == 1) & (m[2] == 0) & (m[3] == 0) & (m[4] == 0) & (m[5] == 0) & (m[7] == 0) & (sr[0] > 0)
    b = dict(zip(BANDS, sr))
    ind = {"ndvi": idx(b["nir"], b["red"]), "ndre": idx(b["nir"], b["red_edge"]), "gndvi": idx(b["nir"], b["green"]),
           "ndwi_green_nir": idx(b["green"], b["nir"]), "evi2": 2.5 * (b["nir"] - b["red"]) / (b["nir"] + 2.4 * b["red"] + 1),
           "savi": 1.5 * (b["nir"] - b["red"]) / (b["nir"] + b["red"] + 0.5)}
    for pid, name in PLOTS.items():
        fr = frac(transform_geom("EPSG:4326", crs, polys[pid]), tr, shape); inside = fr >= 0.5; ok = inside & usable
        row = dict(scene_id=sid, date_utc=meta["acquired"][:10], acquired_utc=meta["acquired"], season=int(meta["acquired"][:4]),
                   order_folder=folder, instrument=meta.get("instrument"), satellite_id=meta.get("satellite_id"),
                   quality=meta.get("quality_category"), view_angle=meta.get("view_angle"), sun_elevation=meta.get("sun_elevation"),
                   treatment_polygon_id=pid, treatment=name, n_pixels_ge50=int(inside.sum()), n_usable=int(ok.sum()),
                   usable_fraction=round(ok.sum() / max(inside.sum(), 1), 3))
        for k, v in b.items(): row[f"sr_{k}"] = float(np.mean(v[ok])) if ok.any() else np.nan
        for k, v in ind.items():
            row[f"{k}_mean"] = float(np.nanmean(v[ok])) if ok.any() else np.nan
            row[f"{k}_sd"] = float(np.nanstd(v[ok])) if ok.sum() > 1 else np.nan
        rows.append(row)
D = pd.DataFrame(rows).sort_values(["date_utc", "treatment_polygon_id"])
D.to_csv(HERE / "ps_plot_daily_v1.csv", index=False)
print(len(D), "rows,", D.scene_id.nunique(), "scenes"); print(D.groupby("treatment")[["n_pixels_ge50", "n_usable"]].agg(["min", "median", "max"]).to_string())
print(D.groupby(["season", "treatment"]).ndvi_mean.agg(["count", "min", "median", "max"]).round(3).to_string())
print("instruments", D.instrument.value_counts().to_dict(), "| quality", D.quality.value_counts().to_dict())
