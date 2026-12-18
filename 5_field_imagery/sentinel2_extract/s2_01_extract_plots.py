"""Sentinel-2 L2A plot table for RQ3, 2023-2025, all 10/20 m bands + indices (v1). No figures.
Source: AWS sentinel-cogs (Element84 'sentinel-s2-l2a-cogs'), tile 20TMS, months Apr-Oct, same as 3_feasibility_check/sentinel2/s2_ndvi_v2.py.
Grid : true 10 m image grid; each pixel weighted by the fraction of its area inside the plot (shapely). 20 m bands (B05-B07, B8A, B11, B12)
       are repeated to 10 m before weighting, which equals area-weighting on the 20 m grid. Plots cover only 1-3 pure 10 m pixels,
       so the AREA-WEIGHTED mean is the primary value; *_px50 (mean of 10 m pixels >= 50 % inside) is given for 10 m quantities.
Clear: every pixel touching a plot must be SCL 4 (vegetation) or 5 (not vegetated), as in v2.
Scale: reflectance = DN / 10000. Checked 11 Dec 2026: these COGs already have the baseline-04.00 BOA offset removed
       (STAC 'earthsearch:boa_offset_applied': true; dark-pixel DNs reach ~1-30), so no -1000 is subtracted.
Indices (from area-weighted reflectance of each plot): NDVI(B08,B04), NDRE(B8A,B05), NDMI(B8A,B11), NDWI(B03,B08), MSI(B11/B8A),
       NMDI((B8A-(B11-B12))/(B8A+(B11-B12))), EVI2, SAVI, STR = (1-B12)^2/(2*B12) (SWIR transformed reflectance, OPTRAM).
Output: s2_plot_daily_v1.csv (one row per clear date x plot)."""
import json, re, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
from pyproj import Transformer
from shapely.geometry import shape, box
from shapely.ops import transform as shp_transform
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32620", always_xy=True).transform
NAMES = {1: "AquaSpy", 2: "Water Schedule", 3: "Dryland"}
polys = {NAMES[f["properties"]["id"]]: shp_transform(to_utm, shape(f["geometry"]))
         for f in json.load(open(ROOT / "0_data_raw" / "cav2025_wgs84.geojson"))["features"] if f["properties"]["id"] in NAMES}
X0, Y0 = 399960.0, 5200020.0
b = np.array([p.bounds for p in polys.values()])
c0 = int((b[:, 0].min() - 40 - X0) // 10); r0 = int((Y0 - b[:, 3].max() - 40) // 10)
c0 -= c0 % 2; r0 -= r0 % 2; N = int(max(b[:, 2].max() - b[:, 0].min(), b[:, 3].max() - b[:, 1].min()) // 10 + 10); N += N % 2
xs = X0 + 10 * (c0 + np.arange(N)); ys = Y0 - 10 * (r0 + np.arange(N))
frac = {n: np.array([[p.intersection(box(x, y - 10, x + 10, y)).area / 100 for x in xs] for y in ys]) for n, p in polys.items()}
touch = sum(f > 0 for f in frac.values()).astype(bool)
B10 = ["B02", "B03", "B04", "B08"]; B20 = ["B05", "B06", "B07", "B8A", "B11", "B12"]
def read(scene, band):
    with rasterio.open(f"{BUCKET}/{scene}{band}.tif") as s:
        assert abs(s.transform.c - X0) < 1e-6 and abs(s.transform.f - Y0) < 1e-6
        if s.res[0] == 10: return s.read(1, window=Window(c0, r0, N, N)).astype(float)
        a = s.read(1, window=Window(c0 // 2, r0 // 2, N // 2, N // 2)).astype(float)
        return np.repeat(np.repeat(a, 2, 0), 2, 1)
def list_prefixes(prefix):
    x = urllib.request.urlopen(f"{BUCKET}/?list-type=2&prefix={prefix}&delimiter=/", timeout=60).read().decode()
    return re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", x)
def ind(r):
    g = lambda k: r[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"ndvi": (g("B08") - g("B04")) / (g("B08") + g("B04")), "ndre": (g("B8A") - g("B05")) / (g("B8A") + g("B05")),
                "ndmi": (g("B8A") - g("B11")) / (g("B8A") + g("B11")), "ndwi": (g("B03") - g("B08")) / (g("B03") + g("B08")),
                "msi": g("B11") / g("B8A"), "nmdi": (g("B8A") - (g("B11") - g("B12"))) / (g("B8A") + (g("B11") - g("B12"))),
                "evi2": 2.5 * (g("B08") - g("B04")) / (g("B08") + 2.4 * g("B04") + 1), "savi": 1.5 * (g("B08") - g("B04")) / (g("B08") + g("B04") + 0.5),
                "str": (1 - g("B12")) ** 2 / (2 * g("B12"))}
def process(scene):
    try:
        scl = read(scene, "SCL")
        if not np.all(np.isin(scl[touch], [4, 5])): return []
        R = {k: read(scene, k) / 10000.0 for k in B10 + B20}
        d = re.search(r"_(\d{8})_", scene).group(1); sid = scene.rstrip("/").split("/")[-1]; out = []
        for n, f in frac.items():
            w = {k: float((v * f).sum() / f.sum()) for k, v in R.items()}; m = f >= 0.5
            row = {"date_utc": f"{d[:4]}-{d[4:6]}-{d[6:]}", "season": int(d[:4]), "scene": sid, "platform": sid[:3], "treatment": n,
                   "n_px_touching": int((f > 0).sum()), "n_px_ge50": int(m.sum()), "plot_area_m2": round(polys[n].area, 1)}
            row.update({f"sr_{k}": round(v, 5) for k, v in w.items()}); row.update({k: round(float(v), 5) for k, v in ind(w).items()})
            px = {k: R[k][m] for k in B10}
            with np.errstate(divide="ignore", invalid="ignore"):
                row["ndvi_px50"] = round(float(np.mean((px["B08"] - px["B04"]) / (px["B08"] + px["B04"]))), 5)
                row["ndwi_px50"] = round(float(np.mean((px["B03"] - px["B08"]) / (px["B03"] + px["B08"]))), 5)
            out.append(row)
        return out
    except Exception as e:
        return [{"error": str(e)[:200], "scene": scene}]
if __name__ == "__main__":
    scenes = [s for yr in (2023, 2024, 2025) for mo in range(4, 11) for s in list_prefixes(f"sentinel-s2-l2a-cogs/20/T/MS/{yr}/{mo}/")]
    with ThreadPoolExecutor(16) as ex: rows = [r for rs in ex.map(process, scenes) for r in rs]
    errs = [r for r in rows if "error" in r]; D = pd.DataFrame([r for r in rows if "error" not in r])
    D = D.sort_values(["date_utc", "scene", "treatment"]); keep = D.drop_duplicates("date_utc").scene    # one scene per date (first processing)
    D = D[D.scene.isin(keep)]; D.to_csv(HERE / "s2_plot_daily_v1.csv", index=False)
    print("scenes", len(scenes), "clear dates", D.date_utc.nunique(), "errors", len(errs), errs[:2])
    print(D.groupby("season").date_utc.nunique().to_dict()); print(D.groupby("treatment")[["n_px_touching", "n_px_ge50"]].first().to_string())
