"""OPTRAM benchmark, step 1: dry/wet edges of the STR-NDVI trapezoid (Sadeghi et al. 2017 RSE; Ambrosone et al. 2020 JAG).
Pixel population: all clear (SCL 4/5) 20 m pixels in a 6 km x 6 km window centred on the plots, on all 50 clear S2 dates (Apr-Oct 2023-25)
from s2_plot_daily_v1.csv. NDVI from B08/B04 (10 m averaged 2x2 to 20 m, same bands as the plot NDVI); STR = (1-B12)^2/(2*B12).
Edges: NDVI bins of 0.01 in [0.10, 0.85] with >= 50 pixels; dry edge on the 1st STR percentile, wet edge on the 99th (robust to outliers),
fitted (a) linear (original OPTRAM) and (b) exponential edges STR = i*exp(s*NDVI) (Ambrosone 2020 nonlinear).
Output: optram_edges_v1.json (parameters) + optram_bins_v1.csv. Pure reflectance work: no probe data used (no leakage)."""
import re, json, numpy as np, pandas as pd, rasterio
from pathlib import Path
from rasterio.windows import Window
from concurrent.futures import ThreadPoolExecutor
HERE = Path(__file__).resolve().parent; RQ3 = HERE.parent
BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/20/T/MS"
X0, Y0 = 399960.0, 5200020.0; cx, cy = 447844.9, 5140590.6; HALF = 3000
c20 = int((cx - HALF - X0) // 20); r20 = int((Y0 - (cy + HALF)) // 20); n20 = int(2 * HALF // 20)
scenes = pd.read_csv(RQ3 / "sentinel2_extract/s2_plot_daily_v1.csv").drop_duplicates("scene").scene
def get(scene):
    d = re.search(r"_(\d{8})_", scene).group(1); pre = f"{BUCKET}/{int(d[:4])}/{int(d[4:6])}/{scene}/"
    rd = lambda b, res: rasterio.open(pre + b + ".tif").read(1, window=Window(c20 * (20 // res), r20 * (20 // res), n20 * (20 // res), n20 * (20 // res))).astype(float)
    agg = lambda a: a.reshape(n20, 2, n20, 2).mean(axis=(1, 3))
    b4, b8 = agg(rd("B04", 10)) / 1e4, agg(rd("B08", 10)) / 1e4; b12 = rd("B12", 20) / 1e4; scl = rd("SCL", 20)
    ok = np.isin(scl, [4, 5]) & (b12 > 0.005) & (b4 > 0) & (b8 > 0)
    nd = (b8 - b4) / (b8 + b4); st = (1 - b12) ** 2 / (2 * b12)
    return nd[ok], st[ok]
with ThreadPoolExecutor(8) as ex: res = list(ex.map(get, scenes))
nd = np.concatenate([r[0] for r in res]); st = np.concatenate([r[1] for r in res])
print("pixels", len(nd), "dates", len(res))
bins = np.round(np.arange(0.10, 0.85, 0.01), 2); rows = []
for b in bins:
    m = (nd >= b) & (nd < b + 0.01)
    if m.sum() >= 50: rows.append(dict(ndvi=b + 0.005, n=int(m.sum()), str_p01=np.percentile(st[m], 1), str_p99=np.percentile(st[m], 99), str_median=np.median(st[m])))
B = pd.DataFrame(rows); B.to_csv(HERE / "optram_bins_v1.csv", index=False)
sd, id_ = np.polyfit(B.ndvi, B.str_p01, 1); sw, iw = np.polyfit(B.ndvi, B.str_p99, 1)
swe, lniwe = np.polyfit(B.ndvi, np.log(B.str_p99), 1); sde, lnide = np.polyfit(B.ndvi, np.log(B.str_p01), 1)
E = dict(dry_linear=dict(i=id_, s=sd), wet_linear=dict(i=iw, s=sw), wet_exp=dict(i=float(np.exp(lniwe)), s=swe), dry_exp=dict(i=float(np.exp(lnide)), s=sde),
         n_pixels=int(len(nd)), n_dates=len(res), window_m=2 * HALF, ndvi_range=[0.10, 0.85], percentiles=[1, 99])
json.dump(E, open(HERE / "optram_edges_v1.json", "w"), indent=1); print(json.dumps(E, indent=1))
r_lin = np.corrcoef(B.ndvi, B.str_p99)[0, 1]; print("wet-edge linear R", round(r_lin, 3), "| dry-edge R", round(np.corrcoef(B.ndvi, B.str_p01)[0, 1], 3))
