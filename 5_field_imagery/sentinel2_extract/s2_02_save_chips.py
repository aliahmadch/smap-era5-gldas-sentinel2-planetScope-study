"""Save Sentinel-2 L2A image chips for the 50 clear dates in s2_plot_daily_v1.csv (so the imagery itself is archived, not only plot values).
Window: 460 m x 460 m around the three plots, aligned to the tile 20TMS grid. Per date two GeoTIFFs (native resolution, no resampling):
  <scene>_10m.tif  bands B02 B03 B04 B08 (cloud mask SCL is in the 20 m file)    <scene>_20m.tif  bands B05 B06 B07 B8A B11 B12 SCL
DN = reflectance x 10000 (BOA offset already removed in this archive; see s2_01). Output folder: ../sentinel2_raw/."""
import re, numpy as np, pandas as pd, rasterio
from pathlib import Path
from rasterio.windows import Window
from concurrent.futures import ThreadPoolExecutor
HERE = Path(__file__).resolve().parent; OUT = HERE.parent / "sentinel2_raw"; OUT.mkdir(exist_ok=True)
BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/20/T/MS"
D = pd.read_csv(HERE / "s2_plot_daily_v1.csv").drop_duplicates("scene")
X0, Y0 = 399960.0, 5200020.0; cx, cy = 447844.9, 5140590.6   # centroid of the three plots (UTM 20N) -> window centre
def win(res, size=460):
    c = int((cx - size / 2 - X0) // res); r = int((Y0 - (cy + size / 2)) // res); n = int(size // res); return Window(c, r, n, n)
def save(scene):
    d = re.search(r"_(\d{8})_", scene).group(1); pre = f"{BUCKET}/{int(d[:4])}/{int(d[4:6])}/{scene}/"
    for res, bands in [(10, ["B02", "B03", "B04", "B08"]), (20, ["B05", "B06", "B07", "B8A", "B11", "B12", "SCL"])]:
        w = win(res); arrs = []
        for b in bands:
            with rasterio.open(pre + b + ".tif") as s:
                if s.res[0] == res: arrs.append(s.read(1, window=w)); prof = s.profile; tr = s.window_transform(w)
                else: arrs.append(s.read(1, window=win(20)))
        prof.update(driver="GTiff", count=len(arrs), width=w.width, height=w.height, transform=tr, dtype="uint16", compress="deflate", tiled=False, blockxsize=None, blockysize=None)
        with rasterio.open(OUT / f"{scene}_{res}m.tif", "w", **{k: v for k, v in prof.items() if v is not None}) as o:
            for i, a in enumerate(arrs, 1): o.write(a.astype("uint16"), i)
            o.descriptions = tuple(bands)
    return scene
with ThreadPoolExecutor(8) as ex: done = list(ex.map(save, D.scene))
print(len(done), "dates saved to", OUT)
