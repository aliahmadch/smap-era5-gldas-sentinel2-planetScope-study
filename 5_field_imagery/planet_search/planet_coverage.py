"""Clear-sky coverage over the plots for every scene found (Data API coverage endpoint, mode UDM2).
The endpoint activates the scene's ortho_udm2 asset server-side and returns the clear share over the AOI; nothing is
downloaded (Planet: "Downloading assets consumes quota"). AOI here = plot bounding box + 15 m (tight, the area we use).
Output: planet_scenes_coverage.csv. Key from env PL_API_KEY."""
import os, sys, json, time, requests, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
S = requests.Session(); S.auth = (os.environ["PL_API_KEY"], "")
g = json.load(open(ROOT / "0_data_raw" / "cav2025_wgs84.geojson"))
xs, ys = [], []
for f in g["features"]:
    if f["properties"]["id"] in (1, 2, 3):
        for x, y in f["geometry"]["coordinates"][0]: xs.append(x); ys.append(y)
dlon, dlat = 15 / (111320 * 0.689), 15 / 111320
x0, x1, y0, y1 = min(xs) - dlon, max(xs) + dlon, min(ys) - dlat, max(ys) + dlat
plots = {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}
json.dump(plots, open(HERE / "aoi_plots_tight.geojson", "w"))
D = pd.read_csv(HERE / "planet_scenes_all.csv")
if len(sys.argv) > 2: D = D[D.id.isin(pd.read_csv(sys.argv[2]).id)]     # optional candidate list
import sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "UDM2"      # "estimate" = quick browse-based pass; "UDM2" = precise
def cov(i):
    url = f"https://api.planet.com/data/v1/item-types/PSScene/items/{i}/coverage"
    for k in range(90):
        try:
            r = S.post(url, json={"geometry": plots}, params={"mode": MODE}, timeout=60)
        except requests.RequestException:
            time.sleep(5); continue
        if r.status_code == 429: time.sleep(2 + min(k, 10)); continue
        if r.status_code != 200: return i, None, {"status": f"http_{r.status_code}"}
        j = r.json()
        if j.get("status") == "complete":
            print(i, j.get("clear_percent"), flush=True); return i, j.get("clear_percent"), j
        time.sleep(10)
    return i, None, {"status": "timeout"}
def once(i):
    url = f"https://api.planet.com/data/v1/item-types/PSScene/items/{i}/coverage"
    for k in range(5):
        try:
            r = S.post(url, json={"geometry": plots}, params={"mode": MODE}, timeout=60)
            if r.status_code == 429: time.sleep(3); continue
            return r.json() if r.status_code == 200 else {"status": f"http_{r.status_code}"}
        except requests.RequestException: time.sleep(3)
    return {"status": "error"}
# phase 1 triggers activation for every scene; phase 2 polls the pending ones every 30 s (all activate in parallel)
res, pending = {}, list(D.id)
t0 = time.time()
while pending and time.time() - t0 < float(os.environ.get("COV_MAX_S", "1500")):
    with ThreadPoolExecutor(8) as ex: got = dict(zip(pending, ex.map(once, pending)))
    for i, j in got.items():
        if j.get("status") == "complete": res[i] = (i, j.get("clear_percent"), j); print(i, j.get("clear_percent"), flush=True)
    pending = [i for i in pending if i not in res]
    print(f"-- {len(res)} done, {len(pending)} pending", flush=True)
    if pending: time.sleep(30)
for i in pending: res[i] = (i, None, {"status": "not_finished"})
out = [res[i] for i in D.id]
C = pd.DataFrame([dict(id=i, plots_clear_percent=c, coverage_status=j.get("status")) for i, c, j in out])
D = D.merge(C, on="id"); D.to_csv(HERE / f"planet_scenes_coverage_{MODE}.csv", index=False)
print(D.coverage_status.value_counts().to_dict())
print(D.groupby("season").apply(lambda x: pd.Series(dict(scenes=len(x), clear100=(x.plots_clear_percent >= 100).sum(),
      clear95=(x.plots_clear_percent >= 95).sum(), days_clear95=x[x.plots_clear_percent >= 95].acquired.str[:10].nunique())), include_groups=False))
