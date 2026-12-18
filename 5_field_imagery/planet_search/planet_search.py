"""Free PlanetScope archive search over the Cav2025 plots (Data API quick-search; uses no quota).
Key is read from the environment variable PL_API_KEY (never stored in files).
AOI = bounding box of the three plot polygons (ids 1, 2, 3) + ~150 m buffer.
Seasons = probe seasons (2023-06-09..09-21, 2024-06-08..09-20, 2025-06-29..10-13).
Output: planet_scenes_all.csv (one row per scene) and aoi.geojson."""
import os, json, requests, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
KEY = os.environ["PL_API_KEY"]; S = requests.Session(); S.auth = (KEY, "")
g = json.load(open(ROOT / "0_data_raw" / "cav2025_wgs84.geojson"))
xs, ys = [], []
for f in g["features"]:
    if f["properties"]["id"] in (1, 2, 3):
        for x, y in f["geometry"]["coordinates"][0]: xs.append(x); ys.append(y)
dlon, dlat = 150 / (111320 * 0.6890), 150 / 111320          # cos(46.417 deg) = 0.689
x0, x1, y0, y1 = min(xs) - dlon, max(xs) + dlon, min(ys) - dlat, max(ys) + dlat
aoi = {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}
json.dump(aoi, open(HERE / "aoi.geojson", "w"))
SEASONS = {2023: ("2023-06-09", "2023-09-21"), 2024: ("2024-06-08", "2024-09-20"), 2025: ("2025-06-29", "2025-10-13")}
rows = []
for y, (a, b) in SEASONS.items():
    req = {"item_types": ["PSScene"], "filter": {"type": "AndFilter", "config": [
        {"type": "GeometryFilter", "field_name": "geometry", "config": aoi},
        {"type": "DateRangeFilter", "field_name": "acquired", "config": {"gte": f"{a}T00:00:00Z", "lte": f"{b}T23:59:59Z"}}]}}
    r = S.post("https://api.planet.com/data/v1/quick-search", json=req, params={"_page_size": 250}); r.raise_for_status(); page = r.json()
    while True:
        for f in page["features"]:
            p = f["properties"]; rows.append(dict(season=y, id=f["id"], acquired=p["acquired"], instrument=p.get("instrument"),
                satellite=p.get("satellite_id"), cloud_cover=p.get("cloud_cover"), clear_percent=p.get("clear_percent"),
                cloud_percent=p.get("cloud_percent"), shadow_percent=p.get("shadow_percent"), haze_light=p.get("light_haze_percent"),
                haze_heavy=p.get("heavy_haze_percent"), quality=p.get("quality_category"), ground_control=p.get("ground_control"),
                publishing_stage=p.get("publishing_stage"), sun_elev=p.get("sun_elevation"), view_angle=p.get("view_angle"),
                pixel_res=p.get("pixel_resolution"), permissions=";".join(f.get("_permissions", []))))
        nxt = page["_links"].get("_next")
        if not nxt: break
        page = S.get(nxt).json()
D = pd.DataFrame(rows).sort_values("acquired"); D.to_csv(HERE / "planet_scenes_all.csv", index=False)
print(f"AOI {abs(x1-x0)*111320*0.689:.0f} m x {abs(y1-y0)*111320:.0f} m;", len(D), "scenes")
print(D.groupby("season").agg(scenes=("id", "size"), days=("acquired", lambda s: s.str[:10].nunique())).to_string())
print(D.instrument.value_counts().to_dict(), D.quality.value_counts().to_dict())
print(D.permissions.str.contains("ortho_analytic_8b_sr").mean(), "share with 8-band SR permission;",
      D.permissions.str.contains("ortho_analytic_4b_sr").mean(), "4-band SR")
