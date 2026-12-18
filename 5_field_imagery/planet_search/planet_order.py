"""Planet Orders API (student E&R quota, km²). Dry run by default: prints the order JSON; --submit sends it.
Usage: python planet_order.py <batch.csv> <name> [--start i] [--end j] [--submit]
Product: PSScene, bundle analytic_8b_sr_udm2 (8-band surface reflectance + usable-data mask), native SR (no harmonisation),
clipped to aoi.geojson (~375 m box around the plots), Cloud-Optimised GeoTIFF. Key from env PL_API_KEY."""
import os, sys, json, argparse, requests, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("batch"); ap.add_argument("name"); ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=None); ap.add_argument("--submit", action="store_true"); a = ap.parse_args()
ids = list(pd.read_csv(a.batch).id)[a.start:a.end]
order = {"name": a.name, "source_type": "scenes",
         "products": [{"item_ids": ids, "item_type": "PSScene", "product_bundle": "analytic_8b_sr_udm2"}],
         "tools": [{"clip": {"aoi": json.load(open(HERE / "aoi.geojson"))}}, {"file_format": {"format": "COG"}}]}
print(json.dumps(order, indent=1)[:1500]); print(len(ids), "items")
if a.submit:
    r = requests.post("https://api.planet.com/compute/ops/orders/v2", json=order, auth=(os.environ["PL_API_KEY"], ""))
    print(r.status_code, r.text[:800])
    if r.ok: open(HERE / "planet_orders_log.csv", "a").write(f"{r.json()['id']},{a.name},{len(ids)},{r.json().get('created_on')}\n")
