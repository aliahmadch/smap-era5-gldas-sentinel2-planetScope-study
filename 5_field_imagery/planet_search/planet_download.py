"""Poll Planet orders, download delivered files to planetscope_raw/<label>_<order_id>/, flat. Key from env PL_API_KEY.
Usage: python planet_download.py <label>=<order_id> [...]   (waits up to MAX_S seconds, default 540)"""
import os, sys, time, requests
from pathlib import Path
HERE = Path(__file__).resolve().parent; RAW = HERE.parent / "planetscope_raw"
S = requests.Session(); S.auth = (os.environ["PL_API_KEY"], "")
todo = dict(a.split("=") for a in sys.argv[1:]); t0 = time.time()
while todo and time.time() - t0 < float(os.environ.get("MAX_S", 540)):
    for lab, oid in list(todo.items()):
        d = S.get(f"https://api.planet.com/compute/ops/orders/v2/{oid}", timeout=60).json()
        if d["state"] in ("queued", "running"): continue
        out = RAW / f"{lab}_{oid}"; out.mkdir(parents=True, exist_ok=True); n = bad = 0
        for r in d["_links"].get("results", []):
            f = out / Path(r["name"]).name
            if f.exists() and f.stat().st_size > 0: continue
            g = S.get(r["location"], timeout=300, allow_redirects=True)
            if g.ok: f.write_bytes(g.content); n += 1
            else: bad += 1; print(lab, "download failed", g.status_code, g.text[:200])
        print(lab, d["state"], d.get("last_message"), "downloaded", n, "failed", bad, flush=True); del todo[lab]
    if todo: time.sleep(15)
for lab, oid in todo.items(): print(lab, "still processing", oid)
