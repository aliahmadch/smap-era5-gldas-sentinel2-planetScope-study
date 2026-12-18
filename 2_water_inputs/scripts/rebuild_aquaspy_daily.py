"""Rebuild AquaSpy daily values (UTC day, +3 h ADT->UTC) from the raw workbook. Writes a per-plot-day table with all 6 depths."""
import sys, pandas as pd, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # repository root
RAW, M1, M2 = ROOT/"0_data_raw", ROOT/"1_products_matched", ROOT/"2_water_inputs"
BIG = RAW/"aquaspy_probe_15min_2023-2025.xlsx"
TABS = {"2023 5A Aqua Spy ":"AquaSpy","2023 5D Dryland ":"Dryland","2023 5W Schedualed ":"Water Schedule",
        "2024 5A Aqua Spy ":"AquaSpy","2024 5D Dryland":"Dryland","2024 5W Schedualed":"Water Schedule",
        "2025 5A Aqua Spy":"AquaSpy","2025 5D Dryland":"Dryland","2025 5W Scheduled":"Water Schedule"}
M = [f"M0{i}" for i in range(1,7)]
out = []
for tab, tr in TABS.items():
    d = pd.read_excel(BIG, sheet_name=tab, usecols=["Read Timestamp"]+M)
    d["utc"] = pd.to_datetime(d["Read Timestamp"]) + pd.Timedelta(hours=3)
    d["date_utc"] = d.utc.dt.strftime("%Y-%m-%d")
    g = d.groupby("date_utc")
    day = g[M].mean().apply(lambda s: 0.157 + 0.00063*s)
    day["n"] = g.size(); day["treatment"] = tr
    out.append(day.reset_index())
r = pd.concat(out)
r["shallow"] = r.M01
r["profile"] = (r.M01/2 + r.M02 + r.M03 + r.M04 + r.M05 + r.M06/2)/5
r.to_csv(sys.argv[1], index=False)
