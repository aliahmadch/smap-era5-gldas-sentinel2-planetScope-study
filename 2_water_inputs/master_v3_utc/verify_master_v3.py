"""Independent checks of master v3 (separate code path: openpyxl reads raw cells; per-row recompute)."""
import sys, numpy as np, pandas as pd, openpyxl
from pathlib import Path
from collections import defaultdict
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
v2 = pd.read_csv(ROOT / "2_water_inputs" / "AquaFuse_Master_Matched_v2_2023-2025.csv")
v3 = pd.read_csv(HERE / "AquaFuse_Master_Matched_v3_2023-2025.csv")
res = []
def chk(n, ok, d=""): res.append((n, "PASS" if ok else "FAIL", d))
key = ["date_utc", "treatment", "target"]
chk("1,784 rows, unique keys", len(v3) == 1784 and not v3.duplicated(key).any(), f"{len(v3)} rows")
j = v2.merge(v3, on=key, suffixes=("_2", "_3"))
chk("every v3 row exists in v2", len(j) == len(v3))
same = [c for c in v2.columns if c not in key + ["aquaspy_vwc_m3_m3", "aquaspy_reading_count", "probe_day_completeness", "days_since_previous_probe_day", "shallow_rise_flag"]]
bad = [c for c in same if not ((j[c + "_2"] == j[c + "_3"]) | (j[c + "_2"].isna() & j[c + "_3"].isna())).all()]
chk("all product/rain/irrigation/ETo columns identical to v2", not bad, f"differing: {bad}")
# raw recompute with openpyxl, file clock = UTC
wb = openpyxl.load_workbook(ROOT / "0_data_raw" / "aquaspy_probe_15min_2023-2025.xlsx", read_only=True, data_only=True)
TAB = {"5A": "AquaSpy", "5D": "Dryland", "5W": "Water Schedule"}
acc = defaultdict(lambda: [0, np.zeros(6)])
for ws in wb.worksheets:
    tr = TAB[ws.title.split()[1]]
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0 or row[0] is None: continue
        a = acc[(row[0].strftime("%Y-%m-%d"), tr)]; a[0] += 1; a[1] += np.array(row[2:8], dtype=float)
worst, nbad = 0, 0
for _, r in v3.iterrows():
    n, s = acc[(r.date_utc, r.treatment)]; mv = 0.157 + 0.00063 * s / n
    val = mv[0] if r.target == "shallow" else (mv[0] / 2 + mv[1:5].sum() + mv[5] / 2) / 5
    worst = max(worst, abs(val - r.aquaspy_vwc_m3_m3)); nbad += int(n != r.aquaspy_reading_count)
chk("all 1,784 probe values match openpyxl recompute from raw (no shift)", worst < 1e-12 and nbad == 0, f"max diff {worst:.1e}, count mismatches {nbad}")
d = (j.aquaspy_vwc_m3_m3_3 - j.aquaspy_vwc_m3_m3_2).abs()
chk("v3 - v2 probe difference small (< 0.003 m3/m3)", d.max() < 0.003, f"max {d.max():.4f}, RMS {np.sqrt((d**2).mean()):.5f}")
chk("no unexplained 10 cm rises", (v3.shallow_rise_flag != "rise_unexplained").all())
chk("readings >= 76 on every row", (v3.aquaspy_reading_count >= 76).all())
R = pd.DataFrame(res, columns=["check", "result", "detail"]); R.to_csv(HERE / "verify_master_v3_report.csv", index=False)
print(R.to_string()); sys.exit(0 if (R.result == "PASS").all() else 1)
