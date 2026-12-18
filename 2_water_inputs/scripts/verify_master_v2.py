"""Independent checks of master v2 against v1 and the raw trial weather workbook (written separately from the build script)."""
import openpyxl, pandas as pd, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # repository root
RAW, M1, M2 = ROOT/"0_data_raw", ROOT/"1_products_matched", ROOT/"2_water_inputs"
v1 = pd.read_csv(M1/"AquaFuse_Master_Matched_2023-2025.csv")
v2 = pd.read_csv(M2/"AquaFuse_Master_Matched_v2_2023-2025.csv")
ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg)
ok(len(v2) == len(v1) == 1794, f"row count {len(v2)}")
ok(not v2.duplicated(["date_utc", "treatment", "target"]).any(), "keys unique")
ok(v1.equals(v2[v1.columns]), "all 21 v1 columns identical in v2")
# irrigation, read raw cells again independently
wb = openpyxl.load_workbook(RAW/"weather_irrigation_daily_2023-2025.xlsx", data_only=True)
raw = {}
for yr, name in ((2024, "2024 Weather data Summerside PE"), (2025, "2025 Weather data Summeside PE")):
    ws = wb[name]
    hdr = [c.value for c in ws[10]]
    ia, isch = hdr.index("Irrigation Aqua Spy  (mm)"), hdr.index("Irrigation Scheduling (mm)")
    for row in ws.iter_rows(min_row=11, values_only=True):
        if hasattr(row[1], "month"):
            k = f"{yr}-{row[1].month:02d}-{row[1].day:02d}"
            raw[(k, "AquaSpy")] = row[ia] or 0
            raw[(k, "Water Schedule")] = row[isch] or 0
bad = 0; n = 0
for _, r in v2[v2.year.isin([2024, 2025]) & v2.treatment.ne("Dryland")].iterrows():
    n += 1
    if not np.isclose(r.irrigation_mm, raw.get((r.date_utc, r.treatment), 0)): bad += 1
ok(bad == 0, f"irrigation equals raw cell on all {n} irrigated 2024-25 rows")
ok((v2[v2.treatment == "Dryland"].irrigation_mm == 0).all(), "Dryland irrigation = 0 everywhere")
ok(v2[(v2.year == 2023) & v2.treatment.ne("Dryland")].irrigation_mm.isna().all(), "2023 irrigated plots left blank (no log)")
ok((v2.groupby(["date_utc", "treatment"]).irrigation_mm.nunique(dropna=False) == 1).all(), "shallow and profile rows carry the same irrigation")
# ETo
s2 = {f"{r[0]:%Y-%m-%d}": r for r in list(wb["Sheet2"].iter_rows(values_only=True))[1:] if r[0]}
e_bad = sum(1 for _, r in v2.iterrows() if not pd.isna(r.eto_mm) and not np.isclose(r.eto_mm, s2[r.date_utc][5]))
ok(e_bad == 0, "ETo equals Sheet2 cell on every non-missing row")
miss = v2[v2.eto_mm.isna()].date_utc.unique()
ok(all(s2[d][1] == 0 and s2[d][2] == 0 for d in miss), f"the {len(miss)} missing ETo dates are the zero-filled blank days in the source: {list(miss)}")
# irrigation vs probe response (event validity check)
sh = v2[v2.target == "shallow"].copy(); sh["date"] = pd.to_datetime(sh.date_utc)
p = sh.pivot_table(index="date", columns="treatment", values="aquaspy_vwc_m3_m3")
for yr in (2024, 2025):
    ev = sh[(sh.year == yr) & (sh.irrigation_mm > 0)]
    res, base = [], []
    for _, e in ev.iterrows():
        a, b = e.date - pd.Timedelta(days=1), e.date + pd.Timedelta(days=1)
        if a in p.index and b in p.index and not np.isnan(p.loc[b, e.treatment] - p.loc[a, e.treatment]):
            res.append(p.loc[b, e.treatment] - p.loc[a, e.treatment])
    non = sh[(sh.year == yr) & sh.treatment.ne("Dryland") & (sh.irrigation_mm == 0)]
    for _, e in non.iterrows():
        a, b = e.date - pd.Timedelta(days=1), e.date + pd.Timedelta(days=1)
        if a in p.index and b in p.index: base.append(p.loc[b, e.treatment] - p.loc[a, e.treatment])
    res, base = np.array(res), np.array([x for x in base if not np.isnan(x)])
    print(f"INFO {yr}: 10 cm change d-1 -> d+1 on irrigation days: rose on {(res>0).sum()}/{len(res)} (median {np.median(res):+.4f});"
          f" on non-irrigation days rose on {(base>0).mean():.0%} (median {np.median(base):+.4f})")
