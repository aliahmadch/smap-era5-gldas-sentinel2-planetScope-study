"""Diagnose low ERA5/GLDAS R on the 2023 Dryland plot (master v3). Splits each series into a seasonal part
(15-day centred moving mean) and an event part (remainder); reports R of each part and the season-long linear trend
(in SD units). Output: box4_diag_v3/diag_trend_vs_event.csv"""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
M = pd.read_csv(ROOT / "2_water_inputs" / "master_v3_utc" / "AquaFuse_Master_Matched_v3_2023-2025.csv")
P = {"SMAP_L4": "smap_l4_vwc_m3_m3", "ERA5_Land": "era5_land_vwc_m3_m3", "GLDAS_Noah": "gldas_noah_v21_vwc_m3_m3"}
rows = []
for y in (2023, 2024, 2025):
    for tgt in ("profile", "shallow"):
        g = M[(M.year == y) & (M.target == tgt)]
        pv = g.pivot_table(index="date_utc", columns="treatment", values="aquaspy_vwc_m3_m3")
        pr = g.drop_duplicates("date_utc").set_index("date_utc")[list(P.values())]; pr.columns = list(P)
        D = pv.join(pr)
        for c in ["AquaSpy", "Water Schedule", "Dryland"] + list(P):
            if c not in D or (y == 2025 and c == "Dryland" and tgt == "shallow"): continue
            x = D[c].dropna(); t = np.arange(len(x))
            row = dict(year=y, target=tgt, series=c, n=len(x), trend_sd_units=np.polyfit(t, x.values, 1)[0] * len(t) / x.std())
            if c in ("AquaSpy", "Water Schedule", "Dryland"):
                for p in P:
                    d = D[[c, p]].dropna(); lo = d.rolling(15, center=True, min_periods=8).mean(); hi = d - lo
                    row[f"R_seasonal_{p}"] = lo.corr().iloc[0, 1]; row[f"R_event_{p}"] = hi.corr().iloc[0, 1]
            rows.append(row)
R = pd.DataFrame(rows); R.to_csv(ROOT / "3_product_agreement" / "box4_diag_v3" / "diag_trend_vs_event.csv", index=False)
print(R.round(2).to_string())
