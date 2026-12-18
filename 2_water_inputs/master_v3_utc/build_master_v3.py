"""Build AquaFuse master v3 = master v2 with the probe clock taken as UTC (no +3 h shift). Decision of 10 Dec 2026.
Evidence: Supplement S1-S2 (soil-temperature harmonics, product change agreement, irrigation onset).
Inputs (read-only): master v2, raw AquaSpy workbook. v1 and v2 are not modified.
Changes vs v2: aquaspy_vwc_m3_m3 and aquaspy_reading_count recomputed (file clock = UTC); days with < 76 readings dropped
(same rule as v1/v2); probe_day_completeness, days_since_previous_probe_day, shallow_rise_flag recomputed with v2's rules.
All product, rain, irrigation and ETo columns are copied unchanged (they are already on UTC / local calendar days).
Adds column probe_clock = 'file_clock_is_UTC_no_shift'."""
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
V2 = ROOT / "2_water_inputs" / "AquaFuse_Master_Matched_v2_2023-2025.csv"
RAW = ROOT / "0_data_raw" / "aquaspy_probe_15min_2023-2025.xlsx"
TABS = {"2023 5A Aqua Spy ": "AquaSpy", "2023 5D Dryland ": "Dryland", "2023 5W Schedualed ": "Water Schedule",
        "2024 5A Aqua Spy ": "AquaSpy", "2024 5D Dryland": "Dryland", "2024 5W Schedualed": "Water Schedule",
        "2025 5A Aqua Spy": "AquaSpy", "2025 5D Dryland": "Dryland", "2025 5W Scheduled": "Water Schedule"}
M = [f"M0{i}" for i in range(1, 7)]
out = []
for tab, tr in TABS.items():
    d = pd.read_excel(RAW, sheet_name=tab, usecols=["Read Timestamp"] + M).dropna(subset=["Read Timestamp"])
    d["date_utc"] = pd.to_datetime(d["Read Timestamp"]).dt.strftime("%Y-%m-%d")      # no shift
    g = d.groupby("date_utc"); day = g[M].mean().apply(lambda s: 0.157 + 0.00063 * s)
    day["n"] = g.size(); day["treatment"] = tr
    out.append(day.reset_index())
r = pd.concat(out)
r["shallow"] = r.M01
r["profile"] = (r.M01 / 2 + r.M02 + r.M03 + r.M04 + r.M05 + r.M06 / 2) / 5
r = r.melt(id_vars=["date_utc", "treatment", "n"], value_vars=["shallow", "profile"], var_name="target", value_name="vwc_v3")

m = pd.read_csv(V2)
m = m.merge(r, on=["date_utc", "treatment", "target"], how="left")
dropped = m[m.n.fillna(0) < 76][["date_utc", "treatment", "target", "aquaspy_reading_count", "n"]]
m = m[m.n >= 76].copy()
m["aquaspy_vwc_m3_m3"] = m.vwc_v3; m["aquaspy_reading_count"] = m.n.astype(int)
m = m.drop(columns=["vwc_v3", "n", "days_since_previous_probe_day", "shallow_rise_flag"])
m["probe_day_completeness"] = np.where(m.aquaspy_reading_count >= 96, "complete_96", "partial_76_95")

# rise flag, v2 rules: 10 cm rise > 0.002 m3/m3 day-on-day with < 1 mm rain over d-1 and d
sh = m[m.target == "shallow"].copy(); sh["date"] = pd.to_datetime(sh.date_utc)
sh = sh.sort_values(["treatment", "date"])
sh["gap_days"] = sh.groupby(["treatment", "year"]).date.diff().dt.days
sh["d_shallow"] = sh.groupby(["treatment", "year"]).aquaspy_vwc_m3_m3.diff()
rain = m[m.target == "shallow"].drop_duplicates("date_utc").assign(date=lambda x: pd.to_datetime(x.date_utc)).set_index("date").kensington_rain_utc_day_mm
irr = sh.set_index(["treatment", "date"]).irrigation_mm
def wet(row):
    d0, d1 = row.date, row.date - pd.Timedelta(days=1)
    return rain.get(d0, 0) + rain.get(d1, 0), irr.get((row.treatment, d0), 0) + irr.get((row.treatment, d1), 0)
w = sh.apply(wet, axis=1, result_type="expand"); sh["rain_2d"], sh["irr_2d"] = w[0], w[1]
cond = (sh.gap_days == 1) & (sh.d_shallow > 0.002) & (sh.rain_2d < 1)
sh["shallow_rise_flag"] = np.select([cond & (sh.irrigation_log_status == "no_log_2023"), cond & (sh.irr_2d.fillna(0) == 0), cond],
                                    ["rise_no_rain_irrigation_unknown", "rise_unexplained", "rise_explained_by_irrigation"], "none")
sh.loc[sh.gap_days.isna() | (sh.gap_days > 1), "shallow_rise_flag"] = "previous_day_missing"
m = m.merge(sh[["date_utc", "treatment", "gap_days", "shallow_rise_flag"]].rename(columns={"gap_days": "days_since_previous_probe_day"}),
            on=["date_utc", "treatment"], how="left")
m["probe_clock"] = "file_clock_is_UTC_no_shift"
cols = list(pd.read_csv(V2, nrows=0).columns) + ["probe_clock"]
m = m[cols].sort_values(["date_utc", "treatment_polygon_id", "target"], key=lambda s: s if s.name != "target" else s.map({"shallow": 0, "profile": 1}))
m.to_csv(HERE / "AquaFuse_Master_Matched_v3_2023-2025.csv", index=False)
dropped.to_csv(HERE / "AquaFuse_Master_v3_dropped_rows.csv", index=False)
print(len(m), "rows;", len(dropped), "rows dropped (< 76 readings without shift)")
print(m[m.target == "shallow"].shallow_rise_flag.value_counts())
