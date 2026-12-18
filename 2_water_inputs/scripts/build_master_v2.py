"""Build AquaFuse master v2: v1 + irrigation, water regime, ETo and probe quality flags.
Inputs (read-only): 1_products_matched/AquaFuse_Master_Matched_2023-2025.csv, 0_data_raw/weather_irrigation_daily_2023-2025.xlsx
Outputs (in 2_water_inputs/): AquaFuse_Master_Matched_v2_2023-2025.csv, AquaFuse_Master_v2_summary.csv, AquaFuse_Master_v2_irrigation_events.csv
"""
import openpyxl, pandas as pd, numpy as np

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # repository root
RAW, M1, M2 = ROOT/"0_data_raw", ROOT/"1_products_matched", ROOT/"2_water_inputs"
V1 = M1/"AquaFuse_Master_Matched_2023-2025.csv"
WXFILE = RAW/"weather_irrigation_daily_2023-2025.xlsx"
wb = openpyxl.load_workbook(WXFILE, data_only=True)

# ---------- irrigation (2024 and 2025 sheets; their DATE cells carry year 2023 by mistake, month/day are used) ----------
SHEETS = {2024: "2024 Weather data Summerside PE", 2025: "2025 Weather data Summeside PE"}
ev = []
for yr, name in SHEETS.items():
    for r in list(wb[name].iter_rows(values_only=True))[10:]:
        d = r[1]
        if not hasattr(d, "month"):
            continue
        for tr, v in (("AquaSpy", r[7]), ("Water Schedule", r[8])):
            if isinstance(v, (int, float)) and v > 0:
                ev.append({"date_local": pd.Timestamp(yr, d.month, d.day).strftime("%Y-%m-%d"),
                           "treatment": tr, "irrigation_mm": float(v), "source_sheet": name})
ev = pd.DataFrame(ev).sort_values(["date_local", "treatment"])
assert not ev.duplicated(["date_local", "treatment"]).any()

# ---------- ETo (Sheet2: consolidated daily weather with real dates) ----------
s2 = pd.DataFrame(list(wb["Sheet2"].iter_rows(values_only=True))[1:],
                  columns=["date", "tmax", "tmin", "tmean", "rain", "eto"])
s2["date"] = pd.to_datetime(s2.date)
s2 = s2[~s2.date.duplicated(keep="first")]          # one duplicated 2023-09-30 row (typo for 10-30, outside study dates)
blank = (s2.tmax == 0) & (s2.tmin == 0) & (s2.tmean == 0)   # days missing in the source sheets were filled with 0
s2.loc[blank, "eto"] = np.nan
eto = s2.set_index(s2.date.dt.strftime("%Y-%m-%d")).eto

# ---------- assemble ----------
m = pd.read_csv(V1)
m = m.merge(ev[["date_local", "treatment", "irrigation_mm"]].rename(columns={"date_local": "date_utc"}),
            on=["date_utc", "treatment"], how="left")
irrigated = m.treatment.isin(["AquaSpy", "Water Schedule"])
m["water_regime"] = np.where(irrigated, "irrigated", "rainfed")
m.loc[~irrigated, "irrigation_mm"] = 0.0
m.loc[irrigated & m.year.isin([2024, 2025]), "irrigation_mm"] = m.loc[irrigated & m.year.isin([2024, 2025]), "irrigation_mm"].fillna(0.0)
m["irrigation_log_status"] = np.select(
    [~irrigated, m.year.isin([2024, 2025])], ["not_irrigated", "logged"], "no_log_2023")
m["eto_mm"] = m.date_utc.map(eto)
m["eto_source"] = np.where(m.eto_mm.notna(), "trial weather file Sheet2 (Summerside daily; method not stated)", "missing_in_source")

# ---------- probe quality flags ----------
m["probe_day_completeness"] = np.where(m.aquaspy_reading_count >= 96, "complete_96", "partial_76_95")
sh = m[m.target == "shallow"].copy()
sh["date"] = pd.to_datetime(sh.date_utc)
sh = sh.sort_values(["treatment", "date"])
sh["gap_days"] = sh.groupby(["treatment", "year"]).date.diff().dt.days
sh["d_shallow"] = sh.groupby(["treatment", "year"]).aquaspy_vwc_m3_m3.diff()
rain = sh.drop_duplicates("date").set_index("date").kensington_rain_utc_day_mm
irr = sh.set_index(["treatment", "date"]).irrigation_mm
def wet_input(row):
    d0, d1 = row.date, row.date - pd.Timedelta(days=1)
    r = rain.get(d0, 0) + rain.get(d1, 0)
    i = irr.get((row.treatment, d0), 0) + irr.get((row.treatment, d1), 0)
    return r, i
wi = sh.apply(wet_input, axis=1, result_type="expand"); sh["rain_2d"], sh["irr_2d"] = wi[0], wi[1]
THR = 0.002
cond = (sh.gap_days == 1) & (sh.d_shallow > THR) & (sh.rain_2d < 1)
sh["shallow_rise_flag"] = np.select(
    [cond & (sh.irrigation_log_status == "no_log_2023"), cond & (sh.irr_2d.fillna(0) == 0), cond],
    ["rise_no_rain_irrigation_unknown", "rise_unexplained", "rise_explained_by_irrigation"], "none")
sh.loc[sh.gap_days.isna() | (sh.gap_days > 1), "shallow_rise_flag"] = "previous_day_missing"
m = m.merge(sh[["date_utc", "treatment", "gap_days", "shallow_rise_flag"]].rename(columns={"gap_days": "days_since_previous_probe_day"}),
            on=["date_utc", "treatment"], how="left")

m.to_csv(M2/"AquaFuse_Master_Matched_v2_2023-2025.csv", index=False)
ev.to_csv(M2/"AquaFuse_Master_v2_irrigation_events.csv", index=False)

# ---------- summary ----------
pd_ = m[m.target == "shallow"]
summ = pd_.groupby(["year", "treatment"]).agg(
    probe_days=("date_utc", "size"),
    complete_days=("probe_day_completeness", lambda s: (s == "complete_96").sum()),
    rain_days_ge1mm=("kensington_rain_utc_day_mm", lambda s: (s >= 1).sum()),
    rain_total_mm=("kensington_rain_utc_day_mm", "sum"),
    irrigation_events_on_probe_days=("irrigation_mm", lambda s: (s > 0).sum()),
    irrigation_total_mm=("irrigation_mm", "sum"),
    eto_days=("eto_mm", lambda s: s.notna().sum()),
    eto_total_mm=("eto_mm", "sum"),
    rises_unexplained=("shallow_rise_flag", lambda s: (s == "rise_unexplained").sum()),
    rises_no_rain_irr_unknown=("shallow_rise_flag", lambda s: (s == "rise_no_rain_irrigation_unknown").sum()),
).reset_index()
summ.loc[summ.treatment.ne("Dryland") & summ.year.eq(2023), ["irrigation_events_on_probe_days", "irrigation_total_mm"]] = np.nan
summ.round(1).to_csv(M2/"AquaFuse_Master_v2_summary.csv", index=False)
print(summ.round(1).to_string())
print("events total", len(ev), "events outside probe days:", len(ev) - (m[(m.target=="shallow")].irrigation_mm > 0).sum())
