"""Box 4 step 0: prepare the analysis table and run QC.
Outputs (box4_step0/):
  box4_analysis_long.csv   one row per plot x year x target x date x product, with value/change/anomaly views
  clock_check_harmonics.csv, clock_check_irrigation_onset.csv
  dryland2025_depth_response.csv, dryland_profile_20_60.csv
  block_length.csv
Locates files from its own path. No figures."""
import sys, numpy as np, pandas as pd
from pathlib import Path
VER = sys.argv[1] if len(sys.argv) > 1 else "v3"     # v3 = main since 10 Dec 2026 (file clock = UTC); v2 = +3 h shift
from arch.bootstrap import optimal_block_length

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "3_product_agreement" / ("box4_step0" if VER == "v2" else "box4_step0_v3"); OUT.mkdir(exist_ok=True)
V2 = ROOT / "2_water_inputs" / "AquaFuse_Master_Matched_v2_2023-2025.csv"
V3 = ROOT / "2_water_inputs" / "master_v3_utc" / "AquaFuse_Master_Matched_v3_2023-2025.csv"
MASTER = V2 if VER == "v2" else V3
SHIFT_H = 3 if VER == "v2" else 0
RAW = ROOT / "0_data_raw" / "aquaspy_probe_15min_2023-2025.xlsx"
TABS = {"2023 5A Aqua Spy ": ("AquaSpy", 2023), "2023 5D Dryland ": ("Dryland", 2023), "2023 5W Schedualed ": ("Water Schedule", 2023),
        "2024 5A Aqua Spy ": ("AquaSpy", 2024), "2024 5D Dryland": ("Dryland", 2024), "2024 5W Schedualed": ("Water Schedule", 2024),
        "2025 5A Aqua Spy": ("AquaSpy", 2025), "2025 5D Dryland": ("Dryland", 2025), "2025 5W Scheduled": ("Water Schedule", 2025)}
PROD = {"SMAP_L4": "smap_l4_vwc_m3_m3", "ERA5_Land": "era5_land_vwc_m3_m3", "GLDAS_Noah": "gldas_noah_v21_vwc_m3_m3"}
LON = -63.679

# ---------------------------------------------------------------- raw 15-min
raw = {}
for tab, (plot, yr) in TABS.items():
    d = pd.read_excel(RAW, sheet_name=tab)
    d = d.dropna(subset=["Read Timestamp"]).copy()
    d["t"] = pd.to_datetime(d["Read Timestamp"])
    raw[(plot, yr)] = d

# ---------------------------------------------------------------- clock check 1: diurnal harmonics
# Fit T(t) = a + b cos(wt) + c sin(wt) per day (complete days, plausible T). Phase -> hour of max.
# Two depths give the damping depth D = dz / dphi (rad); surface max hour = h(10 cm) - (10/D) * 24/(2pi).
# Solar noon at the site: 12:00 + (-LON/15) h UTC (+/- equation of time, < 0.25 h Jun-Oct) -> 16.25 UTC = 13.25 ADT.
rows = []
w = 2 * np.pi / 24
for (plot, yr), d in raw.items():
    for c, z in (("T01", 10), ("T02", 20)):
        v = pd.to_numeric(d[c], errors="coerce")
        ok = (v > 0) & (v < 45)
        x = pd.DataFrame({"day": d.t[ok].dt.date, "h": d.t[ok].dt.hour + d.t[ok].dt.minute / 60, "v": v[ok]})
        x = x[x.groupby("day").v.transform("size") >= 90]
        X = np.c_[np.ones(len(x)), np.cos(w * x.h), np.sin(w * x.h)]
        # day-specific means handled by demeaning per day
        vm = x.v - x.groupby("day").v.transform("mean")
        b, c_ = np.linalg.lstsq(X[:, 1:], vm.values, rcond=None)[0]
        hmax = (np.degrees(np.arctan2(c_, b)) / 15) % 24
        rows.append(dict(plot=plot, year=yr, sensor=c, depth_cm=z, days=x.day.nunique(), amplitude_C=np.hypot(b, c_), hour_of_max_fileclock=hmax))
h = pd.DataFrame(rows)
p = h.pivot_table(index=["plot", "year"], columns="depth_cm", values=["hour_of_max_fileclock", "amplitude_C"])
res = []
for (plot, yr), r in p.iterrows():
    h10, h20 = r[("hour_of_max_fileclock", 10)], r[("hour_of_max_fileclock", 20)]
    a10, a20 = r[("amplitude_C", 10)], r[("amplitude_C", 20)]
    dphi = (h20 - h10) % 24 * w                      # rad per 10 cm
    D_phase = 10 / dphi if dphi > 0 else np.nan
    D_amp = 10 / np.log(a10 / a20) if a10 > a20 else np.nan
    surf = h10 - (10 / D_phase) / w if np.isfinite(D_phase) else np.nan
    res.append(dict(plot=plot, year=yr, h10_max=h10, h20_max=h20, D_from_phase_cm=D_phase, D_from_amplitude_cm=D_amp,
                    surface_max_fileclock=surf % 24,
                    surface_max_minus_solar_noon_if_ADT=surf - 13.25, surface_max_minus_solar_noon_if_UTC=surf - 16.25))
hc = pd.DataFrame(res); hc.to_csv(OUT / "clock_check_harmonics.csv", index=False)

# ---------------------------------------------------------------- clock check 2: irrigation onset hour
# On logged irrigation days (local date) with < 1 mm rain that day and the day before, find the 15-min step with the
# largest 10 cm increase within [local date 00:00 - 6 h, +30 h] of the file clock, and report its file-clock hour.
m = pd.read_csv(MASTER)
irr = m[(m.target == "shallow") & (m.irrigation_mm > 0)][["date_utc", "year", "treatment", "irrigation_mm", "kensington_rain_utc_day_mm"]]
rain = m[m.target == "shallow"].drop_duplicates("date_utc").set_index("date_utc").kensington_rain_utc_day_mm
on = []
for _, r in irr.iterrows():
    dd = pd.Timestamp(r.date_utc)
    rprev = rain.get((dd - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), np.nan)
    if not (r.kensington_rain_utc_day_mm < 1 and rprev < 1):
        continue
    d = raw[(r.treatment, r.year)]
    s = d.set_index("t").M01.astype(float).sort_index()
    win = s[(s.index >= dd - pd.Timedelta(hours=6)) & (s.index < dd + pd.Timedelta(hours=30))]
    dif = win.diff()
    if dif.notna().sum() < 50:
        continue
    tmax = dif.idxmax()
    on.append(dict(date=r.date_utc, plot=r.treatment, irrigation_mm=r.irrigation_mm, max_step_M01=dif.max(),
                   onset_fileclock=tmax, onset_hour=tmax.hour + tmax.minute / 60, onset_day_offset=(tmax.normalize() - dd).days))
oc = pd.DataFrame(on); oc.to_csv(OUT / "clock_check_irrigation_onset.csv", index=False)

# ---------------------------------------------------------------- 2025 Dryland depth response + 20-60 cm profile
conv = lambda s: 0.157 + 0.00063 * s
prof_alt = []
for (plot, yr), d in raw.items():
    d = d.copy(); d["utc"] = d.t + pd.Timedelta(hours=SHIFT_H); d["date_utc"] = d.utc.dt.strftime("%Y-%m-%d")
    g = d.groupby("date_utc")[[f"M0{i}" for i in range(1, 7)]].mean().apply(conv)
    g["n"] = d.groupby("date_utc").size()
    g["profile_20_60"] = (g.M02 / 2 + g.M03 + g.M04 + g.M05 + g.M06 / 2) / 4
    g["plot"], g["year"] = plot, yr
    prof_alt.append(g.reset_index())
pa = pd.concat(prof_alt); pa.to_csv(OUT / "probe_daily_all_depths.csv", index=False)
# response of each depth to rain events >= 10 mm (sum over d, d+1), change from d-1 to max(d..d+2), per plot-year
rr = m[m.target == "shallow"].drop_duplicates("date_utc")[["date_utc", "kensington_rain_utc_day_mm"]].set_index("date_utc").kensington_rain_utc_day_mm
resp = []
for (plot, yr), g in pa.groupby(["plot", "year"]):
    g = g.set_index("date_utc").sort_index()
    for dte, rmm in rr.items():
        if not dte.startswith(str(yr)) or rmm < 10 or dte not in g.index:
            continue
        i = g.index.get_loc(dte)
        if i == 0:
            continue
        pre = g.iloc[i - 1]; post = g.iloc[i:i + 3]
        for k in range(1, 7):
            c = f"M0{k}"
            resp.append(dict(plot=plot, year=yr, date=dte, rain_mm=rmm, depth_cm=10 * k, rise=post[c].max() - pre[c]))
rp = pd.DataFrame(resp)
summ = rp.groupby(["plot", "year", "depth_cm"]).rise.agg(events="size", median_rise="median", share_rising=lambda x: (x > 0.002).mean()).reset_index()
summ.to_csv(OUT / "rain_response_by_depth.csv", index=False)

# ---------------------------------------------------------------- analysis long table
m["plot"] = m.treatment
m["include_main"] = ~((m.year == 2025) & (m["plot"] == "Dryland") & (m.target == "shallow"))
long = []
for pname, col in PROD.items():
    x = m[["date_utc", "year", "plot", "target", "water_regime", "irrigation_mm", "irrigation_log_status", "kensington_rain_utc_day_mm",
           "eto_mm", "include_main", "aquaspy_vwc_m3_m3", col]].rename(columns={"aquaspy_vwc_m3_m3": "obs", col: "prod", "kensington_rain_utc_day_mm": "rain_mm"})
    x["product"] = pname
    long.append(x)
L = pd.concat(long, ignore_index=True)
L["date"] = pd.to_datetime(L.date_utc)
L = L.sort_values(["product", "plot", "target", "date"]).reset_index(drop=True)
grp = L.groupby(["product", "plot", "target", "year"])
gap = grp.date.diff().dt.days
L["d_obs"] = np.where(gap == 1, grp.obs.diff(), np.nan)
L["d_prod"] = np.where(gap == 1, grp["prod"].diff(), np.nan)
valid = L.obs.notna() & L["prod"].notna()
for c in ("obs", "prod"):
    mu = L[c].where(valid).groupby([L["product"], L["plot"], L.target, L.year]).transform("mean")
    sd = L[c].where(valid).groupby([L["product"], L["plot"], L.target, L.year]).transform("std")
    L[f"a_{c}"] = L[c] - mu
    L[f"z_{c}"] = L[f"a_{c}"] / sd
# ---------------------------------------------------------------- clock variant (sensitivity): v2 main -> no shift from raw; v3 main -> v2 (+3 h)
if VER == "v2":
    alt = []
    for (plot, yr), d in raw.items():
        d = d.copy(); d["date_utc"] = d.t.dt.strftime("%Y-%m-%d")
        g = d.groupby("date_utc")[[f"M0{i}" for i in range(1, 7)]].mean().apply(conv)
        g["n0"] = d.groupby("date_utc").size()
        g["shallow"] = g.M01; g["profile"] = (g.M01 / 2 + g.M02 + g.M03 + g.M04 + g.M05 + g.M06 / 2) / 5
        g = g.reset_index().melt(id_vars=["date_utc", "n0"], value_vars=["shallow", "profile"], var_name="target", value_name="obs_alt")
        g["plot"] = plot
        alt.append(g)
    A = pd.concat(alt)
    A.loc[A.n0 < 76, "obs_alt"] = np.nan          # same completeness rule as the master (>= 76 of 96 readings)
else:
    A = pd.read_csv(V2).rename(columns={"treatment": "plot", "aquaspy_vwc_m3_m3": "obs_alt"})
L = L.merge(A[["date_utc", "plot", "target", "obs_alt"]], on=["date_utc", "plot", "target"], how="left")
L = L.sort_values(["product", "plot", "target", "date"]).reset_index(drop=True)
grp = L.groupby(["product", "plot", "target", "year"])
gap = grp.date.diff().dt.days
L["d_obs_alt"] = np.where(gap == 1, grp.obs_alt.diff(), np.nan)
v0 = L.obs_alt.notna() & L["prod"].notna()
mu0 = L.obs_alt.where(v0).groupby([L["product"], L["plot"], L.target, L.year]).transform("mean")
sd0 = L.obs_alt.where(v0).groupby([L["product"], L["plot"], L.target, L.year]).transform("std")
L["a_obs_alt"] = L.obs_alt - mu0; L["z_obs_alt"] = L.a_obs_alt / sd0
cmp_ = L[L["product"] == "SMAP_L4"].groupby(["plot", "target", "year"]).apply(lambda g: pd.Series(dict(
    n=int((g.obs.notna() & g.obs_alt.notna()).sum()),
    rms_diff_value=np.sqrt(np.nanmean((g.obs - g.obs_alt) ** 2)),
    max_abs_diff_value=np.nanmax(np.abs(g.obs - g.obs_alt)),
    corr_change=pd.concat([g.d_obs, g.d_obs_alt], axis=1).dropna().corr().iloc[0, 1])), include_groups=False).reset_index()
cmp_.to_csv(OUT / "clock_variant_difference.csv", index=False)
print("== main vs alternative-clock probe daily values ==\n", cmp_.round(4).to_string())

L.drop(columns="date").to_csv(OUT / "box4_analysis_long.csv", index=False)

# ---------------------------------------------------------------- block length (Politis-White on anomaly residuals)
bl = []
for (pn, plot, tgt, yr), g in L[L.include_main].groupby(["product", "plot", "target", "year"]):
    r = (g.a_prod - g.a_obs).dropna().values
    rz = (g.z_prod - g.z_obs).dropna().values
    if len(r) < 30:
        continue
    acf1 = np.corrcoef(r[:-1], r[1:])[0, 1]
    ob = optimal_block_length(r)
    bl.append(dict(product=pn, plot=plot, target=tgt, year=yr, n=len(r), lag1_acf_resid=acf1,
                   pw_circular=float(ob["circular"].iloc[0]), pw_stationary=float(ob["stationary"].iloc[0]),
                   pw_circular_z=float(optimal_block_length(rz)["circular"].iloc[0])))
B = pd.DataFrame(bl); B.to_csv(OUT / "block_length.csv", index=False)

print("== clock harmonics ==\n", hc.round(2).to_string())
print("== irrigation onset (file clock) ==\n", oc[["date", "plot", "irrigation_mm", "max_step_M01", "onset_hour", "onset_day_offset"]].round(3).to_string())
print("== rain response by depth ==\n", summ.round(4).to_string())
print("== block length ==\n", B.describe().round(2).to_string())
print(B.groupby("target")[["pw_circular", "pw_circular_z", "lag1_acf_resid"]].median().round(2))
