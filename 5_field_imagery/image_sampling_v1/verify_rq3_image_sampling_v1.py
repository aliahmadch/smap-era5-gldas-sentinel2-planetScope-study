"""Independent check of rq3_06_image_sampling.py outputs (14 Dec 2026). Recomputes each number by a different route
(selected-scene file instead of the RQ3 table, numpy searchsorted instead of loops, own z) and writes a PASS/FAIL table."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; PSR = ROOT / "5_field_imagery"
res = []
def chk(name, ok): res.append(dict(check=name, result="PASS" if ok else "FAIL"))

DS = pd.read_csv(HERE / "image_day_status_v1.csv", parse_dates=["date"])
SV = pd.read_csv(HERE / "image_sieve_v1.csv"); EV = pd.read_csv(HERE / "image_event_wait_v1.csv", parse_dates=["date"])
FW = pd.read_csv(HERE / "image_fair_weather_v1.csv")
sel = pd.read_csv(PSR / "planet_search" / "planet_selected_all_seasons_v1.csv")
ps = np.array(sorted(pd.to_datetime(sel.acquired.str[:10]).unique()), dtype="datetime64[D]")
s2 = pd.read_csv(PSR / "sentinel2_extract" / "s2_plot_daily_v1.csv", parse_dates=["date_utc"])
win = {2023: ("2023-06-09", "2023-09-21"), 2024: ("2024-06-08", "2024-09-20"), 2025: ("2025-06-29", "2025-10-13")}
s2in = np.array(sorted(d for d in s2.date_utc.unique() if any(pd.Timestamp(a) <= d <= pd.Timestamp(b) for a, b in win.values())),
                dtype="datetime64[D]")
chk("89 used PlanetScope days = selected scenes", (DS.ps_status == "used").sum() == len(ps) == 89)
chk("used days equal the selected-scene dates", set(DS[DS.ps_status == "used"].date.values.astype("datetime64[D]")) == set(ps))
chk("25 in-season Sentinel-2 days from the extraction file", DS.s2_clear.sum() == len(s2in) == 25)
chk("sieve used = 17/37/35", SV[SV.stage == "clear_over_plots_used"].days.tolist() == [17, 37, 35])
chk("statuses partition every season day", DS.groupby("season").size().tolist() == [105, 105, 107])

def nxt(t, S):
    i = np.searchsorted(S, np.datetime64(t, "D")); return np.nan if i == len(S) else int((S[i] - np.datetime64(t, "D")).astype(int))
chk("PlanetScope waits recomputed", all((np.isnan(w) and np.isnan(v)) or w == v for w, v in
                                        zip(EV.wait_planetscope_d, [nxt(t, ps) for t in EV.date])))
chk("Sentinel-2 waits recomputed", all((np.isnan(w) and np.isnan(v)) or w == v for w, v in
                                      zip(EV.wait_sentinel2_d, [nxt(t, s2in) for t in EV.date])))
chk("43 storms and 47 irrigations", (EV.event == "storm").sum() == 43 and (EV.event == "irrigation").sum() == 47)

M = pd.read_csv(ROOT / "2_water_inputs" / "master_v3_utc" / "AquaFuse_Master_Matched_v3_2023-2025.csv", parse_dates=["date_utc"])
P = M[M.target == "profile"]
ok = True
for y in (2023, 2024, 2025):
    p = P[P.year == y]; zs = []
    for t, q in p.groupby("treatment"):
        v = q.aquaspy_vwc_m3_m3.values; zs.append(pd.DataFrame({"d": q.date_utc.values, "z": (v - v.mean()) / v.std(ddof=1)}))
    z = pd.concat(zs); img = z.d.isin(ps.astype("datetime64[ns]"))
    f = FW[(FW.season == str(y))].set_index("group")
    ok &= abs(np.median(z.z) - f.loc["all_probe_days", "z_median"]) < 1e-3 and abs(np.median(z.z[img]) - f.loc["planetscope_days", "z_median"]) < 1e-3
    days = p.drop_duplicates("date_utc"); di = days.date_utc.isin(ps.astype("datetime64[ns]"))
    ok &= abs((days.kensington_rain_utc_day_mm >= 1).mean() - f.loc["all_probe_days", "rain_day_share"]) < 1e-4
    ok &= abs((days[di].kensington_rain_utc_day_mm >= 1).mean() - f.loc["planetscope_days", "rain_day_share"]) < 1e-4
chk("fair-weather medians and rain-day shares recomputed", bool(ok))
R = pd.DataFrame(res); R.to_csv(HERE / "verify_rq3_image_sampling_v1.csv", index=False); print(R.to_string(index=False))
print(f"{(R.result == 'PASS').sum()}/{len(R)} PASS")
