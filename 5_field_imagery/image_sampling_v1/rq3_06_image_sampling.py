"""RQ3 image sampling v1 (14 Dec 2026). 
Describes WHEN the optical image record samples the season; no model, no new test. Feeds Fig. 9 panels (a), (c), (d), (e).

Outputs (this folder):
  image_day_status_v1.csv   one row per season day: PlanetScope status (used / cloud_or_shadow / unchecked / test_only /
                            no_scene), clear Sentinel-2 day, rain (Kensington, UTC day), logged irrigation (any plot)
  image_sieve_v1.csv        per season: season days -> days with any PS scene -> standard quality -> >= 90 % clear (used)
  image_event_wait_v1.csv   days from each storm end (43, stored storm list) and each logged irrigation plot-day (47) to the
                            next clear PlanetScope day and the next clear Sentinel-2 day (same day = 0)
  image_fair_weather_v1.csv per season and pooled: rain-day share (>= 1 mm) and root-zone probe z (median, quartiles, range
                            covered) on all probe days vs clear PlanetScope days
Rules: PlanetScope selection = standard quality + UDM2 clear >= 90 % over the plots + one scene per day;
'used' days = the 89 dates of rq3_ps_plot_day_v1.csv. Sentinel-2 = the 25 in-season dates of rq3_s2_plot_day_v1.csv.
z = (probe 10-60 cm VWC - plot-season mean) / plot-season SD over the master v3 probe days (profile target).
"""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PSR = ROOT / "5_field_imagery"
SEAS = {2023: ("2023-06-09", "2023-09-21"), 2024: ("2024-06-08", "2024-09-20"), 2025: ("2025-06-29", "2025-10-13")}
RAIN_DAY = 1.0

U = pd.concat([pd.read_csv(PSR / "planet_search" / f) for f in (
    "planet_scenes_coverage_UDM2_part1.csv", "planet_scenes_coverage_UDM2_part2_rest.csv",
    "planet_scenes_coverage_UDM2_part3_unfinished.csv", "planet_scenes_coverage_UDM2_part4_unfinished3.csv")])
U = U.drop_duplicates("id", keep="last")
U["date"] = pd.to_datetime(U.acquired.str[:10])
SEL = pd.read_csv(PSR / "planet_search" / "planet_selected_all_seasons_v1.csv")
R = pd.read_csv(PSR / "rq3_table" / "rq3_ps_plot_day_v1.csv", parse_dates=["date_utc"])
S2 = pd.read_csv(PSR / "rq3_table" / "rq3_s2_plot_day_v1.csv", parse_dates=["date_utc"])
M = pd.read_csv(ROOT / "2_water_inputs" / "master_v3_utc" / "AquaFuse_Master_Matched_v3_2023-2025.csv",
                parse_dates=["date_utc"])
ST = pd.read_csv(ROOT / "3_product_agreement" / "box4_step3_v3" / "rq1_storm_events.csv",
                 parse_dates=["storm_start", "storm_end"]).drop_duplicates(["storm_start", "storm_end"])
PS_USED = sorted(R.date_utc.unique()); S2_USED = sorted(S2.date_utc.unique())
assert len(U) == 323 and len(SEL) == 89 and len(PS_USED) == 89 and len(S2_USED) == 25 and len(ST) == 43

# ---------------------------------------------------------------- day status
P = M[M.target == "profile"].copy()
rain = P.drop_duplicates("date_utc").set_index("date_utc").kensington_rain_utc_day_mm
irr = P[P.irrigation_mm.fillna(0) > 0].groupby("date_utc").treatment.apply(lambda s: ";".join(sorted(s)))
rows = []
for y, (a, b) in SEAS.items():
    for d in pd.date_range(a, b):
        sc = U[U.date == d]; st = sc[sc.quality == "standard"]
        if d in PS_USED: s = "used"
        elif (st.coverage_status == "complete").any(): s = "cloud_or_shadow"
        elif len(st): s = "unchecked"
        elif len(sc): s = "test_only"
        else: s = "no_scene"
        rows.append(dict(season=y, date=d.date(), ps_status=s, ps_scenes=len(sc), s2_clear=d in S2_USED,
                         rain_mm=rain.get(d, np.nan), irrigated_plots=irr.get(d, "")))
DS = pd.DataFrame(rows)
DS.to_csv(HERE / "image_day_status_v1.csv", index=False)

# ---------------------------------------------------------------- sieve
sv = []
for y, (a, b) in SEAS.items():
    d = U[U.season == y]; st = d[d.quality == "standard"]
    n = [len(DS[DS.season == y]), d.date.nunique(), st.date.nunique(),
         st[st.plots_clear_percent >= 90].date.nunique(), int(DS[DS.season == y].s2_clear.sum())]
    assert n[3] == (SEL.season == y).sum() == (DS[DS.season == y].ps_status == "used").sum()
    for k, nm in enumerate(["season_days", "any_planetscope_scene", "standard_quality", "clear_over_plots_used",
                            "sentinel2_clear"]):
        sv.append(dict(season=y, stage_order=k, stage=nm, days=n[k], scenes=len(d) if k == 1 else (len(st) if k == 2 else np.nan)))
    gaps = np.diff([pd.Timestamp(t) for t in PS_USED if t.year == y]).astype("timedelta64[D]").astype(int)
    sv.append(dict(season=y, stage_order=9, stage="longest_gap_between_used_days", days=int(gaps.max()), scenes=np.nan))
pd.DataFrame(sv).to_csv(HERE / "image_sieve_v1.csv", index=False)

# ---------------------------------------------------------------- waiting time
def wait(t, S):
    f = [x for x in S if x >= t]
    return (f[0] - t).days if f else np.nan
ev = [dict(event="storm", season=r.storm_end.year, date=r.storm_end.date(), plot="all", rain_mm=round(r.rain_mm, 1),
           wait_planetscope_d=wait(r.storm_end, PS_USED), wait_sentinel2_d=wait(r.storm_end, S2_USED)) for r in ST.itertuples()]
IR = P[P.irrigation_mm.fillna(0) > 0][["date_utc", "treatment", "year", "irrigation_mm"]].drop_duplicates(["date_utc", "treatment"])
assert len(IR) == 47
ev += [dict(event="irrigation", season=r.year, date=r.date_utc.date(), plot=r.treatment, rain_mm=np.nan,
            wait_planetscope_d=wait(r.date_utc, PS_USED), wait_sentinel2_d=wait(r.date_utc, S2_USED)) for r in IR.itertuples()]
EV = pd.DataFrame(ev); EV.to_csv(HERE / "image_event_wait_v1.csv", index=False)

# ---------------------------------------------------------------- fair-weather sampling
g = P.groupby(["year", "treatment"]).aquaspy_vwc_m3_m3
P["z"] = (P.aquaspy_vwc_m3_m3 - g.transform("mean")) / g.transform("std")
P["ps_day"] = P.date_utc.isin(PS_USED)
fw = []
for y in list(SEAS) + ["all"]:
    p = P if y == "all" else P[P.year == y]
    days = p.drop_duplicates("date_utc")
    for grp, q, dq in (("all_probe_days", p, days), ("planetscope_days", p[p.ps_day], days[days.ps_day])):
        rng = (q.aquaspy_vwc_m3_m3.max() - q.aquaspy_vwc_m3_m3.min()) / (p.aquaspy_vwc_m3_m3.max() - p.aquaspy_vwc_m3_m3.min()) \
            if y != "all" else np.nan
        fw.append(dict(season=y, group=grp, n_days=len(dq), n_plot_days=int(q.z.notna().sum()),
                       rain_day_share=round(float((dq.kensington_rain_utc_day_mm >= RAIN_DAY).mean()), 4),
                       z_median=round(float(q.z.median()), 3), z_q25=round(float(q.z.quantile(0.25)), 3),
                       z_q75=round(float(q.z.quantile(0.75)), 3), range_covered=round(float(rng), 3) if y != "all" else np.nan))
pd.DataFrame(fw).to_csv(HERE / "image_fair_weather_v1.csv", index=False)
P[["date_utc", "year", "treatment", "aquaspy_vwc_m3_m3", "z", "ps_day", "kensington_rain_utc_day_mm"]].to_csv(
    HERE / "image_probe_days_v1.csv", index=False)
print(pd.DataFrame(sv).pivot(index="stage", columns="season", values="days"))
print(DS.groupby(["season", "ps_status"]).size().unstack(fill_value=0))
print(pd.DataFrame(fw))
