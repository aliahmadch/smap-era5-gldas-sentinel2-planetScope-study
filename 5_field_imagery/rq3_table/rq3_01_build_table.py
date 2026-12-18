"""RQ3 analysis tables (v1, no modelling, no figures).
A) rq3_ps_plot_day_v1.csv : one row per PlanetScope image x plot (primary RQ3 unit; 89 images x 3 plots).
B) rq3_s2_plot_day_v1.csv : one row per clear Sentinel-2 date x plot inside the probe season (S2 adds SWIR on fewer dates).
Each row joins, for the same UTC day and plot: probe VWC (shallow 10 cm, profile 10-60 cm) from master v3 (main table, UTC clock),
its anomaly (value minus that plot-season mean of all probe days), the three products (same target), Kensington rain
(day, previous 3 d and 7 d sums incl. day), ETo, irrigation (mm, log status, regime). Table A also gets the nearest clear S2 date
within +/-1 day (s2_* columns, s2_lag_days).
Flags: main_analysis_shallow = False for 2025 Dryland 10 cm (excluded from main results; kept for sensitivity);
       ps_all_pixels_usable (UDM2) ; probe present.
Overpass times are ~14:30-15:45 UTC (PS) and ~15:10 UTC (S2); the probe value is the UTC-day mean (same convention as RQ1)."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; RQ3 = HERE.parent; ROOT = RQ3.parent
M = pd.read_csv(ROOT / "2_water_inputs/master_v3_utc/AquaFuse_Master_Matched_v3_2023-2025.csv", parse_dates=["date_utc"])
M["anom"] = M.aquaspy_vwc_m3_m3 - M.groupby(["year", "treatment", "target"]).aquaspy_vwc_m3_m3.transform("mean")
# rain sums need a continuous daily rain series (one value per day; same station for all plots)
R = M.drop_duplicates("date_utc")[["date_utc", "kensington_rain_utc_day_mm"]].set_index("date_utc").asfreq("D")
R["rain_3d_mm"] = R.kensington_rain_utc_day_mm.rolling(3, min_periods=3).sum(); R["rain_7d_mm"] = R.kensington_rain_utc_day_mm.rolling(7, min_periods=7).sum()
val = {"aquaspy_vwc_m3_m3": "probe", "anom": "probe_anom", "smap_l4_vwc_m3_m3": "smap", "era5_land_vwc_m3_m3": "era5", "gldas_noah_v21_vwc_m3_m3": "gldas"}
W = M.pivot_table(index=["date_utc", "treatment"], columns="target", values=list(val), aggfunc="first")
W.columns = [f"{val[v]}_{t}" for v, t in W.columns]; W = W.reset_index()
S = M[M.target == "profile"][["date_utc", "treatment", "year", "kensington_rain_utc_day_mm", "eto_mm", "irrigation_mm", "irrigation_log_status",
                              "water_regime", "probe_day_completeness"]]
W = W.merge(S, on=["date_utc", "treatment"]).merge(R[["rain_3d_mm", "rain_7d_mm"]].reset_index(), on="date_utc", how="left")
W["main_analysis_shallow"] = ~((W.year == 2025) & (W.treatment == "Dryland"))
P = pd.read_csv(RQ3 / "planetscope_extract/ps_plot_daily_v1.csv", parse_dates=["date_utc"])
P = P.rename(columns={c: "ps_" + c for c in P.columns if c not in ("date_utc", "treatment", "season", "treatment_polygon_id")})
P["ps_all_pixels_usable"] = P.ps_n_usable == P.ps_n_pixels_ge50
S2 = pd.read_csv(RQ3 / "sentinel2_extract/s2_plot_daily_v1.csv", parse_dates=["date_utc"])
S2 = S2.rename(columns={c: "s2_" + c for c in S2.columns if c not in ("date_utc", "treatment", "season")})
def nearest(row):
    c = S2[(S2.treatment == row.treatment) & ((S2.date_utc - row.date_utc).abs() <= pd.Timedelta(days=1))]
    if c.empty: return pd.Series(dtype=float)
    c = c.iloc[(c.date_utc - row.date_utc).abs().argsort()].iloc[0]
    s = c.drop(["treatment", "season"]); s["s2_lag_days"] = (c.date_utc - row.date_utc).days; s["s2_date_utc"] = c.date_utc.date(); return s.drop("date_utc")
A = P.merge(W, on=["date_utc", "treatment"], how="left")
A = pd.concat([A, A.apply(nearest, axis=1)], axis=1)
A["probe_present"] = A.probe_profile.notna()
A.sort_values(["date_utc", "treatment"]).to_csv(HERE / "rq3_ps_plot_day_v1.csv", index=False)
B = S2.merge(W, on=["date_utc", "treatment"], how="inner"); B.sort_values(["date_utc", "treatment"]).to_csv(HERE / "rq3_s2_plot_day_v1.csv", index=False)
print("A rows", len(A), "| with probe", A.probe_present.sum(), "| with S2 +/-1d", A.s2_ndvi.notna().sum(), "| B rows (S2 in probe season)", len(B))
print(A.groupby(["season", "treatment"]).agg(n=("probe_present", "size"), probe=("probe_present", "sum"), ps_ok=("ps_all_pixels_usable", "sum")).to_string())
print("A missing probe:", A[~A.probe_present][["date_utc", "treatment"]].astype(str).values.tolist())
