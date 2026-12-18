"""Independent checks of rq3_09_canopy_sign.py outputs (14 Dec 2026). Recomputes from the raw tables with separate code."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
HERE = Path(__file__).resolve().parent; RQ3 = HERE.parent; ROOT = RQ3.parent
Rg = pd.read_csv(HERE / "canopy_sign_regime_v1.csv"); Gp = pd.read_csv(HERE / "canopy_sign_gaps_v1.csv", parse_dates=["date_utc"])
Sr = pd.read_csv(HERE / "canopy_sign_scale_R_v1.csv"); Sl = pd.read_csv(HERE / "canopy_sign_slopes_v1.csv")
Rb = pd.read_csv(RQ3 / "rq3_models_v1/rq3_robustness_v1.csv"); C = pd.read_csv(RQ3 / "model_drivers_v1/model_drivers_contrib_v1.csv", parse_dates=["date_utc"])
T = pd.read_csv(RQ3 / "rq3_table/rq3_ps_plot_day_v1.csv", parse_dates=["date_utc"])
M = pd.read_csv(ROOT / "2_water_inputs/master_v3_utc/AquaFuse_Master_Matched_v3_2023-2025.csv", parse_dates=["date_utc"])
res = []
def chk(name, ok, detail=""): res.append(dict(check=name, result="PASS" if ok else "FAIL", detail=detail)); print(("PASS " if ok else "FAIL ") + name, detail)
# 1 regime sums by independent filter on dates
m = M[(M.target == "profile") & (M.date_utc >= M.date_utc.dt.year.astype(str).radd("").pipe(lambda y: pd.to_datetime(y + "-07-01"))) & (M.date_utc <= pd.to_datetime(M.date_utc.dt.year.astype(str) + "-09-15"))]
g = m.groupby(["year", "treatment"]).agg(rain=("kensington_rain_utc_day_mm", "sum"), eto=("eto_mm", "sum"), irr=("irrigation_mm", "sum")).reset_index()
J = Rg.merge(g, left_on=["season", "plot"], right_on=["year", "treatment"])
chk("N1 rain, ETo sums 1 Jul-15 Sep recomputed", np.allclose(J.rain_mm, J.rain.round(1)) and np.allclose(J.eto_mm, J.eto.round(1)), f"rain {sorted(J.rain_mm.unique())}")
ok = J[J.irrigation_log_status != "no_log_2023"]; chk("N1 irrigation sums recomputed; 2023 irrigated plots missing, not zero",
    np.allclose(ok.irrigation_mm, ok.irr.round(1)) and J[(J.season == 2023) & (J["plot"] != "Dryland")].irrigation_mm.isna().all())
# 2 complete dates and gaps
U = T[T.ps_all_pixels_usable & T.probe_present & T.probe_profile.notna()]
U = U[U.groupby("date_utc").treatment.transform("nunique") == 3]
chk("complete dates 16/35/24", Gp.groupby("season").size().tolist() == [16, 35, 24] == U.groupby(U.date_utc.dt.year).date_utc.nunique().tolist())
v = U.set_index(["date_utc", "treatment"]).ps_ndvi_mean.unstack(); gap = (v.AquaSpy + v["Water Schedule"]) / 2 - v.Dryland
chk("NDVI gap recomputed", np.allclose(gap.values, Gp.set_index("date_utc").ndvi_gap.loc[gap.index].values), f"season means {Gp.groupby('season').ndvi_gap.mean().round(3).tolist()}")
# 3 raw between-plot R equals stored rq3_robustness_v1
st = Rb[(Rb.check == "irrigated_minus_dryland_R") & Rb.what.str.startswith("ps_ndvi_mean")].copy(); st["season"] = st.what.str[-4:].astype(int)
mine = Sr[(Sr.target == "profile") & (Sr.scale == "between plots")].set_index("season").R.round(3)
chk("between-plot R reproduces stored rq3_robustness_v1", all(abs(mine[s] - r) < 1e-9 for s, r in zip(st.season, st.value)), str(mine.tolist()))
# 4 within-plot season R via scipy
A = T[T.ps_all_pixels_usable & T.probe_present].copy()
for c in ["ps_ndvi_mean"]: A[c + "_a"] = A[c] - A.groupby(["season", "treatment"])[c].transform("mean")
bad = []
for tg in ["profile", "shallow"]:
    for s, q in A.dropna(subset=[f"probe_anom_{tg}"]).groupby("season"):
        r = stats.pearsonr(q.ps_ndvi_mean_a, q[f"probe_anom_{tg}"])[0]; x = Sr[(Sr.target == tg) & (Sr.season == s) & (Sr.scale == "season")].R.iloc[0]
        if abs(r - x) > 1e-9: bad.append((tg, s, r, x))
chk("within-plot season R recomputed (scipy)", not bad, str(bad))
# 5 trend-removed R via statsmodels-free OLS on polynomial
bad = []
for tg in ["profile", "shallow"]:
    e1, e2, ss = [], [], []
    for (s, t), q in A.dropna(subset=[f"probe_anom_{tg}"]).groupby(["season", "treatment"]):
        d = q.date_utc.dt.dayofyear.values.astype(float)
        e1 += list(q.ps_ndvi_mean.values - np.polyval(np.polyfit(d, q.ps_ndvi_mean.values, 2), d)); e2 += list(q[f"probe_anom_{tg}"].values - np.polyval(np.polyfit(d, q[f"probe_anom_{tg}"].values, 2), d)); ss += [s] * len(q)
    E = pd.DataFrame(dict(a=e1, b=e2, s=ss))
    for s, q in E.groupby("s"):
        x = Sr[(Sr.target == tg) & (Sr.season == s) & (Sr.scale == "season, trend removed")].R.iloc[0]
        if abs(stats.pearsonr(q.a, q.b)[0] - x) > 1e-6: bad.append((tg, s))
chk("trend-removed R recomputed (np.polyfit degree 2)", not bad, str(bad))
# 6 short changes: pairs <= 4 days, same plot and season
bad = []
for tg in ["profile", "shallow"]:
    q0 = A.dropna(subset=[f"probe_anom_{tg}"]).sort_values("date_utc")
    rows = []
    for (s, t), q in q0.groupby(["season", "treatment"]):
        q = q.reset_index(drop=True)
        for i in range(1, len(q)):
            if (q.date_utc[i] - q.date_utc[i - 1]).days <= 4: rows.append((s, q.ps_ndvi_mean[i] - q.ps_ndvi_mean[i - 1], q[f"probe_anom_{tg}"][i] - q[f"probe_anom_{tg}"][i - 1]))
    P = pd.DataFrame(rows, columns=["s", "dn", "dy"])
    for s, q in P.groupby("s"):
        x = Sr[(Sr.target == tg) & (Sr.season == s) & (Sr.scale == "change within 4 days")]
        if len(q) != x.n.iloc[0] or abs(stats.pearsonr(q.dn, q.dy)[0] - x.R.iloc[0]) > 1e-9: bad.append((tg, s))
chk("4-day change pairs and R recomputed by explicit loop", not bad, str(bad))
# 7 CIs contain estimates
chk("every 95 % CI contains its estimate", ((Sr.R_lo <= Sr.R) & (Sr.R <= Sr.R_hi)).all() and ((Sl.lo <= Sl.slope_pct_per_0p1_ndvi) & (Sl.slope_pct_per_0p1_ndvi <= Sl.hi)).all())
# 8 ci_excludes_0 flag consistent
chk("CI-excludes-0 flag consistent", (Sr.ci_excludes_0 == ((Sr.R_lo > 0) | (Sr.R_hi < 0))).all(), f"{int(Sr.ci_excludes_0.sum())} of {len(Sr)}")
# 9 contributions additive and PlanetScope sum
grp = ["seasonality", "products", "rain_ETo", "PS_indices", "PS_index_anomalies", "PS_bands", "intercept"]
chk("ridge contributions add to the stored prediction", np.allclose(C[grp].sum(axis=1), C.pred, atol=1e-12), f"max |diff| {np.abs(C[grp].sum(axis=1) - C.pred).max():.1e}")
# 10 slopes recomputed with scipy linregress
C["d"] = C.date_utc.dt.normalize(); A["d"] = A.date_utc.dt.normalize()
K = C.merge(A[["d", "treatment", "ps_ndvi_mean_a"]], on=["d", "treatment"]); K["PS"] = K.PS_indices + K.PS_index_anomalies + K.PS_bands
bad = []
for (tg, s), q in K.groupby(["target", "season"]):
    for what, col in [("observed", "obs"), ("model (PlanetScope contribution)", "PS")]:
        x = Sl[(Sl.target == tg) & (Sl.season == s) & (Sl.what == what)].slope_pct_per_0p1_ndvi.iloc[0]
        if abs(stats.linregress(q.ps_ndvi_mean_a, q[col]).slope * 10 - x) > 1e-9: bad.append((tg, s, what))
chk("slopes recomputed (scipy linregress)", not bad and len(K) == len(C), str(bad))
# 11 observed in contributions = probe anomaly of the table
K2 = C.merge(A[["d", "treatment", "probe_anom_profile", "probe_anom_shallow"]], on=["d", "treatment"])
chk("observed anomaly in contributions equals probe anomaly", all(np.allclose(q.obs, q[f"probe_anom_{t}"]) for t, q in K2.groupby("target")))
# 12 sample sizes
chk("scale rows: 2 depths x 3 seasons x 5 scales", len(Sr) == 30 and Sr.groupby(["target", "season"]).size().eq(5).all())
pd.DataFrame(res).to_csv(HERE / "verify_rq3_canopy_sign_v1.csv", index=False)
print(f"{sum(r['result'] == 'PASS' for r in res)}/{len(res)} PASS")
