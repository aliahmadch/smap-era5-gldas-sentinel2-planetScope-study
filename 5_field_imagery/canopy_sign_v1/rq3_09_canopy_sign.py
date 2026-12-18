"""RQ3 canopy sign v1 (14 Dec 2026; analyses N1-N4). No figures.
Is the sign linking canopy greenness (PlanetScope NDVI) and probe soil moisture fixed? Uses EXACTLY the joined table of
rq3_02_models.py (its setup block is executed, not copied), master v3 and model_drivers_v1/model_drivers_contrib_v1.csv.
N1 regime: rain, ETo and irrigation sums 1 Jul-15 Sep (window shared by all three image records) per season and plot; 2023 irrigation
   is not logged (no_log_2023) and is left missing, never zero.
N2 between plots: on dates with all three plots, irrigated mean minus Dryland gap of NDVI and of probe VWC level (root zone, 10 cm);
   Pearson R within season, raw (reproduces rq3_robustness_v1 irrigated_minus_dryland_R) and after removing a quadratic date trend.
N3 within plot: NDVI vs probe anomaly pooled over plots per season at three time scales: season (plot-season anomalies), season with a
   quadratic date trend removed per plot-season, and changes between consecutive images of a plot <= 4 days apart.
N4 response to greening: slope of the observed probe anomaly and of the held-out (LOYO) M2 ridge PlanetScope contribution (bands +
   indices + index anomalies, exact ridge terms) on the NDVI anomaly, % VWC per +0.1 NDVI anomaly.
Uncertainty: 95 % percentile CI, dates resampled with replacement within season (cluster = image date), 2,000 repeats, seed 20261211.
Outputs (this folder): canopy_sign_regime_v1.csv, canopy_sign_gaps_v1.csv, canopy_sign_scale_R_v1.csv, canopy_sign_slopes_v1.csv."""
from pathlib import Path
import numpy as np, pandas as pd
RQ3 = Path(__file__).resolve().parent.parent
src = open(RQ3 / "rq3_models_v1/rq3_02_models.py").read(); __file__ = str(RQ3 / "rq3_models_v1/rq3_02_models.py")
exec(src[: src.index("rows, preds = [], []")])
HERE = RQ3 / "canopy_sign_v1"                       # reset: the exec above redefines HERE
rng = np.random.default_rng(20261211); NB = 2000
r_ = lambda a, b: np.corrcoef(a, b)[0, 1]
def ci(stat, clusters):
    bs = [stat(np.concatenate([clusters[k] for k in rng.integers(0, len(clusters), len(clusters))])) for _ in range(NB)]
    return np.nanpercentile(bs, [2.5, 97.5])
def detr(v, doy):
    X = np.c_[np.ones(len(v)), doy, doy ** 2]; return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
# ---------------------------------------------------------------- N1 regime
m = M[M.target == "profile"].copy(); md = m.date_utc.dt.strftime("%m-%d"); m = m[(md >= "07-01") & (md <= "09-15")]   # calendar dates (DOY shifts in leap 2024)
N1 = []
for (y, t), q in m.groupby(["year", "treatment"]):
    logged = q.irrigation_log_status.iloc[0]
    N1.append(dict(season=y, plot=t, days=q.date_utc.nunique(), rain_mm=round(q.kensington_rain_utc_day_mm.sum(), 1), eto_mm=round(q.eto_mm.sum(), 1),
                   irrigation_mm=(np.nan if logged == "no_log_2023" else round(q.irrigation_mm.sum(), 1)), irrigation_log_status=logged))
pd.DataFrame(N1).to_csv(HERE / "canopy_sign_regime_v1.csv", index=False)
# ---------------------------------------------------------------- N2 between plots
D = A[A.probe_profile.notna()].copy(); D = D[D.groupby("date_utc").treatment.transform("nunique") == 3]
w = D.pivot_table(index="date_utc", columns="treatment", values=["probe_profile", "probe_shallow", "ps_ndvi_mean"])
G = pd.DataFrame({"ndvi_gap": w["ps_ndvi_mean"][["AquaSpy", "Water Schedule"]].mean(axis=1) - w["ps_ndvi_mean"]["Dryland"]})
for tg in ["profile", "shallow"]: G[f"vwc_gap_{tg}_pct"] = (w[f"probe_{tg}"][["AquaSpy", "Water Schedule"]].mean(axis=1) - w[f"probe_{tg}"]["Dryland"]) * 100
G = G.reset_index(); G["season"] = G.date_utc.dt.year; G["doy"] = G.date_utc.dt.dayofyear
G.to_csv(HERE / "canopy_sign_gaps_v1.csv", index=False)
OUT = []
for tg in ["profile", "shallow"]:
    for s, q in G.groupby("season"):
        q = q.reset_index(drop=True); cl = [np.array([i]) for i in q.index]; x, y, d = q.ndvi_gap.values, q[f"vwc_gap_{tg}_pct"].values, q.doy.values
        for sc, f in [("between plots", lambda ix: r_(x[ix], y[ix])), ("between plots, trend removed", lambda ix: r_(detr(x[ix], d[ix]), detr(y[ix], d[ix])))]:
            lo, hi = ci(f, cl); OUT.append(dict(target=tg, season=s, scale=sc, n=len(q), n_dates=len(q), R=f(q.index.values), R_lo=lo, R_hi=hi))
# ---------------------------------------------------------------- N3 within plot
for tg in ["profile", "shallow"]:
    y = f"probe_anom_{tg}"; Z = A.dropna(subset=[y]).sort_values(["season", "treatment", "date_utc"]).reset_index(drop=True)
    Z["ndvi_dt"] = np.nan; Z["y_dt"] = np.nan
    for _, q in Z.groupby(["season", "treatment"]):
        Z.loc[q.index, "ndvi_dt"] = detr(q.ps_ndvi_mean.values, q.doy.values); Z.loc[q.index, "y_dt"] = detr(q[y].values, q.doy.values)
    g = Z.groupby(["season", "treatment"]); Z["gap_days"] = g.date_utc.diff().dt.days; Z["d_ndvi"] = g.ps_ndvi_mean.diff(); Z["d_y"] = g[y].diff()
    for s, q in Z.groupby("season"):
        for sc, a_, b_, sub in [("season", "ps_ndvi_mean_anom", y, q), ("season, trend removed", "ndvi_dt", "y_dt", q), ("change within 4 days", "d_ndvi", "d_y", q[q.gap_days <= 4])]:
            cl = [sub.index[sub.date_utc == dd].values for dd in sub.date_utc.unique()]
            f = lambda ix: r_(Z.loc[ix, a_].values, Z.loc[ix, b_].values); lo, hi = ci(f, cl)
            OUT.append(dict(target=tg, season=s, scale=sc, n=len(sub), n_dates=sub.date_utc.nunique(), R=f(sub.index.values), R_lo=lo, R_hi=hi))
R = pd.DataFrame(OUT); R["ci_excludes_0"] = (R.R_lo > 0) | (R.R_hi < 0)
R.to_csv(HERE / "canopy_sign_scale_R_v1.csv", index=False)
# ---------------------------------------------------------------- N4 response to greening
C = pd.read_csv(RQ3 / "model_drivers_v1/model_drivers_contrib_v1.csv", parse_dates=["date_utc"])
C["d"] = C.date_utc.dt.normalize(); A["d"] = A.date_utc.dt.normalize()
J = C.merge(A[["d", "treatment", "ps_ndvi_mean_anom"]], on=["d", "treatment"], how="left"); assert J.ps_ndvi_mean_anom.notna().all() and len(J) == len(C)
J["PlanetScope"] = J[["PS_indices", "PS_index_anomalies", "PS_bands"]].sum(axis=1)
sl = lambda x, yv: np.polyfit(x, yv, 1)[0] * 100 * 0.1              # % VWC per +0.1 NDVI anomaly
S = []
for (tg, s), q in J.groupby(["target", "season"]):
    q = q.reset_index(drop=True); cl = [q.index[q.d == dd].values for dd in q.d.unique()]
    for what, col in [("observed", "obs"), ("model (PlanetScope contribution)", "PlanetScope")]:
        f = lambda ix: sl(q.ps_ndvi_mean_anom.values[ix], q[col].values[ix]); lo, hi = ci(f, cl)
        S.append(dict(target=tg, season=s, what=what, n=len(q), n_dates=q.d.nunique(), slope_pct_per_0p1_ndvi=f(q.index.values), lo=lo, hi=hi))
pd.DataFrame(S).to_csv(HERE / "canopy_sign_slopes_v1.csv", index=False)
pd.set_option("display.width", 220)
print(pd.DataFrame(N1).to_string(index=False)); print(R.round(3).to_string(index=False)); print(pd.DataFrame(S).round(3).to_string(index=False))
