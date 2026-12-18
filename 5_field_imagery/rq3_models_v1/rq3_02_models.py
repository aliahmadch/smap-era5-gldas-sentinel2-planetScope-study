"""RQ3 models v1 (no figures). Decisions: target = probe ANOMALY; irrigation records only in an ablation.
Unit   : plot-day with a usable PlanetScope image and a probe value (rq3_table/rq3_ps_plot_day_v1.csv).
Targets: probe_anom_shallow (10 cm; 2025 Dryland excluded, main rule) and probe_anom_profile (10-60 cm).
Anomaly: value minus the plot-season mean of ALL probe days (master v3). Products get the same anomaly from master v3.
         Image features get a within-plot-season anomaly over that plot-season's image dates (no target information used).
Feature sets (nested):
  M0 seasonality : day of season (DOY, DOY^2)
  M1 products    : M0 + SMAP/ERA5/GLDAS anomalies (same depth) + rain day, 3 d, 7 d + ETo
  M2 + PlanetScope: M1 + PS NDVI, NDRE, GNDVI, NDWI, EVI2 (raw and plot-season anomaly) + 8 SR bands
  M2_ps_only     : M0 + PS features (images without products)
  M3 + S2 SWIR   : on rows with S2 within +/-1 day: M2 + S2 NDMI, NMDI, STR, MSI, B11, B12 (compared with M2 on the SAME rows)
  M2 + irrigation: ablation, 2024-2025 only (2023 has no log): M2 + irrigation mm day, previous 3 d, 7 d
Models : ridge regression (standardised, alpha by inner CV) = main; random forest (500 trees, min leaf 5) = check.
CV     : leave-one-year-out (train 2 seasons, test the third); secondary leave-one-plot-out.
Scores : on pooled held-out predictions: R, RMSE (m3/m3); per-year R. Uncertainty: bootstrap over DATES within season
         (all plots of a date move together), 2000 reps, seed 20261211, for each model and for M2-M1 differences."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
HERE = Path(__file__).resolve().parent; RQ3 = HERE.parent; ROOT = RQ3.parent
A = pd.read_csv(RQ3 / "rq3_table/rq3_ps_plot_day_v1.csv", parse_dates=["date_utc"])
M = pd.read_csv(ROOT / "2_water_inputs/master_v3_utc/AquaFuse_Master_Matched_v3_2023-2025.csv", parse_dates=["date_utc"])
for p in ["smap_l4", "era5_land", "gldas_noah_v21"]:
    M[p + "_anom"] = M[f"{p}_vwc_m3_m3"] - M.groupby(["year", "treatment", "target"])[f"{p}_vwc_m3_m3"].transform("mean")
I = M[M.target == "profile"][["date_utc", "treatment", "irrigation_mm"]].copy().sort_values("date_utc")
I["irr_mm"] = I.irrigation_mm
for k in (3, 7): I[f"irr_{k}d_mm"] = I.groupby("treatment").irrigation_mm.transform(lambda s: s.rolling(k, min_periods=1).sum())
PA = M.pivot_table(index=["date_utc", "treatment"], columns="target", values=[p + "_anom" for p in ["smap_l4", "era5_land", "gldas_noah_v21"]])
PA.columns = [f"{v}_{t}" for v, t in PA.columns]; A = A.merge(PA.reset_index(), on=["date_utc", "treatment"], how="left")
A = A.merge(I[["date_utc", "treatment", "irr_mm", "irr_3d_mm", "irr_7d_mm"]], on=["date_utc", "treatment"], how="left")
A = A[A.ps_all_pixels_usable & A.probe_present].copy()
A["doy"] = A.date_utc.dt.dayofyear; A["doy2"] = A.doy ** 2
PSI = ["ps_ndvi_mean", "ps_ndre_mean", "ps_gndvi_mean", "ps_ndwi_green_nir_mean", "ps_evi2_mean"]
for c in PSI: A[c + "_anom"] = A[c] - A.groupby(["season", "treatment"])[c].transform("mean")
PSB = [c for c in A.columns if c.startswith("ps_sr_")]
S2F = ["s2_ndmi", "s2_nmdi", "s2_str", "s2_msi", "s2_sr_B11", "s2_sr_B12"]
WX = ["kensington_rain_utc_day_mm", "rain_3d_mm", "rain_7d_mm", "eto_mm"]
def sets(t):
    prod = [f"{p}_anom_{t}" for p in ["smap_l4", "era5_land", "gldas_noah_v21"]]
    m0 = ["doy", "doy2"]; m1 = m0 + prod + WX; ps = PSI + [c + "_anom" for c in PSI] + PSB
    return {"M0_seasonality": m0, "M1_products": m1, "M2_products+PS": m1 + ps, "M2_PS_only": m0 + ps,
            "M3_products+PS+S2": m1 + ps + S2F, "M2_products+PS+irrigation": m1 + ps + ["irr_mm", "irr_3d_mm", "irr_7d_mm"]}
def model(kind):
    if kind == "ridge": return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=5, random_state=0, n_jobs=-1)
def cv(D, X, y, group, kind):
    pred = pd.Series(np.nan, index=D.index)
    for g in D[group].unique():
        tr, te = D[group] != g, D[group] == g
        if D.loc[tr, group].nunique() < 1 or te.sum() == 0: continue
        m = model(kind).fit(D.loc[tr, X], D.loc[tr, y]); pred[te] = m.predict(D.loc[te, X])
    return pred
def score(o, p): return np.corrcoef(o, p)[0, 1], np.sqrt(np.mean((o - p) ** 2))
rng = np.random.default_rng(20261211); NB = 2000
def boot_idx(D):
    """date-cluster bootstrap within season: returns list of index arrays"""
    out = []; by = {s: [D.index[D.date_utc == d].values for d in D[D.season == s].date_utc.unique()] for s in D.season.unique()}
    for _ in range(NB):
        idx = [];  [idx.extend(by[s][k]) for s in by for k in rng.integers(0, len(by[s]), len(by[s]))]; out.append(np.array(idx))
    return out
rows, preds = [], []
for t in ["shallow", "profile"]:
    y = f"probe_anom_{t}"; base = A.dropna(subset=[y] + sets(t)["M2_products+PS"]).copy()
    if t == "shallow": base = base[base.main_analysis_shallow]
    for kind in ["ridge", "rf"]:
        for scheme, group in [("LOYO", "season"), ("LOPO", "treatment")]:
            subsets = {"main": (base, ["M0_seasonality", "M1_products", "M2_products+PS", "M2_PS_only"]),
                       "S2_days": (base.dropna(subset=S2F), ["M1_products", "M2_products+PS", "M3_products+PS+S2"]),
                       "irrigation_2024_25": (base[base.season.isin([2024, 2025])].dropna(subset=["irr_mm"]), ["M2_products+PS", "M2_products+PS+irrigation"])}
            for sub, (D, names) in subsets.items():
                if scheme == "LOPO" and sub != "main": continue
                B = boot_idx(D); P = {}
                for n in names:
                    X = sets(t)[n]; P[n] = cv(D, X, y, group, kind)
                    ok = P[n].notna(); r, e = score(D.loc[ok, y], P[n][ok])
                    bs = np.array([score(D.loc[i, y].values, P[n][i].values) for i in B])
                    per = {f"R_{s}": round(np.corrcoef(D.loc[ok & (D.season == s), y], P[n][ok & (D.season == s)])[0, 1], 3) for s in sorted(D.season.unique())}
                    rows.append(dict(target=t, model=kind, cv=scheme, subset=sub, features=n, n=int(ok.sum()), n_dates=D.date_utc.nunique(), R=round(r, 3),
                                     R_lo=round(np.percentile(bs[:, 0], 2.5), 3), R_hi=round(np.percentile(bs[:, 0], 97.5), 3), RMSE=round(e, 5),
                                     RMSE_lo=round(np.percentile(bs[:, 1], 2.5), 5), RMSE_hi=round(np.percentile(bs[:, 1], 97.5), 5), **per))
                    preds.append(pd.DataFrame(dict(target=t, model=kind, cv=scheme, subset=sub, features=n, date_utc=D.date_utc, treatment=D.treatment, obs=D[y], pred=P[n])))
                ref = names[0] if sub != "main" else "M1_products"
                for n in names:
                    if n == ref: continue
                    d = np.array([np.subtract(*[score(D.loc[i, y].values, P[m][i].values)[0] for m in (n, ref)]) for i in B])
                    rows.append(dict(target=t, model=kind, cv=scheme, subset=sub, features=f"DIFF R: {n} - {ref}", n=len(D), R=round(np.mean(d), 3),
                                     R_lo=round(np.percentile(d, 2.5), 3), R_hi=round(np.percentile(d, 97.5), 3)))
R = pd.DataFrame(rows); R.to_csv(HERE / "rq3_model_scores_v1.csv", index=False); pd.concat(preds).to_csv(HERE / "rq3_model_predictions_v1.csv", index=False)
pd.set_option("display.width", 250)
print(R[(R.cv == "LOYO") & (R.model == "ridge")].drop(columns=["cv", "model"]).to_string(index=False))
print(R[(R.cv == "LOYO") & (R.model == "rf")][["target", "subset", "features", "n", "R", "R_lo", "R_hi", "RMSE"]].to_string(index=False))
print(R[R.cv == "LOPO"][["target", "model", "features", "n", "R", "R_lo", "R_hi", "RMSE"]].to_string(index=False))
