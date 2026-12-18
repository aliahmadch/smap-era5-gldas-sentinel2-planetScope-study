"""RQ3 robustness checks v1 (no figures). Uses EXACTLY the feature tables of rq3_02_models.py (its setup block is executed, not copied).
(1) CHANGE check: pairs of consecutive image dates on the same plot, gap <= 4 days. Does the change in the held-out M2 (products+PS) and
    M1 (products) predictions follow the change in the probe? R of deltas; date-cluster bootstrap (cluster = later date) 2000 reps.
(2) FEATURE GROUP importance for M2 ridge under LOYO: permute one group's columns within each held-out year (rows shuffled together, so
    within-group correlation is kept), 100 repeats; importance = drop in pooled R. Groups: seasonality, products, rain/ETo, PS indices,
    PS index anomalies, PS bands.
(3) DETECTION test (irrigated vs rainfed): on each image date, which plot does each source rank as driest? Probe truth = lowest profile
    VWC level (10-60 cm, all years) ; image candidates = lowest NDVI, lowest NDRE, highest NDWI(green-NIR) inverted, and lowest M2 level-proxy.
    Accuracy vs chance (1/3); plus R across dates of (irrigated mean - Dryland) differences, probe vs image index. Per season."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
src = open(HERE / "rq3_02_models.py").read(); exec(src[: src.index("rows, preds = [], []")])
rng = np.random.default_rng(20261211); out = []
P = pd.read_csv(HERE / "rq3_model_predictions_v1.csv", parse_dates=["date_utc"])
# (1) change check
for t in ["shallow", "profile"]:
    q = P[(P.target == t) & (P.model == "ridge") & (P.cv == "LOYO") & (P.subset == "main") & P.features.isin(["M1_products", "M2_products+PS"])]
    W = q.pivot_table(index=["treatment", "date_utc"], columns="features", values=["obs", "pred"]).sort_index(); W.columns = [f"{a}_{b}" for a, b in W.columns]
    W = W.reset_index(); W["obs"] = W["obs_M1_products"]
    g = W.groupby("treatment"); W["gap"] = g.date_utc.diff().dt.days
    for c in ["obs", "pred_M1_products", "pred_M2_products+PS"]: W["d_" + c] = g[c].diff()
    D = W[(W.gap <= 4) & (W.date_utc.dt.year == W.groupby("treatment").date_utc.shift().dt.year)].dropna().reset_index(drop=True); D["season"] = D.date_utc.dt.year
    by = {s: [D.index[D.date_utc == d].values for d in D[D.season == s].date_utc.unique()] for s in D.season.unique()}
    for m in ["pred_M1_products", "pred_M2_products+PS"]:
        f = lambda z: np.corrcoef(z["d_obs"], z["d_" + m])[0, 1]
        bs = [f(D.loc[np.concatenate([by[s][k] for s in by for k in rng.integers(0, len(by[s]), len(by[s]))])]) for _ in range(2000)]
        out.append(dict(check="change_R", target=t, what=m.replace("pred_", ""), n=len(D), value=round(f(D), 3), lo=round(np.percentile(bs, 2.5), 3), hi=round(np.percentile(bs, 97.5), 3)))
    fd = lambda z: np.corrcoef(z["d_obs"], z["d_pred_M2_products+PS"])[0, 1] - np.corrcoef(z["d_obs"], z["d_pred_M1_products"])[0, 1]
    bs = [fd(D.loc[np.concatenate([by[s][k] for s in by for k in rng.integers(0, len(by[s]), len(by[s]))])]) for _ in range(2000)]
    out.append(dict(check="change_R", target=t, what="DIFF M2 - M1", n=len(D), value=round(fd(D), 3), lo=round(np.percentile(bs, 2.5), 3), hi=round(np.percentile(bs, 97.5), 3)))
# (2) grouped permutation importance (M2 ridge, LOYO)
for t in ["shallow", "profile"]:
    y = f"probe_anom_{t}"; X = sets(t)["M2_products+PS"]; D = A.dropna(subset=[y] + X).copy()
    if t == "shallow": D = D[D.main_analysis_shallow]
    groups = {"seasonality": ["doy", "doy2"], "products": [c for c in X if "_anom_" in c and c.split("_anom_")[0] in ("smap_l4", "era5_land", "gldas_noah_v21")],
              "rain_ETo": WX, "PS_indices": PSI, "PS_index_anomalies": [c + "_anom" for c in PSI], "PS_bands": PSB}
    models = {s: model("ridge").fit(D.loc[D.season != s, X], D.loc[D.season != s, y]) for s in D.season.unique()}
    def pooled(Dx): 
        p = pd.concat([pd.Series(models[s].predict(Dx.loc[Dx.season == s, X]), index=Dx.index[Dx.season == s]) for s in Dx.season.unique()])
        return np.corrcoef(Dx.loc[p.index, y], p)[0, 1]
    base = pooled(D)
    for gname, cols in groups.items():
        drops = []
        for _ in range(100):
            Dp = D.copy()
            for s in Dp.season.unique():
                ix = Dp.index[Dp.season == s]; Dp.loc[ix, cols] = Dp.loc[rng.permutation(ix), cols].values
            drops.append(base - pooled(Dp))
        out.append(dict(check="perm_importance_dropR", target=t, what=gname, n=len(D), value=round(np.mean(drops), 3), lo=round(np.percentile(drops, 2.5), 3), hi=round(np.percentile(drops, 97.5), 3)))
# (3) detection test
Dd = A[A.ps_all_pixels_usable & A.probe_profile.notna()].copy()
full = Dd.groupby("date_utc").treatment.transform("nunique") == 3; Dd = Dd[full]
truth = Dd.loc[Dd.groupby("date_utc").probe_profile.idxmin(), ["date_utc", "treatment"]].rename(columns={"treatment": "probe_driest"})
cands = {"lowest NDVI": ("ps_ndvi_mean", "min"), "lowest NDRE": ("ps_ndre_mean", "min"), "highest NDWI(green-NIR)": ("ps_ndwi_green_nir_mean", "max")}
for name, (col, how) in cands.items():
    pick = Dd.loc[getattr(Dd.groupby("date_utc")[col], "idx" + how)(), ["date_utc", "treatment"]].rename(columns={"treatment": "img"})
    J = truth.merge(pick, on="date_utc"); J["season"] = J.date_utc.dt.year; J["hit"] = J.probe_driest == J.img
    for s, g in list(J.groupby("season")) + [("all", J)]:
        out.append(dict(check="driest_plot_accuracy", target="profile level", what=f"{name} | {s}", n=len(g), value=round(g.hit.mean(), 3), lo=round(1 / 3, 3), hi=np.nan))
    out.append(dict(check="probe_driest_share", target="profile level", what=f"{name} | probe picks Dryland", n=len(J), value=round((J.probe_driest == "Dryland").mean(), 3)))
    out.append(dict(check="image_driest_share", target="profile level", what=f"{name} | image picks Dryland", n=len(J), value=round((J.img == "Dryland").mean(), 3)))
w = Dd.pivot_table(index="date_utc", columns="treatment", values=["probe_profile", "ps_ndvi_mean", "ps_ndre_mean"])
for v in ["ps_ndvi_mean", "ps_ndre_mean"]:
    dp = w["probe_profile"][["AquaSpy", "Water Schedule"]].mean(axis=1) - w["probe_profile"]["Dryland"]; di = w[v][["AquaSpy", "Water Schedule"]].mean(axis=1) - w[v]["Dryland"]
    for s in sorted(set(dp.index.year)):
        m = dp.index.year == s; out.append(dict(check="irrigated_minus_dryland_R", target="profile level", what=f"{v} | {s}", n=int(m.sum()), value=round(np.corrcoef(dp[m], di[m])[0, 1], 3)))
R = pd.DataFrame(out); R.to_csv(HERE / "rq3_robustness_v1.csv", index=False); pd.set_option("display.width", 200); print(R.to_string(index=False))
