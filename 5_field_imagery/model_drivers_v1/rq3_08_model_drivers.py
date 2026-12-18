"""RQ3 model drivers v1 (14 Dec 2026). Analyses N1-N3.
Model  : M2 ridge (products + rain/ETo + PlanetScope + seasonality), leave-one-year-out, EXACTLY as rq3_models_v1/rq3_02_models.py
         (its setup block is executed, not copied; same feature tables, same RidgeCV pipeline).
Groups : the six groups of rq3_05_robustness.py: seasonality, products, rain_ETo, PS_indices, PS_index_anomalies, PS_bands.
N1 drop-group refit: remove one group, refit the LOYO ridge on the same rows, loss = R(full) - R(without group);
         95 % CI by paired date-cluster bootstrap within season (2,000 reps, seed 20261211), both depths.
N2 exact contributions: ridge on standardised inputs is additive, so per held-out row
         prediction = intercept + sum_j coef_j * (x_j - mean_train_j) / sd_train_j; summed per group. Must equal the stored predictions.
N3 agreement: root zone, dates with all three plots (= Fig. 11's 73 dates); field mean of each source's contribution
         (products, rain_ETo, PlanetScope = the three PS groups summed, seasonality, whole model) vs the observed field signal;
         R per season and all, 95 % CI by date-cluster bootstrap (within season for 'all').
Outputs: model_drivers_dropgroup_v1.csv, model_drivers_contrib_v1.csv, model_drivers_agreement_v1.csv, model_drivers_coef_v1.csv."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; RM = HERE.parent / "rq3_models_v1"
src = open(RM / "rq3_02_models.py").read().replace("Path(__file__)", f"Path({str(RM / 'rq3_02_models.py')!r})")
exec(src[: src.index("rows, preds = [], []")])                    # A, sets(), model(), cv(), WX, PSI, PSB, rng seed 20261211, NB 2000
HERE = Path(__file__).resolve().parent                            # the exec above redefines HERE; outputs belong in model_drivers_v1/
rng = np.random.default_rng(20261211)
def groups(X):
    return {"seasonality": ["doy", "doy2"], "products": [c for c in X if "_anom_" in c and c.split("_anom_")[0] in ("smap_l4", "era5_land", "gldas_noah_v21")],
            "rain_ETo": WX, "PS_indices": PSI, "PS_index_anomalies": [c + "_anom" for c in PSI], "PS_bands": PSB}
def bidx(D, seasons=None):
    by = {s: [D.index[D.date_utc == d].values for d in D[D.season == s].date_utc.unique()] for s in sorted(D.season.unique()) if seasons is None or s in seasons}
    return [np.concatenate([by[s][k] for s in by for k in rng.integers(0, len(by[s]), len(by[s]))]) for _ in range(NB)]
R_ = lambda o, p: np.corrcoef(o, p)[0, 1]
drop, contrib, coef = [], [], []
for t in ["profile", "shallow"]:
    y = f"probe_anom_{t}"; X = sets(t)["M2_products+PS"]; D = A.dropna(subset=[y] + X).copy()
    if t == "shallow": D = D[D.main_analysis_shallow]
    G = groups(X); assert sorted(sum(G.values(), [])) == sorted(X)
    # N2 exact contributions per LOYO fold
    C = pd.DataFrame(index=D.index, columns=list(G) + ["intercept", "pred"], dtype=float)
    for s in sorted(D.season.unique()):
        tr, te = D.season != s, D.season == s
        m = model("ridge").fit(D.loc[tr, X], D.loc[tr, y]); sc, rg = m.steps[0][1], m.steps[1][1]
        Z = ((D.loc[te, X].values - sc.mean_) / sc.scale_) * rg.coef_
        for g, cols in G.items(): C.loc[te, g] = Z[:, [X.index(c) for c in cols]].sum(axis=1)
        C.loc[te, "intercept"] = rg.intercept_; C.loc[te, "pred"] = m.predict(D.loc[te, X])
        coef += [dict(target=t, held_out=s, alpha=rg.alpha_, feature=f, group=next(g for g, c in G.items() if f in c), coef_std=c) for f, c in zip(X, rg.coef_)]
    C["obs"] = D[y]; C["season"] = D.season; C["date_utc"] = D.date_utc; C["treatment"] = D.treatment; C["target"] = t
    contrib.append(C)
    # N1 drop-group refit with paired bootstrap
    full = C.pred; B = bidx(D); bf = np.array([R_(D.loc[i, y], full[i]) for i in B])
    drop.append(dict(target=t, group="none (full M2)", n=len(D), n_dates=D.date_utc.nunique(), R=round(R_(D[y], full), 3), loss=0.0, loss_lo=np.nan, loss_hi=np.nan, loss_boot_mean=np.nan))
    for g, cols in G.items():
        p = cv(D, [c for c in X if c not in cols], y, "season", "ridge"); bd = bf - np.array([R_(D.loc[i, y], p[i]) for i in B])
        drop.append(dict(target=t, group=g, n=len(D), n_dates=D.date_utc.nunique(), R=round(R_(D[y], p), 3), loss=round(R_(D[y], full) - R_(D[y], p), 3),
                         loss_lo=round(np.percentile(bd, 2.5), 3), loss_hi=round(np.percentile(bd, 97.5), 3), loss_boot_mean=round(bd.mean(), 3)))
    print(t, "done")
C = pd.concat(contrib); C.to_csv(HERE / "model_drivers_contrib_v1.csv", index=False)
pd.DataFrame(drop).to_csv(HERE / "model_drivers_dropgroup_v1.csv", index=False); pd.DataFrame(coef).to_csv(HERE / "model_drivers_coef_v1.csv", index=False)
# N3 agreement, root zone field mean on complete dates
P = C[C.target == "profile"].copy(); P = P[P.groupby("date_utc").treatment.transform("nunique") == 3]
P["PlanetScope"] = P[["PS_bands", "PS_indices", "PS_index_anomalies"]].sum(axis=1)
SRC = ["products", "rain_ETo", "PlanetScope", "seasonality", "pred"]
F = P.groupby(["season", "date_utc"])[["obs"] + SRC].mean().reset_index()
ag = []
for scope in [2023, 2024, 2025, "all"]:
    Fs = F if scope == "all" else F[F.season == scope]; Fs = Fs.reset_index(drop=True)
    by = {s: Fs.index[Fs.season == s].values for s in sorted(Fs.season.unique())}
    B = [np.concatenate([by[s][rng.integers(0, len(by[s]), len(by[s]))] for s in by]) for _ in range(NB)]
    for c in SRC:
        bs = np.array([R_(Fs.loc[i, "obs"], Fs.loc[i, c]) for i in B])
        ag.append(dict(source="whole model" if c == "pred" else c, scope=str(scope), n_dates=len(Fs), R=round(R_(Fs.obs, Fs[c]), 3),
                       R_lo=round(np.percentile(bs, 2.5), 3), R_hi=round(np.percentile(bs, 97.5), 3), sd_contrib_pct=round(Fs[c].std() * 100, 4)))
pd.DataFrame(ag).to_csv(HERE / "model_drivers_agreement_v1.csv", index=False)
F.to_csv(HERE / "model_drivers_field_v1.csv", index=False)
pd.set_option("display.width", 200); print(pd.DataFrame(drop).to_string(index=False)); print(pd.DataFrame(ag).to_string(index=False))
