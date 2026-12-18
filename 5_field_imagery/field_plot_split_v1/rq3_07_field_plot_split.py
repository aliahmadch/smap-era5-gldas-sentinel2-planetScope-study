"""RQ3 field/plot split of the stored held-out predictions (14 Dec 2026). No new model: reads rq3_models_v1/rq3_model_predictions_v1.csv.
On every date with all three plots, observed and predicted anomalies are split into
    field signal   = mean of the three plots on that date
    plot departure = plot value minus the field signal       (so anomaly = field signal + plot departure, exactly)
Scores per target x model x inputs (LOYO, subset main) and per scope (all seasons, each season):
    R of anomaly, field signal and plot departure; SD ratio (predicted / observed); field share of observed variance
    (var field / (var field + var departure)); 95 % CI for R by date-cluster bootstrap within season (2,000 reps,
    seed 20261211, as rq3_02_models.py). LOPO is not split: each plot's value on a date comes from a different model.
Outputs: field_plot_components_v1.csv (one row per plot-day), field_plot_scores_v1.csv."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
P = pd.read_csv(ROOT / "rq3_models_v1" / "rq3_model_predictions_v1.csv", parse_dates=["date_utc"])
P = P[(P.cv == "LOYO") & (P.subset == "main")].copy(); P["season"] = P.date_utc.dt.year
KEY = ["target", "model", "features"]
P["k"] = P.groupby(KEY + ["date_utc"]).treatment.transform("count")
C = P[P.k == 3].drop(columns=["k", "cv", "subset"]).copy()
for c in ("obs", "pred"):
    C[c + "_field"] = C.groupby(KEY + ["date_utc"])[c].transform("mean"); C[c + "_dep"] = C[c] - C[c + "_field"]
C = C.sort_values(KEY + ["date_utc", "treatment"]).reset_index(drop=True)
C.to_csv(HERE / "field_plot_components_v1.csv", index=False)

NB = 2000
def comps(D):
    F = D.drop_duplicates("date_utc")
    return {"anomaly": (D.obs.values, D.pred.values), "field": (F.obs_field.values, F.pred_field.values),
            "departure": (D.obs_dep.values, D.pred_dep.values)}
def r(o, p): return np.corrcoef(o, p)[0, 1]
rows = []
for (t, m, f), G in C.groupby(KEY):
    for scope in ["all", 2023, 2024, 2025]:
        D = G if scope == "all" else G[G.season == scope]
        if D.date_utc.nunique() < 5: continue
        rng = np.random.default_rng(20261211)
        by = {s: [D[D.date_utc == d] for d in D[D.season == s].date_utc.unique()] for s in sorted(D.season.unique())}
        boots = {k: [] for k in ("anomaly", "field", "departure")}
        for _ in range(NB):
            B = pd.concat([by[s][i] for s in by for i in rng.integers(0, len(by[s]), len(by[s]))])
            B = B.assign(date_utc=np.repeat(np.arange(len(B) // 3), 3))       # resampled dates stay distinct clusters
            for k, (o, p) in comps(B).items(): boots[k].append(r(o, p))
        cc = comps(D); share = cc["field"][0].var(ddof=1) / (cc["field"][0].var(ddof=1) + D.obs_dep.var(ddof=1))
        for k, (o, p) in cc.items():
            lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
            rows.append(dict(target=t, model=m, features=f, scope=str(scope), component=k, n=len(o), n_dates=D.date_utc.nunique(),
                             R=round(r(o, p), 3), R_lo=round(lo, 3), R_hi=round(hi, 3),
                             sd_ratio=round(p.std(ddof=1) / o.std(ddof=1), 3), field_var_share=round(share, 3)))
S = pd.DataFrame(rows); S.to_csv(HERE / "field_plot_scores_v1.csv", index=False)
print(S[(S.target == "profile") & (S.model == "ridge") & S.features.isin(["M1_products", "M2_products+PS"])].to_string())
