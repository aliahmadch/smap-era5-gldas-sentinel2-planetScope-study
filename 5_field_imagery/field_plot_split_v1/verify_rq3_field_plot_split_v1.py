"""Independent check of rq3_07_field_plot_split.py outputs (14 Dec 2026). Recomputes from the stored predictions by a
different route (wide date x plot arrays in numpy instead of pandas transforms) and writes a PASS/FAIL table."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
res = []
def chk(name, ok): res.append(dict(check=name, result="PASS" if ok else "FAIL")); print(res[-1])
P = pd.read_csv(ROOT / "rq3_models_v1" / "rq3_model_predictions_v1.csv", parse_dates=["date_utc"])
C = pd.read_csv(HERE / "field_plot_components_v1.csv", parse_dates=["date_utc"]); S = pd.read_csv(HERE / "field_plot_scores_v1.csv")
chk("anomaly = field signal + plot departure (obs and pred)", np.allclose(C.obs, C.obs_field + C.obs_dep) and np.allclose(C.pred, C.pred_field + C.pred_dep))
chk("departures sum to zero on every date", C.groupby(["target", "model", "features", "date_utc"])[["obs_dep", "pred_dep"]].sum().abs().max().max() < 1e-12)
m = C.merge(P[(P.cv == "LOYO") & (P.subset == "main")], on=["target", "model", "features", "date_utc", "treatment"], suffixes=("", "_src"))
chk("obs and pred equal the stored predictions", len(m) == len(C) and np.allclose(m.obs, m.obs_src) and np.allclose(m.pred, m.pred_src))
ok, share_ok = True, True
for f in ("M1_products", "M2_products+PS"):
    q = P[(P.target == "profile") & (P.model == "ridge") & (P.cv == "LOYO") & (P.subset == "main") & (P.features == f)]
    O = q.pivot(index="date_utc", columns="treatment", values="obs").dropna().to_numpy()
    Q = q.pivot(index="date_utc", columns="treatment", values="pred").dropna().to_numpy()
    ok &= O.shape == (73, 3) and Q.shape == (73, 3)
    of, pf = O.mean(1), Q.mean(1); od, pdp = (O - of[:, None]).ravel(), (Q - pf[:, None]).ravel()
    s = S[(S.target == "profile") & (S.model == "ridge") & (S.features == f) & (S.scope == "all")].set_index("component")
    ok &= abs(np.corrcoef(of, pf)[0, 1] - s.loc["field", "R"]) < 6e-4 and abs(np.corrcoef(od, pdp)[0, 1] - s.loc["departure", "R"]) < 6e-4
    ok &= abs(np.corrcoef(O.ravel(), Q.ravel())[0, 1] - s.loc["anomaly", "R"]) < 6e-4
    sh = of.var(ddof=1) / (of.var(ddof=1) + od.var(ddof=1)); share_ok &= abs(sh - s.loc["field", "field_var_share"]) < 6e-4
chk("profile ridge M1/M2: 73 complete dates and R of anomaly, field, departure recomputed", ok)
chk("field share of observed variance recomputed", share_ok)
chk("every CI contains its estimate", ((S.R_lo <= S.R + 1e-9) & (S.R <= S.R_hi + 1e-9) | S.R.isna()).all())
chk("per-season dates for profile M2 = 15/35/23", S[(S.target == "profile") & (S.model == "ridge") & (S.features == "M2_products+PS") & (S.component == "field") & (S.scope != "all")].n_dates.tolist() == [15, 35, 23])
pd.DataFrame(res).to_csv(HERE / "verify_rq3_field_plot_split_v1.csv", index=False)
print(f"{sum(r['result'] == 'PASS' for r in res)}/{len(res)} PASS")
