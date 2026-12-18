"""Checks for model_drivers_v1 (14 Dec 2026). Independent of rq3_08 where possible: reads stored files with numpy/pandas only."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; RQ3 = HERE.parent
C = pd.read_csv(HERE / "model_drivers_contrib_v1.csv", parse_dates=["date_utc"]); Dg = pd.read_csv(HERE / "model_drivers_dropgroup_v1.csv")
Ag = pd.read_csv(HERE / "model_drivers_agreement_v1.csv"); F = pd.read_csv(HERE / "model_drivers_field_v1.csv", parse_dates=["date_utc"])
P = pd.read_csv(RQ3 / "rq3_models_v1/rq3_model_predictions_v1.csv", parse_dates=["date_utc"])
S = pd.read_csv(RQ3 / "rq3_models_v1/rq3_model_scores_v1.csv"); FP = pd.read_csv(RQ3 / "field_plot_split_v1/field_plot_scores_v1.csv")
Rb = pd.read_csv(RQ3 / "rq3_models_v1/rq3_robustness_v1.csv")
G = ["seasonality", "products", "rain_ETo", "PS_indices", "PS_index_anomalies", "PS_bands"]; out = []
def chk(name, ok, info=""): out.append(dict(check=name, result="PASS" if ok else "FAIL", info=info)); print(("PASS " if ok else "FAIL ") + name, info)
# 1 additivity: intercept + sum of group contributions = prediction
d = (C[G].sum(axis=1) + C.intercept - C.pred).abs().max(); chk("contributions add up to the prediction", d < 1e-12, f"max |diff| {d:.1e}")
# 2 predictions equal the stored held-out predictions (ridge, LOYO, main, M2)
for t, n in [("profile", 240), ("shallow", 214)]:
    q = P[(P.target == t) & (P.model == "ridge") & (P.cv == "LOYO") & (P.subset == "main") & (P.features == "M2_products+PS")]
    J = C[C.target == t].merge(q, on=["date_utc", "treatment"], suffixes=("", "_s"))
    chk(f"{t}: {n} rows equal stored predictions and observations", len(J) == n == (C.target == t).sum() and (J.pred - J.pred_s).abs().max() < 1e-9 and (J.obs - J.obs_s).abs().max() < 1e-12,
        f"n {len(J)}, max |diff| {(J.pred - J.pred_s).abs().max():.1e}")
# 3 full-model R equals the stored score
for t in ["profile", "shallow"]:
    st = S[(S.target == t) & (S.model == "ridge") & (S.cv == "LOYO") & (S.subset == "main") & (S.features == "M2_products+PS")].R.iloc[0]
    r = Dg[(Dg.target == t) & (Dg.group == "none (full M2)")].R.iloc[0]; chk(f"{t}: full R equals stored", abs(r - st) < 0.0015, f"{r} vs {st}")
# 4 loss = full R - group-removed R, and every CI holds its estimate
ok = all(abs(r.loss - (Dg[(Dg.target == r.target) & (Dg.group == "none (full M2)")].R.iloc[0] - r.R)) < 0.0015 for r in Dg[Dg.group != "none (full M2)"].itertuples())
chk("loss = full R - refit R", ok)
e = Dg.dropna(subset=["loss_lo"]); chk("drop-group CIs contain the estimate", ((e.loss_lo <= e.loss + 1e-9) & (e.loss <= e.loss_hi + 1e-9)).all())
e = Ag; chk("agreement CIs contain the estimate", ((e.R_lo <= e.R + 1e-9) & (e.R <= e.R_hi + 1e-9)).all())
# 5 field means: 73 complete dates, 15/35/23; recomputed by pivot
Pp = C[C.target == "profile"]; full = Pp.groupby("date_utc").treatment.transform("nunique") == 3; Pp = Pp[full]
chk("73 complete dates (15/35/23), 219 plot-days", len(Pp) == 219 and F.groupby("season").size().tolist() == [15, 35, 23])
pv = Pp.pivot(index="date_utc", columns="treatment", values="PS_bands").mean(axis=1) + Pp.pivot(index="date_utc", columns="treatment", values="PS_indices").mean(axis=1) \
     + Pp.pivot(index="date_utc", columns="treatment", values="PS_index_anomalies").mean(axis=1)
chk("PlanetScope field contribution recomputed by pivot", np.allclose(pv.values, F.set_index("date_utc").loc[pv.index, "PlanetScope"].values))
# 6 whole-model agreement equals Fig. 11 field R (field_plot_split_v1)
ok = True; info = []
for sc in ["2023", "2024", "2025", "all"]:
    a = Ag[(Ag.source == "whole model") & (Ag.scope == sc)].R.iloc[0]
    b = FP[(FP.target == "profile") & (FP.model == "ridge") & (FP.features == "M2_products+PS") & (FP.component == "field") & (FP.scope == sc)].R.iloc[0]
    ok &= abs(a - b) < 0.0015; info.append(f"{sc} {a}/{b}")
chk("whole-model field R equals Fig. 11 field R", ok, "; ".join(info))
# 7 groups match rq3_05 permutation groups
chk("same six groups as the stored permutation importance", sorted(Rb[Rb.check == "perm_importance_dropR"].what.unique()) == sorted(G))
pd.DataFrame(out).to_csv(HERE / "verify_rq3_model_drivers_v1.csv", index=False)
print(f"{sum(o['result'] == 'PASS' for o in out)}/{len(out)} PASS")
