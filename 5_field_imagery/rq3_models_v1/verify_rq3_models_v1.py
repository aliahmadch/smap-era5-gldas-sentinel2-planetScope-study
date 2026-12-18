"""Independent checks of rq3_02_models.py outputs (no refit of the main code path)."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
HERE = Path(__file__).resolve().parent; RQ3 = HERE.parent; ROOT = RQ3.parent
S = pd.read_csv(HERE / "rq3_model_scores_v1.csv"); P = pd.read_csv(HERE / "rq3_model_predictions_v1.csv", parse_dates=["date_utc"])
out = []
def chk(name, ok, detail=""): out.append((name, "PASS" if ok else "FAIL", detail))
# 1 scores recomputed from saved predictions
d = S[S.R_lo.notna() & S.RMSE.notna()]; bad = 0
for _, r in d.iterrows():
    q = P[(P.target == r.target) & (P.model == r.model) & (P.cv == r.cv) & (P.subset == r.subset) & (P.features == r.features)].dropna()
    bad += abs(np.corrcoef(q.obs, q.pred)[0, 1] - r.R) > 0.0015
chk("R recomputed from predictions", bad == 0, f"{len(d)} rows, {bad} mismatches")
# 2 targets = probe anomaly recomputed from raw master v3
M = pd.read_csv(ROOT / "2_water_inputs/master_v3_utc/AquaFuse_Master_Matched_v3_2023-2025.csv", parse_dates=["date_utc"])
M["a"] = M.aquaspy_vwc_m3_m3 - M.groupby(["year", "treatment", "target"]).aquaspy_vwc_m3_m3.transform("mean")
q = P[(P.features == "M1_products") & (P.subset == "main") & (P.model == "ridge") & (P.cv == "LOYO")].merge(M[["date_utc", "treatment", "target", "a"]], on=["date_utc", "treatment", "target"])
chk("target = probe anomaly from master v3", np.allclose(q.obs, q.a), f"max diff {np.abs(q.obs - q.a).max():.2e}")
# 3 2025 Dryland excluded from shallow main
x = P[(P.target == "shallow") & (P.subset == "main")]
chk("2025 Dryland shallow excluded", not ((x.date_utc.dt.year == 2025) & (x.treatment == "Dryland")).any())
# 4 no duplicate plot-days within a model run
g = P.groupby(["target", "model", "cv", "subset", "features"]).apply(lambda z: z.duplicated(["date_utc", "treatment"]).sum()).sum()
chk("no duplicated plot-days", g == 0, str(g))
# 5 headline run size
A = pd.read_csv(RQ3 / "rq3_table/rq3_ps_plot_day_v1.csv", parse_dates=["date_utc"])
h = P[(P.target == "profile") & (P.model == "ridge") & (P.cv == "LOYO") & (P.subset == "main") & (P.features == "M2_products+PS")]
chk("headline rows = 240 and 3 seasons", len(h) == 240 and h.date_utc.dt.year.nunique() == 3, f"{len(h)} rows")
# 7 bootstrap CIs bracket point estimates
e = S[S.R_lo.notna() & S.features.str.startswith("M")]
chk("bootstrap CI brackets R", ((e.R >= e.R_lo - 0.02) & (e.R <= e.R_hi + 0.02)).all(), f"{len(e)} rows")
R = pd.DataFrame(out, columns=["check", "result", "detail"]); R.to_csv(HERE / "verify_rq3_models_v1.csv", index=False); print(R.to_string(index=False))
