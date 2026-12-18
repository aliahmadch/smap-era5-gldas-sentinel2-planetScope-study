"""Independent checks of rq3_05_robustness.py and rq3_optram_v1 outputs (recomputed by separate simple code)."""
from pathlib import Path
import json, numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; RQ3 = HERE.parent; out = []
def chk(n, ok, d=""): out.append((n, "PASS" if ok else "FAIL", d))
R = pd.read_csv(HERE / "rq3_robustness_v1.csv"); P = pd.read_csv(HERE / "rq3_model_predictions_v1.csv", parse_dates=["date_utc"])
# change R (profile, M2) recomputed with a plain loop
q = P[(P.target == "profile") & (P.model == "ridge") & (P.cv == "LOYO") & (P.subset == "main") & (P.features == "M2_products+PS")].sort_values(["treatment", "date_utc"])
do, dp = [], []
for _, g in q.groupby("treatment"):
    g = g.reset_index(drop=True)
    for i in range(1, len(g)):
        if (g.date_utc[i] - g.date_utc[i - 1]).days <= 4 and g.date_utc[i].year == g.date_utc[i - 1].year: do.append(g.obs[i] - g.obs[i - 1]); dp.append(g.pred[i] - g.pred[i - 1])
v = R[(R.check == "change_R") & (R.target == "profile") & (R.what == "M2_products+PS")].value.iloc[0]
chk("change R profile M2 recomputed", abs(np.corrcoef(do, dp)[0, 1] - v) < 0.002, f"{np.corrcoef(do, dp)[0,1]:.3f} vs {v} (n={len(do)})")
# detection: 2025 accuracy via simple loop on the RQ3 table
A = pd.read_csv(RQ3 / "rq3_table/rq3_ps_plot_day_v1.csv", parse_dates=["date_utc"]); A = A[A.ps_all_pixels_usable & A.probe_profile.notna()]
hits = n = 0
for d, g in A[A.date_utc.dt.year == 2025].groupby("date_utc"):
    if len(g) < 3: continue
    n += 1; hits += g.loc[g.probe_profile.idxmin(), "treatment"] == g.loc[g.ps_ndvi_mean.idxmin(), "treatment"]
v = R[(R.check == "driest_plot_accuracy") & (R.what == "lowest NDVI | 2025")].value.iloc[0]
chk("2025 driest-plot accuracy recomputed", abs(hits / n - v) < 1e-9, f"{hits}/{n} vs {v}")
# OPTRAM: W in [~0,1] for most plot dates; edges ordered (wet > dry) over the NDVI range
E = json.load(open(RQ3 / "rq3_optram_v1/optram_edges_v1.json")); nd = np.linspace(0.1, 0.85, 50)
chk("OPTRAM wet edge above dry edge (exp)", np.all(E["wet_exp"]["i"] * np.exp(E["wet_exp"]["s"] * nd) > E["dry_exp"]["i"] * np.exp(E["dry_exp"]["s"] * nd)))
B = pd.read_csv(RQ3 / "rq3_table/rq3_s2_plot_day_v1.csv")
w = (B.s2_str - E["dry_exp"]["i"] * np.exp(E["dry_exp"]["s"] * B.s2_ndvi)) / (E["wet_exp"]["i"] * np.exp(E["wet_exp"]["s"] * B.s2_ndvi) - E["dry_exp"]["i"] * np.exp(E["dry_exp"]["s"] * B.s2_ndvi))
chk("OPTRAM W mostly within [0,1]", ((w > -0.05) & (w < 1.05)).mean() > 0.95, f"share {((w > -0.05) & (w < 1.05)).mean():.2f}, range {w.min():.2f}..{w.max():.2f}")
S = pd.read_csv(RQ3 / "rq3_optram_v1/optram_scores_v1.csv")
chk("OPTRAM scores CI bracket R", ((S.R >= S.R_lo - 0.02) & (S.R <= S.R_hi + 0.02)).all())
V = pd.DataFrame(out, columns=["check", "result", "detail"]); V.to_csv(HERE / "verify_rq3_robustness_v1.csv", index=False); print(V.to_string(index=False))
