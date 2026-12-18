"""OPTRAM benchmark, step 2: plot soil-moisture index W from the trapezoid and its agreement with the probes; same-row comparison with
the RQ3 ridge model M2 (products + PlanetScope).  W = (STR - STR_dry(NDVI)) / (STR_wet(NDVI) - STR_dry(NDVI)), linear and exponential edges
from rq3_03 (no probe data used to build W). Plot STR/NDVI = area-weighted S2 reflectance per plot (s2_plot_daily_v1 / rq3 tables).
Tests: (A) all S2 dates inside the probe seasons (rq3_s2_plot_day_v1): R of W vs probe level, and of W anomaly (within plot-season over
S2 dates) vs probe anomaly; (B) the PlanetScope rows that have S2 within +/-1 day: R(W anomaly) vs R(M2 LOYO prediction) on IDENTICAL rows.
95 % CIs: date-cluster bootstrap within season, 2000 reps, seed 20261211. 2025 Dryland 10 cm excluded for shallow (main rule)."""
import json, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; RQ3 = HERE.parent
E = json.load(open(HERE / "optram_edges_v1.json"))
def W(nd, st, kind):
    if kind == "linear": d = E["dry_linear"]["i"] + E["dry_linear"]["s"] * nd; w = E["wet_linear"]["i"] + E["wet_linear"]["s"] * nd
    else: d = E["dry_exp"]["i"] * np.exp(E["dry_exp"]["s"] * nd); w = E["wet_exp"]["i"] * np.exp(E["wet_exp"]["s"] * nd)
    return (st - d) / (w - d)
rng = np.random.default_rng(20261211)
def boot(D, f, nb=2000):
    by = {s: [D.index[D.date_utc == d].values for d in D[D.season == s].date_utc.unique()] for s in D.season.unique()}; out = []
    for _ in range(nb):
        idx = np.concatenate([by[s][k] for s in by for k in rng.integers(0, len(by[s]), len(by[s]))]); out.append(f(D.loc[idx]))
    return np.percentile(out, [2.5, 97.5])
r = lambda a, b: np.corrcoef(a, b)[0, 1]
rows = []
Bt = pd.read_csv(RQ3 / "rq3_table/rq3_s2_plot_day_v1.csv", parse_dates=["date_utc"]); Bt["season"] = Bt.date_utc.dt.year
for kind in ["linear", "exp"]:
    Bt[f"W_{kind}"] = W(Bt.s2_ndvi, Bt.s2_str, kind); Bt[f"Wa_{kind}"] = Bt[f"W_{kind}"] - Bt.groupby(["season", "treatment"])[f"W_{kind}"].transform("mean")
for t in ["shallow", "profile"]:
    D = Bt.dropna(subset=[f"probe_{t}"]).copy()
    if t == "shallow": D = D[D.main_analysis_shallow]
    D = D.reset_index(drop=True)
    for kind in ["linear", "exp"]:
        for lab, x, y in [("level", f"W_{kind}", f"probe_{t}"), ("anomaly", f"Wa_{kind}", f"probe_anom_{t}")]:
            lo, hi = boot(D, lambda z: r(z[x], z[y]))
            per = {f"R_{s}": round(r(D[D.season == s][x], D[D.season == s][y]), 3) for s in sorted(D.season.unique())}
            rows.append(dict(test="A_all_S2_dates", target=t, method=f"OPTRAM_{kind}", view=lab, n=len(D), n_dates=D.date_utc.nunique(), R=round(r(D[x], D[y]), 3), R_lo=round(lo, 3), R_hi=round(hi, 3), **per))
P = pd.read_csv(RQ3 / "rq3_models_v1/rq3_model_predictions_v1.csv", parse_dates=["date_utc"])
A = pd.read_csv(RQ3 / "rq3_table/rq3_ps_plot_day_v1.csv", parse_dates=["date_utc"])
for t in ["shallow", "profile"]:
    m = P[(P.target == t) & (P.model == "ridge") & (P.cv == "LOYO") & (P.subset == "S2_days") & (P.features == "M2_products+PS")]
    D = m.merge(A[["date_utc", "treatment", "season", "s2_ndvi", "s2_str"]], on=["date_utc", "treatment"]).reset_index(drop=True)
    for kind in ["linear", "exp"]:
        D["Wk"] = W(D.s2_ndvi, D.s2_str, kind); D["Wa"] = D.Wk - D.groupby(["season", "treatment"]).Wk.transform("mean")
        lo, hi = boot(D, lambda z: r(z.Wa, z.obs)); rows.append(dict(test="B_same_rows_as_M2", target=t, method=f"OPTRAM_{kind}", view="anomaly", n=len(D), n_dates=D.date_utc.nunique(), R=round(r(D.Wa, D.obs), 3), R_lo=round(lo, 3), R_hi=round(hi, 3)))
        dlo, dhi = boot(D, lambda z: r(z.pred, z.obs) - r(z.Wa, z.obs))
        rows.append(dict(test="B_same_rows_as_M2", target=t, method=f"DIFF R: M2 ridge - OPTRAM_{kind}", view="anomaly", n=len(D), R=round(r(D.pred, D.obs) - r(D.Wa, D.obs), 3), R_lo=round(dlo, 3), R_hi=round(dhi, 3)))
    lo, hi = boot(D, lambda z: r(z.pred, z.obs)); rows.append(dict(test="B_same_rows_as_M2", target=t, method="M2 ridge (products+PS), LOYO", view="anomaly", n=len(D), n_dates=D.date_utc.nunique(), R=round(r(D.pred, D.obs), 3), R_lo=round(lo, 3), R_hi=round(hi, 3)))
R = pd.DataFrame(rows); R.to_csv(HERE / "optram_scores_v1.csv", index=False); pd.set_option("display.width", 220); print(R.to_string(index=False))
