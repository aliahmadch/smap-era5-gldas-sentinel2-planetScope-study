"""Independent re-check of Box 4 steps 0-2. Different code path: starts from the master CSV and raw workbook, not the
step-0 long table; uses scipy for correlations. Writes box4_verify/verify_report.csv; exits non-zero on any FAIL."""
import sys, numpy as np, pandas as pd
from pathlib import Path
VER = sys.argv[1] if len(sys.argv) > 1 else "v3"
SUF = "" if VER == "v2" else "_v3"; SHIFT_H = 3 if VER == "v2" else 0
MAINV = "main_clock+3h" if VER == "v2" else "main_clock_UTC_v3"
from scipy.stats import pearsonr, spearmanr
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "3_product_agreement" / f"box4_verify{SUF}"; OUT.mkdir(exist_ok=True)
M = pd.read_csv(ROOT / "2_water_inputs" / "AquaFuse_Master_Matched_v2_2023-2025.csv") if VER == "v2" else pd.read_csv(ROOT / "2_water_inputs" / "master_v3_utc" / "AquaFuse_Master_Matched_v3_2023-2025.csv")
T = pd.read_csv(ROOT / "3_product_agreement" / f"box4_step1{SUF}" / "rq1_error_table_long.csv", dtype={"year": str})
G = pd.read_csv(ROOT / "3_product_agreement" / f"box4_step2{SUF}" / "rq1_regime_R_difference.csv", dtype={"year": str})
I = pd.read_csv(ROOT / "3_product_agreement" / f"box4_step2{SUF}" / "rq1_irrigation_day_response.csv")
PC = {"SMAP_L4": "smap_l4_vwc_m3_m3", "ERA5_Land": "era5_land_vwc_m3_m3", "GLDAS_Noah": "gldas_noah_v21_vwc_m3_m3"}
checks = []
def chk(name, ok, detail=""): checks.append(dict(check=name, result="PASS" if ok else "FAIL", detail=detail))
main = T[(T.variant == MAINV) & (~T.includes_dryland2025_shallow)]

# 1. every plot-year value metric recomputed from the master
worst = 0; nbad = 0
for prod, col in PC.items():
    for (yr, tgt, plot), g in M.groupby(["year", "target", "treatment"]):
        if yr == 2025 and plot == "Dryland" and tgt == "shallow": continue
        g = g.dropna(subset=["aquaspy_vwc_m3_m3", col]); o, p = g.aquaspy_vwc_m3_m3.values, g[col].values
        e = p - o; ref = dict(bias=e.mean(), RMSE=np.sqrt((e**2).mean()), R=pearsonr(o, p)[0], Spearman_rho=spearmanr(o, p)[0], SD_ratio=p.std()/o.std())
        ref["ubRMSE"] = np.sqrt(ref["RMSE"]**2 - ref["bias"]**2)
        row = main[(main.view == "value") & (main["product"] == prod) & (main.target == tgt) & (main["plot"] == plot) & (main.year == str(yr))]
        if row.n.iloc[0] != len(o): nbad += 1
        for k, v in ref.items():
            worst = max(worst, abs(row[row.metric == k].estimate.iloc[0] - v))
chk("plot-year value metrics match scipy recompute (51 groups x 6 metrics)", worst < 1e-9 and nbad == 0, f"max abs diff {worst:.2e}; n mismatches {nbad}")

# 2. change metrics: recompute with explicit consecutive-day test
worst = 0
for prod, col in PC.items():
    for (yr, tgt, plot), g in M.groupby(["year", "target", "treatment"]):
        if yr == 2025 and plot == "Dryland" and tgt == "shallow": continue
        g = g.sort_values("date_utc"); dt = pd.to_datetime(g.date_utc)
        cons = (dt - dt.shift(1)).dt.days == 1
        do = g.aquaspy_vwc_m3_m3.diff()[cons]; dp = g[col].diff()[cons]; k = do.notna() & dp.notna()
        R = pearsonr(do[k], dp[k])[0]
        row = main[(main.view == "change") & (main["product"] == prod) & (main.target == tgt) & (main["plot"] == plot) & (main.year == str(yr)) & (main.metric == "R")]
        worst = max(worst, abs(row.estimate.iloc[0] - R))
chk("plot-year change R matches recompute", worst < 1e-9, f"max abs diff {worst:.2e}")

# 3. pooled anomaly R (regime) recomputed
worst = 0
for prod, col in PC.items():
    for tgt in ("shallow", "profile"):
        for reg, plots in (("irrigated", ["AquaSpy", "Water Schedule"]), ("rainfed", ["Dryland"])):
            g = M[(M.target == tgt) & M.treatment.isin(plots)].dropna(subset=["aquaspy_vwc_m3_m3", col]).copy()
            g = g[~((g.year == 2025) & (g.treatment == "Dryland") & (g.target == "shallow"))]
            for c in ("aquaspy_vwc_m3_m3", col): g[c] = g[c] - g.groupby(["treatment", "year"])[c].transform("mean")
            R = pearsonr(g.aquaspy_vwc_m3_m3, g[col])[0]
            row = main[(main.view == "anomaly") & (main["product"] == prod) & (main.target == tgt) & (main.scope == "regime") & (main["plot"] == reg) & (main.metric == "R")]
            worst = max(worst, abs(row.estimate.iloc[0] - R))
chk("pooled anomaly R by regime matches recompute", worst < 1e-9, f"max abs diff {worst:.2e}")

# 4. CIs contain the estimate and are ordered; bootstrap distributions sane
ci = T.dropna(subset=["ci_lo"])
frac_in = ((ci.ci_lo <= ci.estimate + 1e-12) & (ci.estimate <= ci.ci_hi + 1e-12)).mean()
chk("CI ordered (lo <= hi) for all rows", bool((ci.ci_lo <= ci.ci_hi).all()))
chk("estimate inside its CI for >= 97 % of rows", frac_in >= 0.97, f"{frac_in:.3f} of {len(ci)} rows")

# 5. step-2 dR equals difference of step-1 plot-year R (value view)
worst = 0
for _, r in G[(~G.includes_dryland2025_shallow) & (G.view == "value")].iterrows():
    a = main[(main.view == "value") & (main["product"] == r["product"]) & (main.target == r.target) & (main["plot"] == r.irrigated_plot) & (main.year == r.year) & (main.metric == "R")].estimate.iloc[0]
    b = main[(main.view == "value") & (main["product"] == r["product"]) & (main.target == r.target) & (main["plot"] == "Dryland") & (main.year == r.year) & (main.metric == "R")].estimate.iloc[0]
    worst = max(worst, abs(r.dR - (a - b)))
chk("step-2 dR consistent with step-1 R", worst < 1e-9, f"max abs diff {worst:.2e}")

# 6. irrigation-day counts: rain-free logged irrigation days recomputed from master
s = M[M.target == "shallow"].copy(); rain = s.drop_duplicates("date_utc").set_index("date_utc").kensington_rain_utc_day_mm
cnt = {}
for (plot, yr), g in s[(s.irrigation_mm > 0) & (s.year >= 2024)].groupby(["treatment", "year"]):
    n = 0
    for d in g.date_utc:
        dd = pd.Timestamp(d); win = [(dd + pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in (-1, 0, 1)]
        if rain.reindex(win).fillna(0).sum() < 1: n += 1
    cnt[(plot, yr)] = n
got = I[(I.target == "shallow") & I.series.str.startswith("probe_") & (I.series == "probe_" + I.irrigated_plot)].set_index(["irrigated_plot", "year"]).n_irrigation_days.to_dict()
# a day is only usable when d-1 and d+1 probe days exist, so got <= recount
chk("irrigation-day counts <= independent recount and total in 20-50", all(got[k] <= cnt[k] for k in got) and 20 <= sum(got.values()) <= 50, f"used {got}; recount {cnt}")

# 7. ten random probe days back to the raw 15-min workbook (clock shift per version, mean of M01, conversion)
TABS = {("AquaSpy", 2023): "2023 5A Aqua Spy ", ("Dryland", 2023): "2023 5D Dryland ", ("Water Schedule", 2023): "2023 5W Schedualed ",
        ("AquaSpy", 2024): "2024 5A Aqua Spy ", ("Dryland", 2024): "2024 5D Dryland", ("Water Schedule", 2024): "2024 5W Schedualed",
        ("AquaSpy", 2025): "2025 5A Aqua Spy", ("Dryland", 2025): "2025 5D Dryland", ("Water Schedule", 2025): "2025 5W Scheduled"}
rs = np.random.default_rng(7); smp = M[M.target == "shallow"].sample(10, random_state=7); worst = 0
for _, r in smp.iterrows():
    d = pd.read_excel(ROOT / "0_data_raw" / "aquaspy_probe_15min_2023-2025.xlsx", sheet_name=TABS[(r.treatment, r.year)], usecols=["Read Timestamp", "M01"])
    t = pd.to_datetime(d["Read Timestamp"]) + pd.Timedelta(hours=SHIFT_H)
    v = 0.157 + 0.00063 * d.M01[t.dt.strftime("%Y-%m-%d") == r.date_utc].mean()
    worst = max(worst, abs(v - r.aquaspy_vwc_m3_m3))
chk("10 random shallow probe days match raw 15-min data", worst < 1e-9, f"max abs diff {worst:.2e}")

R = pd.DataFrame(checks); R.to_csv(OUT / "verify_report.csv", index=False); print(R.to_string())
sys.exit(0 if (R.result == "PASS").all() else 1)
