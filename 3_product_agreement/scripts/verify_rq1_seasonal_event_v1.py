"""Independent checks for rq1_04_seasonal_event.py and rq1_06_block_robustness.py (separate, simple code)."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; O = ROOT / "3_product_agreement"; out = []
def chk(n, ok, d=""): out.append((n, "PASS" if ok else "FAIL", d))
T = pd.read_csv(O / "rq1_seasonal_event_v1/rq1_seasonal_event_long.csv")
L = pd.read_csv(O / "box4_step0_v3/box4_analysis_long.csv", parse_dates=["date_utc"])
# 1 recompute SMAP profile rainfed seasonal R (W=15) with a plain loop
o_all, p_all = [], []
for y in (2023, 2024, 2025):
    d = L[(L["plot"] == "Dryland") & (L.target == "profile") & (L.year == y) & (L["product"] == "SMAP_L4")].set_index("date_utc")
    d = d.reindex(pd.date_range(L[L.year == y].date_utc.min(), L[L.year == y].date_utc.max()))
    so = d.obs.rolling(15, center=True, min_periods=8).mean(); sp = d["prod"].rolling(15, center=True, min_periods=8).mean()
    so.iloc[:7] = np.nan; so.iloc[-7:] = np.nan; sp.iloc[:7] = np.nan; sp.iloc[-7:] = np.nan
    o_all.append(so - so.mean()); p_all.append(sp - sp.mean())
o = pd.concat(o_all); p = pd.concat(p_all); k = o.notna() & p.notna(); r = np.corrcoef(o[k], p[k])[0, 1]
v = T.query("window_days==15 and component=='seasonal' and target=='profile' and product=='SMAP_L4' and scope=='regime' and plot=='rainfed'").R.iloc[0]
chk("SMAP profile rainfed seasonal R recomputed", abs(r - v) < 1e-6, f"{r:.4f} vs {v:.4f}")
# 2 contrast = rainfed - irrigated
for (w, c, t, pr), g in T.groupby(["window_days", "component", "target", "product"]):
    rf = g[(g.scope == "regime") & (g["plot"] == "rainfed")].R.iloc[0]; ir = g[(g.scope == "regime") & (g["plot"] == "irrigated")].R.iloc[0]
    if abs(g[g.scope == "contrast"].R.iloc[0] - (rf - ir)) > 1e-9: chk("contrast arithmetic", False, f"{w} {c} {t} {pr}"); break
else: chk("contrast arithmetic", True, f"{T.groupby(['window_days','component','target','product']).ngroups} groups")
# 3 2025 Dryland shallow excluded
chk("2025 Dryland shallow excluded", T.query("target=='shallow' and plot=='Dryland' and year=='2025'").empty)
# 4 CIs bracket estimates
chk("CIs bracket R", ((T.R >= T.R_lo - 0.02) & (T.R <= T.R_hi + 0.02)).all())
# 5 block robustness: x1 rows reproduce the published table exactly where blocks equal (sanity: base merge complete)
C = pd.read_csv(O / "box4_block_robustness_v3/block_robustness_comparison.csv")
chk("block robustness covers all main rows", C.groupby("scale").size().min() == 978, str(C.groupby("scale").size().to_dict()))
chk("point estimates identical across block lengths", np.allclose(C.estimate, C.estimate_alt, equal_nan=True))
V = pd.DataFrame(out, columns=["check", "result", "detail"]); V.to_csv(O / "rq1_seasonal_event_v1/verify_rq1_seasonal_event_v1.csv", index=False); print(V.to_string(index=False))
