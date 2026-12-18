"""Independent re-check of Box 4 steps 3-4 (master v3). Starts from the master v3 CSV, not the step-0 long table."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
M = pd.read_csv(ROOT / "2_water_inputs" / "master_v3_utc" / "AquaFuse_Master_Matched_v3_2023-2025.csv")
E = pd.read_csv(ROOT / "3_product_agreement" / "box4_step3_v3" / "rq1_storm_events.csv")
D = pd.read_csv(ROOT / "3_product_agreement" / "box4_step3_v3" / "rq1_drydowns.csv")
A = pd.read_csv(ROOT / "4_dry_alarms" / "box4_step4_v3" / "rq2_irrigation_events_alarm.csv")
W = pd.read_csv(ROOT / "4_dry_alarms" / "box4_step4_v3" / "rq2_daily_relative_dryness.csv")
SB = pd.read_csv(ROOT / "4_dry_alarms" / "box4_step4_v3" / "rq2_dry_period_agreement.csv")
OUT = ROOT / "3_product_agreement" / "box4_verify_v3"; OUT.mkdir(exist_ok=True)
PC = {"SMAP_L4": "smap_l4_vwc_m3_m3", "ERA5_Land": "era5_land_vwc_m3_m3", "GLDAS_Noah": "gldas_noah_v21_vwc_m3_m3", "probe": "aquaspy_vwc_m3_m3"}
res = []
def chk(n, ok, d=""): res.append((n, "PASS" if ok else "FAIL", d))
rain = M.drop_duplicates("date_utc").set_index("date_utc").kensington_rain_utc_day_mm.sort_index()

# 1. storm count by a different loop (string dates, explicit day arithmetic); storms absent from the event file must
#    have no eligible plot (irrigation logged in the window, or no probe value on the day before)
st = []
for y in (2023, 2024, 2025):
    r = rain[rain.index.str.startswith(str(y))]; ds = pd.to_datetime(r.index); vals = r.values; i = 1
    while i < len(vals):
        if vals[i] >= 1 and vals[i - 1] < 1 and (ds[i] - ds[i - 1]).days == 1:
            tot, j = vals[i], i
            while j + 1 < len(vals) and vals[j + 1] >= 1 and (ds[j + 1] - ds[j]).days == 1: j += 1; tot += vals[j]
            if tot >= 5: st.append((r.index[i], r.index[j]))
            i = j + 1
        else: i += 1
absent = [s_ for s_ in st if s_[0] not in set(E.storm_start)]
def eligible(s_, plot):
    g = M[(M.treatment == plot) & (M.target == "profile")].set_index("date_utc")
    pre = (pd.Timestamp(s_[0]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    win = [d for d in pd.date_range(pre, pd.Timestamp(s_[1]) + pd.Timedelta(days=2)).strftime("%Y-%m-%d") if d in g.index]
    return pre in g.index and not (g.loc[win, "irrigation_mm"].fillna(0) > 0).any()
ok = set(E.storm_start) <= {s_[0] for s_ in st} and not any(eligible(s_, p) for s_ in absent for p in ("AquaSpy", "Water Schedule", "Dryland"))
chk("storms recomputed; absent storms have no eligible plot", ok, f"recount {len(st)}, in file {E.storm_start.nunique()}, absent {absent}")

# 2. 25 random storm jumps recomputed from master
smp = E.sample(25, random_state=3); worst = 0
for _, r in smp.iterrows():
    g = M[(M.treatment == r["plot"]) & (M.target == r.target)].set_index("date_utc")[PC[r.series]]
    pre = g[(pd.Timestamp(r.storm_start) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")]
    win = g[[d for d in pd.date_range(r.storm_start, pd.Timestamp(r.storm_end) + pd.Timedelta(days=2)).strftime("%Y-%m-%d") if d in g.index]]
    worst = max(worst, abs((win.max() - pre) - r.jump))
chk("25 random storm jumps match master", worst < 1e-12, f"max diff {worst:.1e}")

# 3. 25 random drydown slopes recomputed
smp = D.sample(25, random_state=4); worst = 0
for _, r in smp.iterrows():
    g = M[(M.treatment == r["plot"]) & (M.target == r.target)].set_index("date_utc")[PC[r.series]]
    days = pd.date_range(r.start, periods=int(r.days)).strftime("%Y-%m-%d"); v = g.reindex(days).values; t = np.arange(len(v)); k = np.isfinite(v)
    worst = max(worst, abs(np.polyfit(t[k], v[k], 1)[0] - r.slope))
chk("25 random drydown slopes match master", worst < 1e-12, f"max diff {worst:.1e}")
chk("no drydown spell contains rain >= 1 mm",
    all((rain.reindex(pd.date_range(r.start, periods=int(r.days)).strftime("%Y-%m-%d")).fillna(0) < 1).all() for _, r in D.drop_duplicates(["start", "plot"]).iterrows()))

# 4. water balance recomputed independently, and base rates
met = M.drop_duplicates("date_utc").set_index("date_utc")[["kensington_rain_utc_day_mm", "eto_mm"]].sort_index()
worst = 0
for y in (2023, 2024, 2025):
    m = met[met.index.str.startswith(str(y))]; e = m.eto_mm.interpolate(limit_direction="both"); S = 84.0
    for d, rr, ee in zip(m.index, m.kensington_rain_utc_day_mm, e):
        S = min(S + rr - ee, 84.0)
        v = W.loc[W.date_utc == d, "water_balance_rain_ETo"].iloc[0]; worst = max(worst, abs(v - S))
chk("water balance recomputed (no lower limit)", worst < 1e-9, f"max diff {worst:.1e}")
w = W[W.main]
br = {s: (w["pct_" + s] < 0.3).sum() / w["pct_" + s].notna().sum() for s in ["probe", "SMAP_L4", "ERA5_Land", "GLDAS_Noah", "water_balance_rain_ETo"]}
chk("alarm base rate 0.25-0.31 for every main source", all(0.25 <= v <= 0.31 for v in br.values()), str({k: round(v, 3) for k, v in br.items()}))

# 5. hits for all 47 profile events recomputed (SMAP and probe), percentiles by explicit rank
bad = 0
for _, r in A[(A.threshold == 0.3) & (A.target == "profile") & A.source.isin(["SMAP_L4", "probe"])].iterrows():
    g = M[(M.treatment == r["plot"]) & (M.target == "profile") & (M.year == r.year)].dropna(subset=["aquaspy_vwc_m3_m3", PC[r.source]])
    v = g.set_index("date_utc")[PC[r.source]]; prev = (pd.Timestamp(r.date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    pct = (v.rank()[prev]) / len(v)
    bad += int((pct < 0.3) != r.hit) + int(abs(pct - r.pct_day_before) > 1e-12)
chk("47 x 2 irrigation-event hits recomputed", bad == 0, f"mismatches {bad}")
chk("47 irrigation events per target", (A[(A.threshold == 0.3) & (A.source == "probe")].groupby("target").size() == 47).all())

# 6. kappa for rainfed profile, SMAP, recomputed with crosstab
w = W[(W["plot"] == "Dryland") & (W.target == "profile")].dropna(subset=["pct_probe", "pct_SMAP_L4"])
ct = pd.crosstab(w.pct_probe < 0.3, w.pct_SMAP_L4 < 0.3).values; n = ct.sum(); po = np.trace(ct) / n
pe = (ct.sum(0) * ct.sum(1)).sum() / n ** 2; kap = (po - pe) / (1 - pe)
ref = SB[(SB.threshold == 0.3) & (SB.target == "profile") & (SB.scope == "rainfed") & (SB.source == "SMAP_L4") & (SB.metric == "kappa")].estimate.iloc[0]
chk("rainfed profile kappa (SMAP) recomputed", abs(kap - ref) < 1e-12, f"{kap:.4f} vs {ref:.4f}")
R = pd.DataFrame(res, columns=["check", "result", "detail"]); R.to_csv(OUT / "verify_report_steps3_4.csv", index=False)
print(R.to_string()); sys.exit(0 if (R.result == "PASS").all() else 1)
