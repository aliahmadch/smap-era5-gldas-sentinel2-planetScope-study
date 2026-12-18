"""Box 4 step 4 (RQ2), master v3. Settings fixed in the analysis plan (10 Dec 2026) before results were read.
Relative dryness = percentile of a series within its own plot-year season (rank / n of valid days).
Dry alarm = percentile < 0.30 (sensitivity 0.20, 0.40).
Sources: probe, SMAP L4, ERA5-Land, GLDAS, and a no-satellite baseline water balance (no parameters fitted):
  main  "water_balance_rain_ETo": S(t) = min(S(t-1) + rain(t) - ETo(t), TAW), no lower limit (a running deficit), so it
        never sits on a floor; ties at a floor would push > 30 % of days below the 30th percentile and inflate hits.
  sens. "bucket_clipped": same but clipped at 0 (classic bucket). In dry 2025 it sits at 0 on 54 % of days (ties).
  TAW = (0.22 - 0.08) x 600 mm = 84 mm (confirmed FC/PWP, 0-60 cm), S = TAW at season start, rain = Kensington,
  ETo = trial weather file Sheet2 (2 missing days linearly interpolated).
(A) Irrigation timing, all logged irrigation days 2024-25 on probe days: hit = alarm on d-1 (the day before the farmer
    irrigated). Lead = days since the alarm run started (hits). Late = days from d to the next alarm onset (<= 10 d), else miss.
    CI: resample irrigation DATES (both plots of a date together), 2,000 reps.
(B) Daily agreement with the probe's own dry periods, all 9 plot-years (covers 2023 and Dryland): POD, FAR, Cohen's kappa.
    CI: stationary block bootstrap of days (mean block 14 d) within season, same indices for all plots.
Main: 2025 Dryland 10 cm excluded. Targets: profile (primary, root zone) and shallow."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S0 = ROOT / "3_product_agreement" / "box4_step0_v3"; OUT = ROOT / "4_dry_alarms" / "box4_step4_v3"; OUT.mkdir(exist_ok=True)
L = pd.read_csv(S0 / "box4_analysis_long.csv")
B = 2000; rng = np.random.default_rng(20261210); TAW = 84.0
PRODS = ("SMAP_L4", "ERA5_Land", "GLDAS_Noah"); SRC = ("probe",) + PRODS + ("water_balance_rain_ETo", "bucket_clipped")
grids = {y: np.sort(L.loc[L.year == y, "date_utc"].unique()) for y in (2023, 2024, 2025)}

# ---- daily table on the season grid: one row per plot x target x date, columns per source
wide = []
for (plot, tgt, y), g in L.groupby(["plot", "target", "year"]):
    base = pd.DataFrame({"date_utc": grids[y]})
    s = g[g["product"] == "SMAP_L4"][["date_utc", "obs", "rain_mm", "eto_mm", "irrigation_mm"]].rename(columns={"obs": "probe"})
    base = base.merge(s, on="date_utc", how="left")
    for p in PRODS: base = base.merge(g[g["product"] == p][["date_utc", "prod"]].rename(columns={"prod": p}), on="date_utc", how="left")
    base["plot"], base["target"], base["year"] = plot, tgt, y
    wide.append(base)
W = pd.concat(wide, ignore_index=True)
# rain / ETo are shared: fill from any plot on that date
met = L.drop_duplicates("date_utc").set_index("date_utc")[["rain_mm", "eto_mm"]]
W["rain_mm"] = W.date_utc.map(met.rain_mm); W["eto_mm"] = W.date_utc.map(met.eto_mm)
# bucket per year (same for all plots); computed on consecutive calendar days
bk, bk0 = {}, {}
for y in grids:
    d = pd.DataFrame({"date": pd.date_range(grids[y][0], grids[y][-1])}); d["date_utc"] = d.date.dt.strftime("%Y-%m-%d")
    d["rain"] = d.date_utc.map(met.rain_mm).fillna(0)       # season days off the probe grid: none expected
    d["eto"] = d.date_utc.map(met.eto_mm).interpolate(limit_direction="both")
    S, S0_, out, out0 = TAW, TAW, [], []
    for r_, e_ in zip(d.rain, d.eto):
        S = min(S + r_ - e_, TAW); S0_ = min(max(S0_ + r_ - e_, 0), TAW); out.append(S); out0.append(S0_)
    bk.update(dict(zip(d.date_utc, out))); bk0.update(dict(zip(d.date_utc, out0)))
W["water_balance_rain_ETo"] = W.date_utc.map(bk); W["bucket_clipped"] = W.date_utc.map(bk0)
W["main"] = ~((W.year == 2025) & (W["plot"] == "Dryland") & (W.target == "shallow"))
for s in SRC:
    v = W[s].where(W.probe.notna() & W[s].notna())
    W["pct_" + s] = v.groupby([W["plot"], W.target, W.year]).rank(pct=True)
W.to_csv(OUT / "rq2_daily_relative_dryness.csv", index=False)

# ---- (A) irrigation timing
def runs_onset(alarm):
    """onset index of the alarm run containing each day (NaN when not in alarm)"""
    on = np.full(len(alarm), np.nan); start = None
    for i, a in enumerate(alarm):
        if a: start = i if start is None else start; on[i] = start
        else: start = None
    return on
rowsA = []
for thr in (0.2, 0.3, 0.4):
    for (plot, tgt, y), g in W[W.main & (W.year >= 2024) & (W["plot"] != "Dryland")].groupby(["plot", "target", "year"]):
        g = g.reset_index(drop=True); dates = pd.to_datetime(g.date_utc)
        for s in SRC:
            pct = g["pct_" + s].values; alarm = np.where(np.isnan(pct), False, pct < thr); on = runs_onset(alarm)
            for i in np.where(g.irrigation_mm.fillna(0) > 0)[0]:
                if i == 0 or (dates[i] - dates[i - 1]).days != 1 or np.isnan(pct[i - 1]): continue
                hit = bool(alarm[i - 1]); lead = (i - on[i - 1]) if hit else np.nan
                late = np.nan
                if not hit:
                    nxt = [k for k in range(i, min(i + 11, len(g))) if alarm[k] and (k == 0 or not alarm[k - 1])]
                    late = (nxt[0] - i) if nxt else np.nan
                rowsA.append(dict(threshold=thr, plot=plot, target=tgt, year=y, date=g.date_utc[i], irrigation_mm=g.irrigation_mm[i],
                                  source=s, pct_day_before=pct[i - 1], hit=hit, lead_days=lead, late_days=late,
                                  outcome="hit" if hit else ("late" if np.isfinite(late) else "miss")))
A = pd.DataFrame(rowsA); A.to_csv(OUT / "rq2_irrigation_events_alarm.csv", index=False)
sumA = []
for (thr, tgt, s), g in A.groupby(["threshold", "target", "source"]):
    dates = g.date.unique()
    def stats(h): return dict(hit=h.hit.mean(), late=(h.outcome == "late").mean(), miss=(h.outcome == "miss").mean(),
                              median_lead=h.lead_days.median(), median_pct=h.pct_day_before.median())
    est = stats(g); bs = {k: [] for k in est}
    idx = {d: np.where(g.date.values == d)[0] for d in dates}
    for _ in range(B):
        pick = rng.choice(dates, len(dates)); h = g.iloc[np.concatenate([idx[d] for d in pick])]
        for k, v in stats(h).items(): bs[k].append(v)
    for k, v in est.items():
        lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
        sumA.append(dict(threshold=thr, target=tgt, source=s, n_events=len(g), metric=k, estimate=v, ci_lo=lo, ci_hi=hi))
SA = pd.DataFrame(sumA); SA.to_csv(OUT / "rq2_irrigation_timing_summary.csv", index=False)

# ---- (B) daily agreement with the probe's own dry periods
def stat_boot(n, mb):
    idx = np.empty(n, dtype=int); idx[0] = rng.integers(n)
    for t in range(1, n): idx[t] = rng.integers(n) if rng.random() < 1 / mb else (idx[t - 1] + 1) % n
    return idx
BIDX = {y: np.array([stat_boot(len(grids[y]), 14) for _ in range(B)]) for y in grids}
def agree(o, p):
    k = ~(np.isnan(o) | np.isnan(p)); o, p = o[k] < thr, p[k] < thr
    a, b, c, d = (o & p).sum(), (~o & p).sum(), (o & ~p).sum(), (~o & ~p).sum(); n = a + b + c + d
    po = (a + d) / n; pe = ((a + b) * (a + c) + (c + d) * (b + d)) / n ** 2
    return dict(POD=a / max(a + c, 1), FAR=b / max(a + b, 1), kappa=(po - pe) / (1 - pe) if pe < 1 else np.nan)
rowsB = []
arr = {}
for (plot, tgt, y), g in W.groupby(["plot", "target", "year"]):
    g = g.set_index("date_utc").reindex(grids[y])
    for s in SRC: arr[(plot, tgt, y, s)] = g["pct_" + s].values.astype(float)
for thr in (0.2, 0.3, 0.4):
    for tgt in ("profile", "shallow"):
        for scope, plots in (("rainfed", ["Dryland"]), ("irrigated", ["AquaSpy", "Water Schedule"]), ("all", ["AquaSpy", "Water Schedule", "Dryland"])):
            mem = [(pl, y) for pl in plots for y in grids if not (pl == "Dryland" and y == 2025 and tgt == "shallow")]
            for s in SRC[1:]:
                cat = lambda src, sel=None: np.concatenate([arr[(pl, tgt, y, src)] if sel is None else arr[(pl, tgt, y, src)][sel[y]] for pl, y in mem])
                est = agree(cat("probe"), cat(s)); bs = {k: [] for k in est}
                for b in range(B):
                    sel = {y: BIDX[y][b] for y in grids}
                    for k, v in agree(cat("probe", sel), cat(s, sel)).items(): bs[k].append(v)
                for k, v in est.items():
                    lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
                    rowsB.append(dict(threshold=thr, target=tgt, scope=scope, source=s, metric=k, estimate=v, ci_lo=lo, ci_hi=hi,
                                      n_days=int(np.isfinite(cat("probe")).sum())))
SB = pd.DataFrame(rowsB); SB.to_csv(OUT / "rq2_dry_period_agreement.csv", index=False)
pd.set_option("display.width", 250)
print(A[(A.threshold == 0.3) & (A.source == "probe")].groupby(["target"]).size().to_dict(), "irrigation events used per target")
print(SA[SA.threshold == 0.3].pivot_table(index=["target", "source"], columns="metric", values="estimate").round(2))
print(SB[(SB.threshold == 0.3)].pivot_table(index=["target", "scope", "source"], columns="metric", values="estimate").round(2))
