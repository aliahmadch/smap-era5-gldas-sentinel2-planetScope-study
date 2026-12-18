"""Box 4 step 3 (RQ1 wetting/drying), master v3. Thresholds fixed before results were read (analysis plan, 10 Dec 2026):
STORMS: runs of consecutive days with Kensington rain >= 1 mm, total >= 5 mm, preceded by >= 1 day < 1 mm.
  Per plot, a storm is used only if no irrigation is logged from the day before the storm to 2 days after it
  (2023 irrigated plots: log unknown -> flagged irrig_unknown, excluded from main, kept for sensitivity).
  pre = value on the day before the storm; jump = max(value, storm start .. storm end + 2 d) - pre; lag = days from
  storm start to that maximum. Jumps in z units (divided by the plot-year SD of the series) so probes and products
  compare. Response = jump > 0.5 SD of the series' own daily changes.
DRYDOWNS: runs of >= 4 consecutive days with rain < 1 mm and no irrigation (d0 = first such day, values d0..dn).
  Rate = OLS slope of value vs day (m3/m3/day and z/day). e-folding time tau from x(t) = a + b exp(-t/tau), fitted
  only for spells >= 6 days, kept when the fit converges away from the bounds (0.6 < tau < 57 d) and R2 > 0.8.
Comparison: per storm / spell pair (probe, product) on the same plot; Spearman across events, medians of
differences; 95 % CIs by resampling storm/spell DATES (clusters: all plots of one date together), 2,000 reps."""
import sys, numpy as np, pandas as pd, warnings
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
S0 = ROOT / "3_product_agreement" / "box4_step0_v3"; OUT = ROOT / "3_product_agreement" / "box4_step3_v3"; OUT.mkdir(exist_ok=True)
L = pd.read_csv(S0 / "box4_analysis_long.csv"); L["date"] = pd.to_datetime(L.date_utc)
PRODS = ("SMAP_L4", "ERA5_Land", "GLDAS_Noah"); B = 2000; rng = np.random.default_rng(20261210)
L["excluded"] = (L.year == 2025) & (L["plot"] == "Dryland") & (L.target == "shallow")

# daily grid per year (rain shared by all plots)
rain = L.drop_duplicates("date_utc").set_index("date").rain_mm.sort_index()
_SER = {k: g.set_index("date").sort_index() for k, g in L.groupby(["plot", "target", "product"])}
def series(plot, tgt, prod, col):
    return _SER[(plot, tgt, prod)][col]

# ---------------- storms
storms = []
for y in (2023, 2024, 2025):
    r = rain[rain.index.year == y]; days = r.index
    i = 0
    while i < len(r):
        if r.iloc[i] >= 1 and i > 0 and r.iloc[i - 1] < 1 and (days[i] - days[i - 1]).days == 1:
            j = i
            while j + 1 < len(r) and r.iloc[j + 1] >= 1 and (days[j + 1] - days[j]).days == 1: j += 1
            if r.iloc[i:j + 1].sum() >= 5: storms.append(dict(year=y, start=days[i], end=days[j], rain_mm=r.iloc[i:j + 1].sum()))
            i = j + 1
        else: i += 1
S = pd.DataFrame(storms)
rows = []
for _, s in S.iterrows():
    for plot in ("AquaSpy", "Water Schedule", "Dryland"):
        irr = series(plot, "shallow", "SMAP_L4", "irrigation_mm")
        w = irr[(irr.index >= s.start - pd.Timedelta(days=1)) & (irr.index <= s.end + pd.Timedelta(days=2))]
        unknown = plot != "Dryland" and s.year == 2023
        if (w.fillna(0) > 0).any(): continue
        for tgt in ("shallow", "profile"):
            if tgt == "shallow" and plot == "Dryland" and s.year == 2025: continue
            for name, prod, col in [("probe", "SMAP_L4", "obs")] + [(p, p, "prod") for p in PRODS]:
                x = series(plot, tgt, prod, col); dz = series(plot, tgt, prod, "d_" + col)
                xy = x[x.index.year == s.year]; sd = xy.std(); sdd = dz[dz.index.year == s.year].std()
                pre_day = s.start - pd.Timedelta(days=1)
                win = x[(x.index >= s.start) & (x.index <= s.end + pd.Timedelta(days=2))]
                if pre_day not in x.index or np.isnan(x.get(pre_day)) or win.notna().sum() < 2: continue
                jump = win.max() - x[pre_day]; lag = (win.idxmax() - s.start).days
                rows.append(dict(year=s.year, storm_start=s.start.date(), storm_end=s.end.date(), rain_mm=s.rain_mm, plot=plot, target=tgt,
                                 series=name, irrig_unknown=unknown, jump=jump, jump_z=jump / sd, lag_days=lag, responded=jump > 0.5 * sdd))
E = pd.DataFrame(rows); E.to_csv(OUT / "rq1_storm_events.csv", index=False)

# ---------------- drydowns
def expo(t, a, b, tau): return a + b * np.exp(-t / tau)
drows = []
for plot in ("AquaSpy", "Water Schedule", "Dryland"):
    irr = series(plot, "shallow", "SMAP_L4", "irrigation_mm")
    for y in (2023, 2024, 2025):
        r = rain[rain.index.year == y]; ir = irr[irr.index.year == y].reindex(r.index)
        dry = (r < 1) & ~(ir.fillna(0) > 0)
        unknown = plot != "Dryland" and y == 2023
        runs, cur = [], []
        for d, ok in dry.items():
            if ok and (not cur or (d - cur[-1]).days == 1): cur.append(d)
            else:
                if len(cur) >= 4: runs.append(cur)
                cur = [d] if ok else []
        if len(cur) >= 4: runs.append(cur)
        for run in runs:
            for tgt in ("shallow", "profile"):
                if tgt == "shallow" and plot == "Dryland" and y == 2025: continue
                for name, prod, col in [("probe", "SMAP_L4", "obs")] + [(p, p, "prod") for p in PRODS]:
                    x = series(plot, tgt, prod, col); sd = x[x.index.year == y].std()
                    v = x.reindex(run).values; t = np.arange(len(run), dtype=float); k = np.isfinite(v)
                    if k.sum() < 4: continue
                    slope = np.polyfit(t[k], v[k], 1)[0]; tau, r2 = np.nan, np.nan
                    if k.sum() >= 6:
                        try:
                            p0 = (v[k].min() - 0.1 * abs(np.ptp(v[k])), max(np.ptp(v[k]), 1e-4), 5.0)
                            pp, _ = curve_fit(expo, t[k], v[k], p0=p0, maxfev=5000, bounds=([-1, 0, 0.5], [1, 1, 60]))
                            fit = expo(t[k], *pp); r2 = 1 - ((v[k] - fit) ** 2).sum() / ((v[k] - v[k].mean()) ** 2).sum()
                            if 0.6 < pp[2] < 57 and r2 > 0.8 and slope < 0: tau = pp[2]   # drop fits at the 0.5 or 60 d bounds
                        except Exception: pass
                    drows.append(dict(year=y, start=run[0].date(), days=len(run), plot=plot, target=tgt, series=name, irrig_unknown=unknown,
                                      slope=slope, slope_z=slope / sd, tau_days=tau, tau_fit_r2=r2))
D = pd.DataFrame(drows); D.to_csv(OUT / "rq1_drydowns.csv", index=False)

# ---------------- comparisons
def paired(df, key, val, main=True):
    d = df[~df.irrig_unknown] if main else df
    P = d.pivot_table(index=key, columns="series", values=val, aggfunc="first")
    return P
def boot_cluster(P, fn, cl):
    lab = P.index.get_level_values(cl); ids = lab.unique()
    rows_of = {i: np.where(lab == i)[0] for i in ids}; out = []
    for _ in range(B):
        pick = rng.choice(len(ids), len(ids))
        idx = np.concatenate([rows_of[ids[j]] for j in pick])
        out.append(fn(P.iloc[idx]))
    return np.nanpercentile(out, [2.5, 97.5])
res = []
for main in (True, False):
    for tgt in ("shallow", "profile"):
        e = E[E.target == tgt]
        Pj = paired(e, ["storm_start", "plot"], "jump_z", main); Pl = paired(e, ["storm_start", "plot"], "lag_days", main)
        Pr = paired(e, ["storm_start", "plot"], "responded", main).astype(float)
        dd = D[D.target == tgt]; Ps = paired(dd, ["start", "plot"], "slope_z", main); Pt = paired(dd, ["start", "plot"], "tau_days", main)
        for p in PRODS:
            for lab, P, kind in (("storm jump (z)", Pj, "rho"), ("storm lag (days)", Pl, "meddiff"), ("storm detected", Pr, "agree"),
                                 ("drying rate (z/day)", Ps, "rho"), ("e-folding time tau (days)", Pt, "ratio")):
                Q = P[["probe", p]].dropna(); n = len(Q)
                if n < 5: res.append(dict(main=main, target=tgt, product=p, quantity=lab, n_pairs=n)); continue
                cl = Q.index.names[0]
                if kind == "rho": f = lambda q: spearmanr(q.iloc[:, 0], q.iloc[:, 1])[0]
                elif kind == "meddiff": f = lambda q: np.median(q.iloc[:, 1] - q.iloc[:, 0])
                elif kind == "agree": f = lambda q: ((q.iloc[:, 0] == 1) & (q.iloc[:, 1] == 1)).sum() / max((q.iloc[:, 0] == 1).sum(), 1)
                else: f = lambda q: np.median(q.iloc[:, 1] / q.iloc[:, 0])
                est = f(Q); lo, hi = boot_cluster(Q, f, cl)
                res.append(dict(main=main, target=tgt, product=p, quantity=lab, n_pairs=n,
                                statistic={"rho": "Spearman rho, probe vs product", "meddiff": "median(product - probe)",
                                           "agree": "share of probe-detected storms also detected by product", "ratio": "median(product / probe)"}[kind],
                                estimate=est, ci_lo=lo, ci_hi=hi, probe_median=np.nanmedian(Q.iloc[:, 0]), product_median=np.nanmedian(Q.iloc[:, 1])))
R = pd.DataFrame(res); R.to_csv(OUT / "rq1_event_comparison.csv", index=False)
print(len(S), "storms;", E[E.series == "probe"].groupby(["target", "irrig_unknown"]).size().to_dict(), "probe storm-plot pairs")
print(D[D.series == "probe"].groupby(["target", "irrig_unknown"]).size().to_dict(), "probe drydown spells;",
      D[(D.series == "probe")].tau_days.notna().groupby(D.target).sum().to_dict(), "with tau")
print(E[E.series == "probe"].groupby("target").responded.mean().round(2).to_dict(), "probe storm response rate")
print(R[R.main].round(3).to_string())
