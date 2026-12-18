"""Box 4 step 2 (RQ1): irrigated vs rainfed.
(a) Paired R difference (irrigated plot minus Dryland) per product x target x year, on daily values (within season) and
    day-to-day changes; pooled over years on anomalies/changes. Same stationary-bootstrap day indices for both plots
    (paired), mean block 14 d (values/anomalies) / 5 d (changes), 2,000 reps, seed 20261210.
(b) Irrigation-day response, 2024-25: 2-day change D2(d) = x(d+1) - x(d-1) (robust to the logger clock question),
    standardised by the SD of D2 over that plot-year series. Irrigation days I: logged irrigation on d, Kensington rain
    d-1..d+1 < 1 mm. Control days C: no irrigation d-2..d+1, rain d-1..d+1 < 1 mm. Mean z-D2 on I and C, difference I-C,
    for the probe and each product; Dryland probe on the same calendar days as a natural control.
    CIs: iid resampling of I and C days separately (events are >= 2 days apart), 2,000 reps.
Main = 2025 Dryland shallow excluded; sensitivity rows include it."""
import sys, numpy as np, pandas as pd
from pathlib import Path
VER = sys.argv[1] if len(sys.argv) > 1 else "v3"
SUF = "" if VER == "v2" else "_v3"
ROOT = Path(__file__).resolve().parents[2]
S0 = ROOT / "3_product_agreement" / f"box4_step0{SUF}"; OUT = ROOT / "3_product_agreement" / f"box4_step2{SUF}"; OUT.mkdir(exist_ok=True)
B, SEED = 2000, 20261210
L = pd.read_csv(S0 / "box4_analysis_long.csv")
PRODS = ("SMAP_L4", "ERA5_Land", "GLDAS_Noah")
grids = {y: np.sort(L.loc[L.year == y, "date_utc"].unique()) for y in (2023, 2024, 2025)}
def stat_boot(n, mb, rng):
    idx = np.empty(n, dtype=int); idx[0] = rng.integers(n)
    for t in range(1, n): idx[t] = rng.integers(n) if rng.random() < 1 / mb else (idx[t - 1] + 1) % n
    return idx
rng = np.random.default_rng(SEED)
BOOT = {mb: {y: np.array([stat_boot(len(grids[y]), mb, rng) for _ in range(B)]) for y in grids} for mb in (14, 5)}
def arr(prod, plot, tgt, y, col):
    d = L[(L["product"] == prod) & (L["plot"] == plot) & (L.target == tgt) & (L.year == y)]
    g = pd.DataFrame({"date_utc": grids[y]}).merge(d[["date_utc", col]], on="date_utc", how="left")
    return g[col].values.astype(float)
def r(o, p):
    k = np.isfinite(o) & np.isfinite(p)
    return np.corrcoef(o[k], p[k])[0, 1] if k.sum() > 10 else np.nan

# ---------------- (a) paired R differences
rows = []
for incl in (False, True):
    for prod in PRODS:
        for tgt in ("shallow", "profile"):
            for view, (oc, pc, mb) in {"value": ("obs", "prod", 14), "change": ("d_obs", "d_prod", 5), "anomaly": ("a_obs", "a_prod", 14)}.items():
                years_dry = [y for y in (2023, 2024, 2025) if incl or not (tgt == "shallow" and y == 2025)]
                for irr in ("AquaSpy", "Water Schedule"):
                    sets = [(str(y), [y]) for y in years_dry] + [("all", years_dry)]
                    for ylab, ys in sets:
                        if view == "anomaly" and ylab != "all": continue
                        if view == "value" and ylab == "all": continue
                        P = {y: arr(prod, "Dryland", tgt, y, pc) for y in ys}
                        Oi = {y: arr(prod, irr, tgt, y, oc) for y in ys}; Od = {y: arr(prod, "Dryland", tgt, y, oc) for y in ys}
                        Pi = {y: arr(prod, irr, tgt, y, pc) for y in ys}
                        cat = lambda D, sel=None: np.concatenate([D[y] if sel is None else D[y][sel[y]] for y in ys])
                        ri, rd = r(cat(Oi), cat(Pi)), r(cat(Od), cat(P))
                        bs = []
                        for b in range(B):
                            sel = {y: BOOT[mb][y][b] for y in ys}
                            bs.append(r(cat(Oi, sel), cat(Pi, sel)) - r(cat(Od, sel), cat(P, sel)))
                        bs = np.array(bs); lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                        rows.append(dict(includes_dryland2025_shallow=incl, product=prod, target=tgt, view=view, irrigated_plot=irr, year=ylab,
                                         R_irrigated=ri, R_dryland=rd, dR=ri - rd, ci_lo=lo, ci_hi=hi, p_boot_dR_ge0=np.mean(bs >= 0)))
A = pd.DataFrame(rows); A.to_csv(OUT / "rq1_regime_R_difference.csv", index=False)

# ---------------- (b) irrigation-day response
base = L[L["product"] == "SMAP_L4"][["date_utc", "year", "plot", "target", "rain_mm", "irrigation_mm", "obs"]]
res, ev = [], []
for tgt in ("shallow", "profile"):
    for irr in ("AquaSpy", "Water Schedule"):
        for y in (2024, 2025):
            g = pd.DataFrame({"date_utc": grids[y]})
            def col(plot, c, prod="SMAP_L4"):
                d = L[(L["product"] == prod) & (L["plot"] == plot) & (L.target == tgt) & (L.year == y)][["date_utc", c]]
                return g.merge(d, on="date_utc", how="left")[c].values.astype(float)
            rain = col(irr, "rain_mm"); irrmm = col(irr, "irrigation_mm")
            # rain is shared; fill from any plot if missing
            rain = np.where(np.isnan(rain), col("Dryland", "rain_mm"), rain)
            n = len(g); dd = pd.to_datetime(g.date_utc)
            consec = np.r_[False, (dd.diff().dt.days.values[1:] == 1)]
            def D2(x):
                out = np.full(n, np.nan)
                for i in range(1, n - 1):
                    if consec[i] and consec[i + 1]: out[i] = x[i + 1] - x[i - 1]
                return out / np.nanstd(out)
            r3 = np.array([np.nansum(rain[max(i - 1, 0):i + 2]) for i in range(n)])
            irr_win = np.array([np.nansum(irrmm[max(i - 2, 0):i + 2]) for i in range(n)])
            I = (irrmm > 0) & (r3 < 1); C = (irr_win == 0) & (r3 < 1) & ~np.isnan(irrmm)
            series = {"probe_" + irr: D2(col(irr, "obs"))}
            if not (tgt == "shallow" and y == 2025): series["probe_Dryland"] = D2(col("Dryland", "obs"))
            for p in PRODS: series[p] = D2(col(irr, "prod", p))
            for name, x in series.items():
                xi, xc = x[I & np.isfinite(x)], x[C & np.isfinite(x)]
                bs = [rng.choice(xi, len(xi)).mean() - rng.choice(xc, len(xc)).mean() for _ in range(B)] if len(xi) > 1 else [np.nan]
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                res.append(dict(target=tgt, irrigated_plot=irr, year=y, series=name, n_irrigation_days=len(xi), n_control_days=len(xc),
                                mean_zD2_irrigation=xi.mean() if len(xi) else np.nan, mean_zD2_control=xc.mean(),
                                diff=(xi.mean() - xc.mean()) if len(xi) else np.nan, ci_lo=lo, ci_hi=hi,
                                share_rising_on_irrigation_days=(xi > 0).mean() if len(xi) else np.nan))
            ev += [dict(target=tgt, plot=irr, year=y, date=g.date_utc[i], irrigation_mm=irrmm[i], rain_3d=r3[i]) for i in np.where(I)[0]]
R = pd.DataFrame(res); R.to_csv(OUT / "rq1_irrigation_day_response.csv", index=False)
pd.DataFrame(ev).to_csv(OUT / "rq1_irrigation_days_used.csv", index=False)

# pooled over plot-years (mean of z-D2 over all irrigation days vs all control days)
print(A[~A.includes_dryland2025_shallow].round(3).to_string())
print(R.round(2).to_string())
