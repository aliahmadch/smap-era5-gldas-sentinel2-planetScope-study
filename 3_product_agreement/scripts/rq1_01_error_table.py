"""Box 4 step 1 (RQ1): product error table with moving-block (stationary) bootstrap CIs.
Views:  value  = daily m3/m3 (bias, RMSE, ubRMSE, R, Spearman rho, SD ratio)
        change = day-to-day change, consecutive days only (R, rho, RMSE, SD ratio)
        anomaly= value minus plot-year mean (R, rho; only differs from value for pooled scopes)
Scopes: plot-year, plot (3 yrs pooled), regime (irrigated / rainfed pooled), all.
Bootstrap: stationary bootstrap of days, resampled within each season, the SAME day index applied to every plot,
product and target (they share product values and rain). Mean block 14 d (values/anomalies), 5 d (changes),
chosen in step 0 from Politis-White estimates (median 13-16 d and 3 d). 2,000 reps, percentile 95 % CIs, seed 20261210.
Variants: v3 run (default): main = master v3 (file clock = UTC), sensitivity = master v2 (+3 h). v2 run: main = v2, sensitivity = no shift.
Main results exclude 2025 Dryland shallow; a sensitivity row set includes it."""
import sys, numpy as np, pandas as pd
from pathlib import Path
VER = sys.argv[1] if len(sys.argv) > 1 else "v3"
ROOT = Path(__file__).resolve().parents[2]
SUF = "" if VER == "v2" else "_v3"
S0 = ROOT / "3_product_agreement" / f"box4_step0{SUF}"
OUT = ROOT / "3_product_agreement" / f"box4_step1{SUF}"; OUT.mkdir(exist_ok=True)
B, SEED = 2000, 20261210
BLOCK = {"value": 14, "anomaly": 14, "change": 5}
L = pd.read_csv(S0 / "box4_analysis_long.csv")
L["regime"] = np.where(L["plot"] == "Dryland", "rainfed", "irrigated")

# ---- season date grids and stationary-bootstrap index generator (circular within season)
grids = {y: np.sort(L.loc[L.year == y, "date_utc"].unique()) for y in (2023, 2024, 2025)}
def stat_boot(n, mean_block, rng):
    idx = np.empty(n, dtype=int); p = 1.0 / mean_block
    idx[0] = rng.integers(n)
    for t in range(1, n):
        idx[t] = rng.integers(n) if rng.random() < p else (idx[t - 1] + 1) % n
    return idx

# ---- metric functions on paired arrays
def m_value(o, p):
    e = p - o; bias = e.mean(); rmse = np.sqrt((e ** 2).mean())
    return dict(bias=bias, RMSE=rmse, ubRMSE=np.sqrt(max(rmse ** 2 - bias ** 2, 0)), R=np.corrcoef(o, p)[0, 1], SD_ratio=p.std() / o.std())
def m_change(o, p):
    e = p - o
    return dict(R=np.corrcoef(o, p)[0, 1], RMSE=np.sqrt((e ** 2).mean()), SD_ratio=p.std() / o.std())
def m_anom(o, p):
    return dict(R=np.corrcoef(o, p)[0, 1], ubRMSE=np.sqrt(((p - o) ** 2).mean()))
def rank(x): return pd.Series(x).rank().values
VIEWS = {"value": (("obs", "prod"), m_value), "change": (("d_obs", "d_prod"), m_change), "anomaly": (("a_obs", "a_prod"), m_anom)}
MAIN, ALT = ("main_clock+3h", "clock_noshift") if VER == "v2" else ("main_clock_UTC_v3", "sens_clock+3h_v2")
VAR = {MAIN: {"obs": "obs", "d_obs": "d_obs", "a_obs": "a_obs"},
       ALT: {"obs": "obs_alt", "d_obs": "d_obs_alt", "a_obs": "a_obs_alt"}}

# ---- arrays on the season grid: A[(variant, view, product, plot, target, year)] = (o, p) aligned on grid, NaN = missing
def series(df, oc, pc, y):
    g = pd.DataFrame({"date_utc": grids[y]}).merge(df[df.year == y][["date_utc", oc, pc]], on="date_utc", how="left")
    return g[oc].values.astype(float), g[pc].values.astype(float)

def scopes(incl_dry25_shallow):
    """yield (scope, plot_label, year_label, product, target, [(plot, year), ...])"""
    for prod in ("SMAP_L4", "ERA5_Land", "GLDAS_Noah"):
        for tgt in ("shallow", "profile"):
            def ok(pl, y): return incl_dry25_shallow or not (pl == "Dryland" and y == 2025 and tgt == "shallow")
            for pl in ("AquaSpy", "Water Schedule", "Dryland"):
                for y in (2023, 2024, 2025):
                    if ok(pl, y): yield "plot-year", pl, str(y), prod, tgt, [(pl, y)]
                yield "plot", pl, "all", prod, tgt, [(pl, y) for y in (2023, 2024, 2025) if ok(pl, y)]
            yield "regime", "irrigated", "all", prod, tgt, [(pl, y) for pl in ("AquaSpy", "Water Schedule") for y in (2023, 2024, 2025)]
            yield "regime", "rainfed", "all", prod, tgt, [("Dryland", y) for y in (2023, 2024, 2025) if ok("Dryland", y)]
            yield "all", "all", "all", prod, tgt, [(pl, y) for pl in ("AquaSpy", "Water Schedule", "Dryland") for y in (2023, 2024, 2025) if ok(pl, y)]

def run(variant, incl, rng_seed):
    rows = []
    cache = {}
    for view, ((oc0, pc), fn) in VIEWS.items():
        oc = VAR[variant][oc0]
        for prod in ("SMAP_L4", "ERA5_Land", "GLDAS_Noah"):
            sub = L[L["product"] == prod]
            for pl in ("AquaSpy", "Water Schedule", "Dryland"):
                for tgt in ("shallow", "profile"):
                    d = sub[(sub["plot"] == pl) & (sub.target == tgt)]
                    for y in (2023, 2024, 2025):
                        cache[(view, prod, pl, tgt, y)] = series(d, oc, pc, y)
    # one common set of bootstrap day indices per view-block length and year
    rng = np.random.default_rng(rng_seed)
    boots = {bl: {y: np.array([stat_boot(len(grids[y]), bl, rng) for _ in range(B)]) for y in grids} for bl in set(BLOCK.values())}
    for view, ((oc0, pc), fn) in VIEWS.items():
        bidx = boots[BLOCK[view]]
        for scope, pl_lab, y_lab, prod, tgt, members in scopes(incl):
            if view == "anomaly" and scope == "plot-year":
                continue
            def gather(sel=None):
                os_, ps_ = [], []
                for (pl, y) in members:
                    o, p = cache[(view, prod, pl, tgt, y)]
                    if sel is not None: o, p = o[sel[y]], p[sel[y]]
                    os_.append(o); ps_.append(p)
                o = np.concatenate(os_); p = np.concatenate(ps_); k = np.isfinite(o) & np.isfinite(p)
                return o[k], p[k]
            o, p = gather()
            est = fn(o, p)
            est["Spearman_rho"] = np.corrcoef(rank(o), rank(p))[0, 1]
            bs = {k: [] for k in fn(o, p)}
            for b in range(B):
                ob, pb = gather({y: bidx[y][b] for y in grids})
                if len(ob) < 10: continue
                for k, v in fn(ob, pb).items(): bs[k].append(v)
            n_possible = sum(len(grids[y]) for (_, y) in members)
            for k, v in est.items():
                lo, hi = (np.nanpercentile(bs[k], [2.5, 97.5]) if k in bs else (np.nan, np.nan))
                rows.append(dict(variant=variant, includes_dryland2025_shallow=incl, view=view, product=prod, target=tgt, scope=scope,
                                 plot=pl_lab, year=y_lab, n=len(o), n_season_days=n_possible, metric=k, estimate=v, ci_lo=lo, ci_hi=hi))
    return rows

allrows = run(MAIN, False, SEED) + run(ALT, False, SEED) + run(MAIN, True, SEED)
T = pd.DataFrame(allrows)
T.to_csv(OUT / "rq1_error_table_long.csv", index=False)

# ---- compact paper-style table: main variant, value + change views, plot-year and pooled
M = T[(T.variant == MAIN) & (~T.includes_dryland2025_shallow)]
def fmt(r): return f"{r.estimate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" if np.isfinite(r.ci_lo) else f"{r.estimate:.3f}"
M = M.assign(cell=M.apply(fmt, axis=1))
wide = M.pivot_table(index=["product", "target", "scope", "plot", "year", "n"], columns=["view", "metric"], values="cell", aggfunc="first")
wide.to_csv(OUT / "rq1_error_table_main_wide.csv")
print(M[(M.scope.isin(["all", "regime"]))].pivot_table(index=["product", "target", "scope", "plot"], columns=["view", "metric"], values="estimate").round(3).to_string())
