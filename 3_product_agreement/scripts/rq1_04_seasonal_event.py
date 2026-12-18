"""RQ1 formal result: SEASONAL vs EVENT agreement between products and probes (master v3, main variant, no figures).
Decomposition (per plot-year-depth for the probe; per year-depth for each product, on the daily season grid):
   seasonal = centred moving mean over W days (main W = 15; sensitivity 7 and 31), min_periods = ceil(W/2)
   event    = series - seasonal
Days within W//2 of a season's first/last day are not scored (truncated windows). 2025 Dryland 10 cm excluded (main rule).
Metrics per component: Pearson R (product vs probe); event variance share of the probe = var(event)/var(series) (how much of what the
probe does happens at event scale). Pooled scopes (regime: irrigated = AquaSpy + Water Schedule, rainfed = Dryland; all) use the
seasonal component centred within each plot-year, so level offsets between plot-years do not inflate R.
CIs: stationary bootstrap of days within season, the SAME day indices for all plots/products/depths (as RQ1 error table);
mean block = max(14, W) d for the seasonal part, 5 d for the event part (high-pass, short memory). 2,000 reps, seed 20261211.
Contrast: R(rainfed) - R(irrigated) per component, paired on the same bootstrap draws.
Output: ../rq1_seasonal_event_v1/rq1_seasonal_event_long.csv (+ _summary.csv)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "3_product_agreement" / "rq1_seasonal_event_v1"; OUT.mkdir(exist_ok=True)
L = pd.read_csv(ROOT / "3_product_agreement" / "box4_step0_v3" / "box4_analysis_long.csv", parse_dates=["date_utc"])
PRODS = ["SMAP_L4", "ERA5_Land", "GLDAS_Noah"]; PLOTS = ["AquaSpy", "Water Schedule", "Dryland"]; YEARS = [2023, 2024, 2025]; B = 2000
grids = {y: pd.date_range(L[L.year == y].date_utc.min(), L[L.year == y].date_utc.max(), freq="D") for y in YEARS}
def stat_boot(n, mb, rng):
    idx = np.empty(n, dtype=int); p = 1.0 / mb; idx[0] = rng.integers(n)
    for t in range(1, n): idx[t] = rng.integers(n) if rng.random() < p else (idx[t - 1] + 1) % n
    return idx
def decompose(s, W):
    sea = s.rolling(W, center=True, min_periods=int(np.ceil(W / 2))).mean(); ev = s - sea
    edge = np.zeros(len(s), bool); edge[: W // 2] = True; edge[-(W // 2):] = True
    sea[edge] = np.nan; ev[edge] = np.nan; return sea.values, ev.values
rows = []
for W in (15, 7, 31):
    rng = np.random.default_rng(20261211)
    C = {}   # (comp, prod, plot, tgt, year) -> (obs, prod) arrays on grid
    share = []
    for tgt in ("shallow", "profile"):
        for y in YEARS:
            for pl in PLOTS:
                if pl == "Dryland" and y == 2025 and tgt == "shallow": continue
                for pr in PRODS:
                    d = L[(L["plot"] == pl) & (L.target == tgt) & (L.year == y) & (L["product"] == pr)].set_index("date_utc").reindex(grids[y])
                    so, eo = decompose(d.obs, W); sp, ep = decompose(d["prod"], W)
                    so = so - np.nanmean(so); sp = sp - np.nanmean(sp)          # centre seasonal part within plot-year
                    C[("seasonal", pr, pl, tgt, y)] = (so, sp); C[("event", pr, pl, tgt, y)] = (eo, ep)
                    if pr == "SMAP_L4":
                        k = np.isfinite(eo) & np.isfinite(d.obs.values)
                        share.append(dict(window_days=W, target=tgt, plot=pl, year=y, probe_event_var_share=np.var(eo[k]) / np.var(d.obs.values[k])))
    boots = {mb: {y: np.array([stat_boot(len(grids[y]), mb, rng) for _ in range(B)]) for y in YEARS} for mb in {max(14, W), 5}}
    def scopes(tgt):
        ok = lambda pl, y: not (pl == "Dryland" and y == 2025 and tgt == "shallow")
        for pl in PLOTS:
            for y in YEARS:
                if ok(pl, y): yield "plot-year", pl, str(y), [(pl, y)]
        yield "regime", "irrigated", "all", [(pl, y) for pl in PLOTS[:2] for y in YEARS]
        yield "regime", "rainfed", "all", [("Dryland", y) for y in YEARS if ok("Dryland", y)]
        yield "all", "all", "all", [(pl, y) for pl in PLOTS for y in YEARS if ok(pl, y)]
    def R(comp, pr, tgt, mem, sel=None):
        o = []; p = []
        for pl, y in mem:
            a, b = C[(comp, pr, pl, tgt, y)]
            if sel is not None: a, b = a[sel[y]], b[sel[y]]
            o.append(a); p.append(b)
        o = np.concatenate(o); p = np.concatenate(p); k = np.isfinite(o) & np.isfinite(p)
        return np.corrcoef(o[k], p[k])[0, 1] if k.sum() > 5 else np.nan, int(k.sum())
    for comp in ("seasonal", "event"):
        bi = boots[max(14, W) if comp == "seasonal" else 5]
        for tgt in ("shallow", "profile"):
            for pr in PRODS:
                S = list(scopes(tgt)); bsR = {}
                for scope, pl, y, mem in S:
                    est, n = R(comp, pr, tgt, mem); bs = np.array([R(comp, pr, tgt, mem, {yy: bi[yy][b] for yy in YEARS})[0] for b in range(B)])
                    bsR[(scope, pl)] = bs
                    rows.append(dict(window_days=W, component=comp, target=tgt, product=pr, scope=scope, plot=pl, year=y, n=n, R=est,
                                     R_lo=np.nanpercentile(bs, 2.5), R_hi=np.nanpercentile(bs, 97.5)))
                rf, ir = R(comp, pr, tgt, [m for s in S if s[1] == "rainfed" for m in s[3]])[0], R(comp, pr, tgt, [m for s in S if s[1] == "irrigated" for m in s[3]])[0]
                d = bsR[("regime", "rainfed")] - bsR[("regime", "irrigated")]
                rows.append(dict(window_days=W, component=comp, target=tgt, product=pr, scope="contrast", plot="rainfed - irrigated", year="all",
                                 R=rf - ir, R_lo=np.nanpercentile(d, 2.5), R_hi=np.nanpercentile(d, 97.5)))
    pd.DataFrame(share).to_csv(OUT / f"rq1_probe_event_variance_share_W{W}.csv", index=False)
    print("window", W, "done", flush=True)
T = pd.DataFrame(rows); T.to_csv(OUT / "rq1_seasonal_event_long.csv", index=False)
S = T[T.scope.isin(["regime", "contrast", "all"])].copy(); S["cell"] = S.apply(lambda r: f"{r.R:.2f} [{r.R_lo:.2f}, {r.R_hi:.2f}]", axis=1)
W15 = S[S.window_days == 15].pivot_table(index=["target", "product"], columns=["component", "plot"], values="cell", aggfunc="first")
W15.to_csv(OUT / "rq1_seasonal_event_summary_W15.csv"); pd.set_option("display.width", 250); print(W15.to_string())
print(S[S.scope == "contrast"].pivot_table(index=["target", "product", "component"], columns="window_days", values="cell", aggfunc="first").to_string())
