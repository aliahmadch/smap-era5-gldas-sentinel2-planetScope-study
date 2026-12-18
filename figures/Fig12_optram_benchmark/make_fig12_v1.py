"""AquaFuse Fig. 12 - OPTRAM benchmark: two instruments, two depths (v1, 14 Dec 2026). Concept with the
recommended options: (a) depth reach - held-out R at 10 cm and in the root zone on identical
rows (Sentinel-2 days, test B) for OPTRAM (exponential edges, no probe data) and ridge M1/M2/M3, random forest as open
markers; (b) paired gain M2 - OPTRAM for exponential and linear edges; (c) STR-NDVI space of the 6 x 6 km window with both
edge forms and the 81 root-zone plot-days coloured by the probe anomaly; (d) inputs each method needs + image days per
three seasons. Stored values only: optram_scores_v1 (OPTRAM, M2, gains; one paired bootstrap), rq3_model_scores_v1 (M1, M3,
RF), optram_bins/edges_v1, rq3_model_predictions_v1 + rq3_ps_plot_day_v1 (plot-day NDVI, STR), image_day_status_v1 (days).
Per-season OPTRAM R and the NDVI-anomaly correlation are NOT shown (new derived). Copies in inputs/.
Outputs: Fig12_optram_benchmark_v1.png (600 dpi), _plotted_values.csv, _caption.txt.
Set AQF_CHECK_PDF=<path> to also write a PDF for the Brain text check only (kept outside the figure folder).
"""
from pathlib import Path
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
HERE = Path(__file__).resolve().parent; INP = HERE / "inputs"; sys.path.insert(0, str(INP))
BRAIN = HERE.parents[2] / "Research Brain" / "templates"
for f in list((INP / "fonts").glob("*.ttf")) + (list((BRAIN / "fonts").glob("*.ttf")) if (BRAIN / "fonts").exists() else []):
    matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
NAME = "Fig12_optram_benchmark_v1"
OPT, M1C, PS, M3C, S2C = "#D55E00", "#A8A8A8", "#009E73", "#5A5A5A", "#6E6E6E"
DRY, WET = "#8C510A", "#0072B2"
TXT = {"M1": "#8C8C8C"}                               # value text in line colour; M1 grey darkened for legibility
MK = {"Dryland": "o", "AquaSpy": "s", "Water Schedule": "^"}
UNIT = "(% VWC)"
REC = []
def rec(**kv): REC.append(kv)
O = pd.read_csv(INP / "optram_scores_v1.csv"); S = pd.read_csv(INP / "rq3_model_scores_v1.csv")
B = pd.read_csv(INP / "optram_bins_v1.csv"); E = json.load(open(INP / "optram_edges_v1.json"))
def opt(t, m):
    r = O[(O.test == "B_same_rows_as_M2") & (O.target == t) & (O.method == m)]; assert len(r) == 1, (t, m); return r.iloc[0]
def lad(t, f, model="ridge"):
    r = S[(S.target == t) & (S.model == model) & (S.cv == "LOYO") & (S.subset == "S2_days") & (S.features == f)]
    assert len(r) == 1, (t, f, model); return r.iloc[0]
N = {"shallow": 70, "profile": 81}
DEP = [("shallow", "10 cm"), ("profile", "Root Zone")]
# every R in (a)/(b) must be on the same rows
for t, n in N.items():
    for r in [opt(t, "OPTRAM_exp"), opt(t, "OPTRAM_linear"), opt(t, "M2 ridge (products+PS), LOYO")] + \
             [lad(t, f, m) for f in ("M1_products", "M2_products+PS", "M3_products+PS+S2") for m in ("ridge", "rf")]:
        assert int(r.n) == n, (t, r.n)
    assert abs(opt(t, "M2 ridge (products+PS), LOYO").R - lad(t, "M2_products+PS").R) < 0.001   # same point estimate in both files
W_, H_ = 190, 196
fig = plt.figure(figsize=(W_ / 25.4, H_ / 25.4))
BG = fig.add_axes([0, 0, 1, 1]); BG.set_xlim(0, W_); BG.set_ylim(0, H_); BG.axis("off")
def ax_mm(x, y, w, h): return fig.add_axes([x / W_, y / H_, w / W_, h / H_])
def clean(a, keep=("left", "bottom")):
    for s in a.spines: a.spines[s].set_visible(s in keep)
def title(x, y, L, t):
    BG.text(x, y, L, ha="left", va="top", fontweight="bold"); BG.text(x + 6.2, y, t, ha="left", va="top", fontweight="bold")
# ------------------------------------------------------------------ (a) depth reach
YA, HA = 120, 64
a = ax_mm(18, YA, 62, HA)
LINES = [("OPTRAM", OPT, lambda t: opt(t, "OPTRAM_exp"), None),
         ("M1", M1C, lambda t: lad(t, "M1_products"), lambda t: lad(t, "M1_products", "rf")),
         ("M2", PS, lambda t: opt(t, "M2 ridge (products+PS), LOYO"), lambda t: lad(t, "M2_products+PS", "rf")),
         ("M3", M3C, lambda t: lad(t, "M3_products+PS+S2"), lambda t: lad(t, "M3_products+PS+S2", "rf"))]
NUDGE_R = {"M2": 0.035, "M3": -0.035}; NUDGE_L = {"OPTRAM": 0.045, "M2": 0.0, "M3": -0.035, "M1": -0.01}
for k, (lab, col, g, grf) in enumerate(LINES):
    v = [g(t) for t, _ in DEP]; dx = (k - 1.5) * 0.06
    a.plot([0 + dx, 1 + dx], [v[0].R, v[1].R], color=col, lw=1.5 if lab in ("OPTRAM", "M2") else 1.0, zorder=2)
    for x, (t, dn), r in zip((0, 1), DEP, v):
        a.plot([x + dx] * 2, [r.R_lo, r.R_hi], color=col, lw=0.8, zorder=1, solid_capstyle="butt")
        a.plot(x + dx, r.R, "o", ms=4.4, color=col, mec="white", mew=0.4, zorder=3)
        rec(panel="a", item=f"{lab} ridge" if lab != "OPTRAM" else "OPTRAM exponential", depth=dn, n=int(r.n), value=r.R, lo=r.R_lo, hi=r.R_hi,
            source="optram_scores_v1" if lab in ("OPTRAM", "M2") else "rq3_model_scores_v1")
        if grf:
            q = grf(t); a.plot(x + dx + 0.028, q.R, "o", ms=3.6, mfc="white", mec=col, mew=0.9, zorder=4)
            rec(panel="a", item=f"{lab} random forest", depth=dn, n=int(q.n), value=q.R, lo=q.R_lo, hi=q.R_hi, source="rq3_model_scores_v1")
    a.text(1.17, v[1].R + NUDGE_R.get(lab, 0), f"{lab} {v[1].R:.2f}", va="center", color="black")
    a.text(-0.17, v[0].R + NUDGE_L.get(lab, 0), f"{v[0].R:.2f}", va="center", ha="right", color=TXT.get(lab, col))
a.axhline(0, color="#CCCCCC", lw=0.5, zorder=0)
a.set_xlim(-0.42, 1.5); a.set_xticks([0, 1]); a.set_xticklabels(["10 cm", "Root Zone"]); a.set_ylim(-0.35, 1.0)
a.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0]); a.set_ylabel("Held-Out R"); clean(a)
title(2, YA + HA + 8, "(a)", "Depth Reach on Identical Plot-Days")
# ------------------------------------------------------------------ (b) paired gain
YB, HB = YA, HA
b = ax_mm(141, YB, 45, HB)
ROWS = [("10 cm", "shallow", "exp"), ("10 cm", "shallow", "linear"), ("Root Zone", "profile", "exp"), ("Root Zone", "profile", "linear")]
for i, (dn, t, k) in enumerate(ROWS):
    r = opt(t, f"DIFF R: M2 ridge - OPTRAM_{k}"); c = "black" if k == "exp" else "#8C8C8C"
    b.plot([r.R_lo, r.R_hi], [i, i], color=c, lw=0.9, ls="-" if k == "exp" else (0, (3, 1.5)))
    b.plot(r.R, i, "o", ms=4.4, color=c, mec="white", mew=0.4)
    b.text(r.R_hi + 0.04, i, f"{r.R:+.2f}".replace("-", "\u2212"), ha="left", va="center")
    rec(panel="b", item=f"gain M2 - OPTRAM {k}", depth=dn, n=int(r.n), value=r.R, lo=r.R_lo, hi=r.R_hi, source="optram_scores_v1")
b.axvline(0, color="black", lw=0.6)
b.set_yticks(range(4)); b.set_yticklabels([f"{dn}, {'Exponential' if k == 'exp' else 'Linear'}" for dn, t, k in ROWS])
b.set_ylim(3.5, -0.5); b.set_xlim(-0.4, 1.05); b.set_xticks([-0.25, 0, 0.25, 0.5, 0.75]); b.set_xticklabels(["\u22120.25", "0", "0.25", "0.5", "0.75"])
b.set_xlabel("Gain in R (M2 − OPTRAM)"); b.tick_params(axis="y", length=0); clean(b, ("bottom",))
title(98, YB + HB + 8, "(b)", "Paired Gain over OPTRAM")
# ------------------------------------------------------------------ (c) what OPTRAM sees
YC, HC = 30, 66
c = ax_mm(18, YC, 62, HC)
nd = np.linspace(0.1, 0.85, 151)
c.fill_between(B.ndvi, B.str_p01, B.str_p99, color="#EDEDED", lw=0, zorder=0)
EDGE = {"dry_exp": lambda x: E["dry_exp"]["i"] * np.exp(E["dry_exp"]["s"] * x), "wet_exp": lambda x: E["wet_exp"]["i"] * np.exp(E["wet_exp"]["s"] * x),
        "dry_linear": lambda x: E["dry_linear"]["i"] + E["dry_linear"]["s"] * x, "wet_linear": lambda x: E["wet_linear"]["i"] + E["wet_linear"]["s"] * x}
for k, f in EDGE.items():
    c.plot(nd, f(nd), color=DRY if k.startswith("dry") else WET, lw=1.2 if k.endswith("exp") else 0.8, ls="-" if k.endswith("exp") else (0, (3, 1.5)), zorder=1)
    rec(panel="c", item=f"edge {k}", value=E[k]["i"], value2=E[k]["s"], note="STR = i*exp(s*NDVI)" if k.endswith("exp") else "STR = i + s*NDVI")
for _, r in B.iterrows():
    rec(panel="c", item="pixel band", value=r.ndvi, lo=r.str_p01, hi=r.str_p99, n=int(r.n), note="NDVI bin centre; STR 1st-99th percentile")
c.text(0.5, 4.9, "Wet Edge", color=WET, va="top", ha="center")
c.text(0.75, 0.75, "Dry Edge", color=DRY, va="center", ha="center")
P = pd.read_csv(INP / "rq3_model_predictions_v1.csv", parse_dates=["date_utc"]); A = pd.read_csv(INP / "rq3_ps_plot_day_v1.csv", parse_dates=["date_utc"])
m = P[(P.target == "profile") & (P.model == "ridge") & (P.cv == "LOYO") & (P.subset == "S2_days") & (P.features == "M2_products+PS")]
D = m.merge(A[["date_utc", "treatment", "s2_ndvi", "s2_str"]], on=["date_utc", "treatment"]); assert len(D) == 81 and D.s2_str.notna().all()
cm = LinearSegmentedColormap.from_list("drywet", [DRY, "#F5F5F5", WET]); lim = 0.9
norm = TwoSlopeNorm(0, -lim, lim); assert (D.obs.abs() * 100).max() <= lim
for tr, g in D.groupby("treatment"):
    sc = c.scatter(g.s2_ndvi, g.s2_str, c=g.obs * 100, cmap=cm, norm=norm, marker=MK[tr], s=13, edgecolors="black", linewidths=0.35, zorder=3)
    for _, r in g.iterrows():
        rec(panel="c", item="plot-day", treatment=tr, date=r.date_utc.date().isoformat(), value=r.s2_ndvi, value2=r.s2_str, note=f"root-zone anomaly {r.obs * 100:.3f} % VWC")
c.set_xlim(0.1, 0.85); c.set_ylim(0, 10); c.set_xticks([0.2, 0.4, 0.6, 0.8]); c.set_xlabel("NDVI"); c.set_ylabel("STR"); clean(c)
cax = ax_mm(84, YC + 6, 2.4, HC - 12)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax); cb.set_ticks([-0.8, -0.4, 0, 0.4, 0.8]); cb.outline.set_visible(False)
cb.set_label("Root-Zone Anomaly " + UNIT); cb.ax.tick_params(length=2)
title(2, YC + HC + 8, "(c)", "What OPTRAM Sees")
# ------------------------------------------------------------------ (d) what each method needs
YD, HD = 52, 44
d = ax_mm(132, YD, 54, HD)
NEED = ["Sentinel-2 SWIR", "PlanetScope", "Products", "Rain and ETo", "Probe Training"]
USE = {"OPTRAM": [0], "M1": [2, 3, 4], "M2": [1, 2, 3, 4], "M3": [0, 1, 2, 3, 4]}
COLS = {"OPTRAM": OPT, "M1": M1C, "M2": PS, "M3": M3C}
for j, (k, u) in enumerate(USE.items()):
    if len(u) > 1: d.plot([j, j], [min(u), max(u)], color=COLS[k], lw=1.0, zorder=0)
    for i in range(len(NEED)):
        d.plot(j, i, "o", ms=5.0, color=COLS[k] if i in u else "#E2E2E2", zorder=1)
        rec(panel="d", item=f"{k} uses {NEED[i]}", value=int(i in u))
d.set_xticks(range(4)); d.set_xticklabels(list(USE)); d.xaxis.tick_top(); d.set_yticks(range(len(NEED))); d.set_yticklabels(NEED)
d.set_ylim(len(NEED) - 0.5, -0.5); d.set_xlim(-0.5, 3.5); d.tick_params(length=0); clean(d, ())
I = pd.read_csv(INP / "image_day_status_v1.csv"); assert len(I) == 317
DAYS = [("Clear Sentinel-2", int(I.s2_clear.sum()), S2C), ("PlanetScope Used", int((I.ps_status == "used").sum()), PS)]
assert [v for _, v, _ in DAYS] == [25, 89]
e = ax_mm(132, YC, 54, 12)
for i, (lab, v, col) in enumerate(DAYS):
    e.barh(i, len(I), height=0.62, color="#EDEDED"); e.barh(i, v, height=0.62, color=col); e.text(v + 5, i, f"{v}", va="center")
    rec(panel="d", item=f"image days {lab}", value=v, n=len(I), note="in-season days 2023-2025, image_day_status_v1")
e.set_xlim(0, len(I)); e.set_ylim(1.6, -0.6); e.set_yticks([0, 1]); e.set_yticklabels([l for l, _, _ in DAYS]); e.set_xticks([])
e.tick_params(length=0); clean(e, ())
BG.text(159, YC + 14.5, f"Image Days in {len(I)} Season Days", ha="center", va="bottom", fontweight="bold")
title(98, YC + HC + 8, "(d)", "What Each Method Needs")
# ------------------------------------------------------------------ legend (LRN-004/007), centred rows
RR = fig.canvas.get_renderer()
def tw(t):
    x = BG.text(0, 0, t); w = x.get_window_extent(RR).width / fig.dpi * 25.4; x.remove(); return w
lowest = min(a_.get_tightbbox(RR).y0 for a_ in fig.axes if a_ is not BG) / fig.dpi * 25.4
yL = lowest - 5.0
ROW = [[("f", "black", "Ridge (Main)"), ("o", "black", "Random Forest (Check)"), ("ci", "black", "95 % CI"),
        ("ls", "-", "Exponential Edges"), ("ls", "d", "Linear Edges")],
       [("mk", "Dryland", "Dryland"), ("mk", "AquaSpy", "AquaSpy"), ("mk", "Water Schedule", "Water Schedule"),
        ("sw", "#EDEDED", "Window Pixels (1st-99th Percentile)")]]
for r_, row in enumerate(ROW):
    wsum = sum(5 + 1.6 + tw(t) for _, _, t in row) + 4.5 * (len(row) - 1); x = (W_ - wsum) / 2; y = yL - r_ * 5.6
    for k, cc, t in row:
        if k == "f": BG.plot(x + 2.5, y, "o", ms=4.0, color=cc)
        elif k == "o": BG.plot(x + 2.5, y, "o", ms=3.6, mfc="white", mec=cc, mew=0.9)
        elif k == "ci": BG.plot([x + 2.5, x + 2.5], [y - 1.6, y + 1.6], color=cc, lw=0.8)
        elif k == "ls": BG.plot([x, x + 5], [y, y], color="black" if cc == "-" else "#8C8C8C", lw=1.1, ls="-" if cc == "-" else (0, (3, 1.5)))
        elif k == "mk": BG.plot(x + 2.5, y, MK[cc], ms=3.6, mfc="white", mec="black", mew=0.7)
        elif k == "sw": BG.add_patch(plt.Rectangle((x, y - 1.2), 5, 2.4, fc=cc, ec="none"))
        BG.text(x + 6.6, y, t, ha="left", va="center"); x += 5 + 1.6 + tw(t) + 4.5
    rec(panel="legend", item="row_extent_mm", value=round((W_ - wsum) / 2, 1), value2=round((W_ + wsum) / 2, 1), note=f"y = {y:.1f} mm")
pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME, [r for r in REC if r.get("panel") == "legend"])
