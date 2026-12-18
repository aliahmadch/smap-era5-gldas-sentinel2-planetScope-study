"""AquaFuse Fig. 11 - Predicted vs observed: field signal and plot signal (v1, 14 Dec 2026). Concept with the
recommended options: (a) anomaly = (b) field signal + (c) plot departure, parity on identical axes;
(d) field signal per season with the observed and predicted range of the three plots; (e) R per season for field signal and
plot departure, M1 vs M2, with 95 % CI; (f) field share of observed variance. Root zone, ridge, leave-one-year-out.
Every value is read from 5_field_imagery/field_plot_split_v1/ (rq3_07_field_plot_split.py, verify 7/7 PASS),
copies in inputs/. Outputs: Fig11_predicted_observed_v1.png (600 dpi), _plotted_values.csv, _caption.txt.
Set AQF_CHECK_PDF=<path> to also write a PDF for the Brain text check only (kept outside the figure folder).
"""
from pathlib import Path
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
HERE = Path(__file__).resolve().parent; INP = HERE / "inputs"; sys.path.insert(0, str(INP))
BRAIN = HERE.parents[2] / "Research Brain" / "templates"
for f in list((INP / "fonts").glob("*.ttf")) + (list((BRAIN / "fonts").glob("*.ttf")) if (BRAIN / "fonts").exists() else []):
    matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
NAME = "Fig11_predicted_observed_v1"
PS, M1C, BAND_O = "#009E73", "#8C8C8C", "#DCDCDC"
SHADE = {2023: "#B0B0B0", 2024: "#6A6A6A", 2025: "#000000"}
MK = {"Dryland": "o", "AquaSpy": "s", "Water Schedule": "^"}
Y = (2023, 2024, 2025)
UNIT = "(% VWC)"                                     # anomaly x 100: volumetric water content in percent
REC = []
def rec(**kv): REC.append(kv)
C = pd.read_csv(INP / "field_plot_components_v1.csv", parse_dates=["date_utc"])
S = pd.read_csv(INP / "field_plot_scores_v1.csv")
sel = (C.target == "profile") & (C.model == "ridge")
M2 = C[sel & (C.features == "M2_products+PS")].copy(); M1 = C[sel & (C.features == "M1_products")].copy()
for D in (M1, M2):
    for c in ("obs", "pred", "obs_field", "pred_field", "obs_dep", "pred_dep"): D[c] = D[c] * 100
def sc(f, scope, comp):
    r = S[(S.target == "profile") & (S.model == "ridge") & (S.features == f) & (S.scope == str(scope)) & (S.component == comp)]
    assert len(r) == 1; return r.iloc[0]
# ------------------------------------------------------------------ checks
assert len(M2) == 219 and M2.date_utc.nunique() == 73 and len(M1) == 219
assert np.allclose(M2.obs, M2.obs_field + M2.obs_dep) and np.allclose(M2.pred, M2.pred_field + M2.pred_dep)
assert (M1.set_index(["date_utc", "treatment"]).obs - M2.set_index(["date_utc", "treatment"]).obs).abs().max() < 1e-12
assert M2.groupby(M2.date_utc.dt.year).date_utc.nunique().tolist() == [15, 35, 23]

W_, H_ = 190, 216
fig = plt.figure(figsize=(W_ / 25.4, H_ / 25.4))
BG = fig.add_axes([0, 0, 1, 1]); BG.set_xlim(0, W_); BG.set_ylim(0, H_); BG.axis("off")
def ax_mm(x, y, w, h): return fig.add_axes([x / W_, y / H_, w / W_, h / H_])
def clean(a, keep=("left", "bottom")): [a.spines[s].set_visible(s in keep) for s in a.spines]
LIM = (-1.2, 0.9); TK = [-1.0, -0.5, 0, 0.5]
# ------------------------------------------------------------------ (a)-(c) parity, identical axes
XP = [24, 82, 140]; YP, SP = H_ - 58, 46
F2 = M2.drop_duplicates("date_utc")
PAN = [("Anomaly", M2, "obs", "pred", "anomaly"), ("Field Signal", F2, "obs_field", "pred_field", "field"),
       ("Plot Departure", M2, "obs_dep", "pred_dep", "departure")]
for k, (ttl, D, o, p, comp) in enumerate(PAN):
    a = ax_mm(XP[k], YP, SP, SP)
    a.axhline(0, color="#E3E3E3", lw=0.5, zorder=0); a.axvline(0, color="#E3E3E3", lw=0.5, zorder=0)
    a.plot(LIM, LIM, color="black", lw=0.6, ls=(0, (4, 2)), zorder=1)
    for y in Y:
        x = D[D.season == y]
        if comp == "field":
            a.plot(x[o], x[p], "o", ms=3.0, color=SHADE[y], mec="none", zorder=2)
        else:
            for t, mk in MK.items():
                z = x[x.treatment == t]; a.plot(z[o], z[p], mk, ms=2.9, mfc="white", mec=SHADE[y], mew=0.6, zorder=2)
    for _, rr in D.iterrows(): rec(panel="abc"[k], item=comp, date=str(rr.date_utc.date()), plot=rr.treatment if comp != "field" else "field", value=round(rr[o], 4), value2=round(rr[p], 4))
    s = sc("M2_products+PS", "all", comp); rr_ = np.corrcoef(D[o], D[p])[0, 1]; assert abs(rr_ - s.R) < 6e-4
    a.text(0.05, 0.95, f"R = {s.R:.2f}", transform=a.transAxes, va="top", ha="left")
    rec(panel="abc"[k], item=f"R_{comp}", value=s.R, value2=s.n)
    a.set_xlim(LIM); a.set_ylim(LIM); a.set_xticks(TK); a.set_yticks(TK); a.set_aspect("equal")
    a.set_xticklabels([str(v).replace("-", "−") for v in TK]); a.set_yticklabels([str(v).replace("-", "−") for v in TK] if k == 0 else [])
    a.set_title(ttl, fontweight="bold", pad=4); a.set_xlabel(f"Observed {UNIT}")
    if k == 0: a.set_ylabel(f"Predicted {UNIT}")
    clean(a)
    BG.text(XP[k] - (19 if k == 0 else 6), H_ - 2, "(" + "abc"[k] + ")", ha="left", va="top", fontweight="bold")
    if k < 2: BG.text(XP[k] + SP + 6, YP + SP / 2, "=" if k == 0 else "+", ha="center", va="center", fontweight="bold")
# ------------------------------------------------------------------ (d) field signal per season with plot range
YD, HD, WD = 87, 46, 50
for j, y in enumerate(Y):
    a = ax_mm(24 + j * 56, YD, WD, HD)
    x2 = M2[M2.season == y]; x1 = M1[M1.season == y]
    g2, g1 = x2.groupby("date_utc"), x1.groupby("date_utc"); t = np.array(sorted(x2.date_utc.unique()))
    a.axhline(0, color="#E3E3E3", lw=0.5, zorder=0)
    a.fill_between(t, g2.obs.min().values, g2.obs.max().values, color=BAND_O, lw=0, zorder=1)
    a.fill_between(t, g2.pred.min().values, g2.pred.max().values, color=PS, alpha=0.35, lw=0, zorder=2)
    a.plot(t, g1.pred_field.first().values, color=M1C, lw=1.0, zorder=3)
    a.plot(t, g2.pred_field.first().values, color=PS, lw=1.3, zorder=4)
    a.plot(t, g2.obs_field.first().values, "-o", color="black", lw=0.9, ms=2.0, zorder=5)
    for d in t:
        rec(panel="d", item="field_obs_pred_M2_pred_M1", date=str(pd.Timestamp(d).date()), value=round(g2.obs_field.first()[d], 4),
            value2=round(g2.pred_field.first()[d], 4), note=f"M1={g1.pred_field.first()[d]:.4f}; obs range {g2.obs.min()[d]:.4f}..{g2.obs.max()[d]:.4f}; pred range {g2.pred.min()[d]:.4f}..{g2.pred.max()[d]:.4f}")
    a.set_xlim(pd.Timestamp(f"{y}-06-01"), pd.Timestamp(f"{y}-10-15")); a.set_ylim(LIM); a.set_yticks(TK)
    a.set_yticklabels([str(v).replace("-", "−") for v in TK] if j == 0 else [])
    a.set_xticks([pd.Timestamp(f"{y}-{m:02d}-01") for m in (6, 7, 8, 9, 10)]); a.set_xticklabels(["Jun", "Jul", "Aug", "Sep", "Oct"])
    a.set_title(str(y), fontweight="bold", pad=4)
    if j == 0: a.set_ylabel(f"Field Signal {UNIT}")
    clean(a)
BG.text(5, YD + HD + 8, "(d)", ha="left", va="top", fontweight="bold")
# ------------------------------------------------------------------ (e) R per season: field vs departure, M1 vs M2, 95 % CI
YE, HE = 31, 34
a = ax_mm(24, YE, 92, HE)
GR = [2023, 2024, 2025, "all"]
for j, g in enumerate(GR):
    for comp, dx0, filled in (("field", -0.2, True), ("departure", 0.2, False)):
        for f, col, dd in (("M1_products", M1C, -0.07), ("M2_products+PS", PS, 0.07)):
            s = sc(f, g, comp); xx = j + dx0 + dd
            a.plot([xx, xx], [s.R_lo, s.R_hi], color=col, lw=0.9, zorder=2)
            a.plot(xx, s.R, "o", ms=4.0, mfc=col if filled else "white", mec=col, mew=0.9, zorder=3)
            rec(panel="e", item=f"R_{comp}", scope=str(g), features=f, value=s.R, value2=s.R_lo, note=f"hi={s.R_hi}; n_dates={s.n_dates}")
a.axhline(0, color="#BDBDBD", lw=0.5, zorder=0); a.axvline(2.5, color="#E3E3E3", lw=0.6, zorder=0)
a.set_xticks(range(4)); a.set_xticklabels(["2023", "2024", "2025", "All"]); a.set_xlim(-0.5, 3.5)
a.set_ylim(-0.45, 1.05); a.set_yticks([-0.4, 0, 0.4, 0.8]); a.set_yticklabels(["−0.4", "0", "0.4", "0.8"]); a.set_ylabel("Held-Out R")
a.tick_params(axis="x", length=0); clean(a)
BG.text(5, YE + HE + 6, "(e)", ha="left", va="top", fontweight="bold")
# ------------------------------------------------------------------ (f) field share of observed variance
b = ax_mm(140, YE, 46, HE)
for j, g in enumerate(GR):
    sh = sc("M2_products+PS", g, "field").field_var_share; assert sh == sc("M1_products", g, "field").field_var_share
    b.barh(j, sh, color="black", height=0.55, lw=0); b.barh(j, 1 - sh, left=sh, color="white", ec="black", lw=0.6, height=0.55)
    b.text(sh - 0.03, j, f"{sh * 100:.0f} %", ha="right", va="center", color="white")
    rec(panel="f", item="field_var_share", scope=str(g), value=sh)
b.set_yticks(range(4)); b.set_yticklabels(["2023", "2024", "2025", "All"]); b.set_ylim(3.5, -0.5); b.set_xlim(0, 1)
b.set_xticks([0, 0.5, 1]); b.set_xticklabels(["0", "50", "100"]); b.set_xlabel("Observed Variance (%)")
b.tick_params(axis="y", length=0); clean(b, ("bottom",))
BG.text(126, YE + HE + 6, "(f)", ha="left", va="top", fontweight="bold")
# ------------------------------------------------------------------ legend (LRN-004/007), centred rows
RR = fig.canvas.get_renderer()
def tw(t):
    x = BG.text(0, 0, t); w = x.get_window_extent(RR).width / fig.dpi * 25.4; x.remove(); return w
lowest = min(a_.get_tightbbox(RR).y0 for a_ in fig.axes if a_ is not BG) / fig.dpi * 25.4
yL = lowest - 5.0
ROW = [[("mk", "Dryland", "Dryland"), ("mk", "AquaSpy", "AquaSpy"), ("mk", "Water Schedule", "Water Schedule"),
        ("se", 2023, "2023"), ("se", 2024, "2024"), ("se", 2025, "2025")],
       [("fd", None, "Field Signal"), ("dp", None, "Plot Departure"), ("ob", None, "Observed"), ("ln", M1C, "M1 (No Images)"),
        ("ln", PS, "M2 (With PlanetScope)")],
       [("sw", BAND_O, "Observed Plot Range"), ("swa", PS, "Predicted Plot Range")]]
for r_, row in enumerate(ROW):
    wsum = sum(5 + 1.6 + tw(t) for _, _, t in row) + 4.5 * (len(row) - 1); x = (W_ - wsum) / 2; y = yL - r_ * 5.6
    for k, c, t in row:
        if k == "mk": BG.plot(x + 2.5, y, MK[c], ms=3.4, mfc="white", mec="black", mew=0.7)
        elif k == "se": BG.plot(x + 2.5, y, "o", ms=3.4, color=SHADE[c], mec="none")
        elif k == "fd": BG.plot(x + 2.5, y, "o", ms=3.6, color="black")
        elif k == "dp": BG.plot(x + 2.5, y, "o", ms=3.6, mfc="white", mec="black", mew=0.8)
        elif k == "ob": BG.plot([x, x + 5], [y, y], color="black", lw=0.9); BG.plot(x + 2.5, y, "o", color="black", ms=2.0)
        elif k == "ln": BG.plot([x, x + 5], [y, y], color=c, lw=1.3)
        elif k == "sw": BG.add_patch(Rectangle((x, y - 1.2), 5, 2.4, fc=c, ec="none"))
        elif k == "swa": BG.add_patch(Rectangle((x, y - 1.2), 5, 2.4, fc=c, alpha=0.35, ec="none"))
        BG.text(x + 6.6, y, t, ha="left", va="center"); x += 5 + 1.6 + tw(t) + 4.5
    rec(panel="legend", item="row_extent_mm", value=round((W_ - wsum) / 2, 1), value2=round((W_ + wsum) / 2, 1), note=f"y = {y:.1f} mm")
pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME, [r for r in REC if r.get("panel") == "legend"])
