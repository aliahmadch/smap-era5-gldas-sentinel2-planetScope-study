"""AquaFuse Fig. 14 - canopy sign by season and time scale (v1, 14 Dec 2026). Concept with the recommended options
: (a) water supply and demand 1 Jul-15 Sep; (b) irrigated minus rainfed NDVI gap against root-zone VWC
gap on each date with all three plots, one line per season; (c) Pearson R between NDVI and probe moisture between plots and within
plots at three time scales, root zone and 10 cm, bold where the 95 % CI excludes 0; (d) observed and model-derived (held-out M2 ridge
PlanetScope contribution) response to greening. Every value is read from 5_field_imagery/canopy_sign_v1/
(rq3_09_canopy_sign.py, verify 14/14 PASS); copies in inputs/. Outputs: Fig14_canopy_sign_v1.png (600 dpi), _plotted_values.csv,
_caption.txt. Set AQF_CHECK_PDF=<path> to also write a PDF for the Brain text check only (kept outside the figure folder)."""
from pathlib import Path
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
HERE = Path(__file__).resolve().parent; INP = HERE / "inputs"; sys.path.insert(0, str(INP))
BRAIN = HERE.parents[2] / "Research Brain" / "templates"
for fd in [INP / "fonts", BRAIN / "fonts"]:
    for f in (fd.glob("*.ttf") if fd.exists() else []): matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
NAME = "Fig14_canopy_sign_v1"
WATER, DRY, PS = "#0072B2", "#8C510A", "#009E73"; SC = {2023: "#B0B0B0", 2024: "#6A6A6A", 2025: "#000000"}
CM = LinearSegmentedColormap.from_list("sign", [DRY, "#FFFFFF", WATER])          # brown = greener with drier, blue = greener with wetter
MN = "−"; fmt = lambda v, d=2: f"{v:.{d}f}".replace("-", MN)
Rg = pd.read_csv(INP / "canopy_sign_regime_v1.csv"); Gp = pd.read_csv(INP / "canopy_sign_gaps_v1.csv", parse_dates=["date_utc"])
Sr = pd.read_csv(INP / "canopy_sign_scale_R_v1.csv"); Sl = pd.read_csv(INP / "canopy_sign_slopes_v1.csv")
assert Gp.groupby("season").size().tolist() == [16, 35, 24] and len(Sr) == 30
REC = []
def rec(**kv): REC.append(kv)
W_, H_ = 190, 150
fig = plt.figure(figsize=(W_ / 25.4, H_ / 25.4))
BG = fig.add_axes([0, 0, 1, 1]); BG.set_xlim(0, W_); BG.set_ylim(0, H_); BG.axis("off")
def ax_mm(x, y, w, h): return fig.add_axes([x / W_, y / H_, w / W_, h / H_])
def clean(a, keep=("left", "bottom")):
    for s in a.spines: a.spines[s].set_visible(s in keep)
def title(x, y, L, t):
    BG.text(x, y, L, ha="left", va="top", fontweight="bold"); BG.text(x + 6.2, y, t, ha="left", va="top", fontweight="bold")
Y = (2023, 2024, 2025); YR = 91; HR = 46                                   # row 1 axes bottom and height (mm)
# ------------------------------------------------------------------ (a) water supply and demand
a = ax_mm(18, YR, 40, HR)
for i, s in enumerate(Y):
    q = Rg[(Rg.season == s) & (Rg["plot"] != "Dryland")]
    rain, eto = q.rain_mm.iloc[0], q.eto_mm.iloc[0]; assert q.rain_mm.nunique() == 1 and q.eto_mm.nunique() == 1
    irr = np.nan if q.irrigation_mm.isna().any() else q.irrigation_mm.mean()
    a.bar(i - 0.19, rain, 0.36, color=WATER, lw=0)
    if np.isnan(irr): a.text(i + 0.19, 8, "Not Logged", rotation=90, ha="center", va="bottom")
    else: a.bar(i + 0.19, irr, 0.36, color="white", edgecolor=WATER, hatch="//////", lw=0.5)
    a.plot([i - 0.42, i + 0.42], [eto, eto], color="black", lw=1.4, solid_capstyle="butt")
    rec(panel="a", item="water", season=s, rain_mm=rain, irrigation_mm_mean_irrigated=irr, eto_mm=eto, source="canopy_sign_regime_v1")
a.set_xticks(range(3)); a.set_xticklabels([str(s) for s in Y]); a.tick_params(axis="x", length=0)
a.set_ylim(0, 420); a.set_yticks([0, 100, 200, 300, 400]); a.set_ylabel("Water Total (mm)"); clean(a)
title(2, H_ - 2, "(a)", "Water Supply and Demand")
# ------------------------------------------------------------------ (b) plot contrast on each date
b = ax_mm(80, YR, 52, HR)
b.axhline(0, color="#D0D0D0", lw=0.5, zorder=0); b.axvline(0, color="#D0D0D0", lw=0.5, zorder=0)
LBL = {2023: (-0.042, -0.27, "right", "center"), 2024: (0.119, 0.16, "left", "center"), 2025: (0.158, 1.25, "right", "center")}
for s in Y:
    q = Gp[Gp.season == s]; b.plot(q.ndvi_gap, q.vwc_gap_profile_pct, "o", ms=3.2, color=SC[s], mec="white", mew=0.3, zorder=3)
    k = np.polyfit(q.ndvi_gap, q.vwc_gap_profile_pct, 1); xx = np.array([q.ndvi_gap.min(), q.ndvi_gap.max()])
    b.plot(xx, np.polyval(k, xx), color=SC[s], lw=1.0, zorder=2)
    lx, ly, ha, va = LBL[s]; b.text(lx, ly, str(s), ha=ha, va=va, color=SC[s] if s != 2023 else "#8C8C8C", fontweight="bold")
    for _, r in q.iterrows():
        rec(panel="b", item="date", season=s, date=r.date_utc.date().isoformat(), ndvi_gap=r.ndvi_gap, vwc_gap_root_zone_pct=r.vwc_gap_profile_pct, source="canopy_sign_gaps_v1")
    rec(panel="b", item="ols line", season=s, slope=k[0], intercept=k[1], x_min=xx[0], x_max=xx[1], source="canopy_sign_gaps_v1 (np.polyfit)")
b.set_xlim(-0.07, 0.16); b.set_ylim(-1.55, 1.4)
b.set_xticks([-0.05, 0, 0.05, 0.1, 0.15]); b.set_xticklabels([MN + "0.05", "0", "0.05", "0.1", "0.15"])
b.set_yticks([-1, -0.5, 0, 0.5, 1]); b.set_yticklabels([MN + "1", MN + "0.5", "0", "0.5", "1"])
b.set_xlabel("NDVI Gap, Irrigated Minus Rainfed"); b.set_ylabel("Root-Zone VWC Gap (%)"); clean(b)
title(64, H_ - 2, "(b)", "Plot Contrast on Each Image Date")
# ------------------------------------------------------------------ (d) response to greening (observed vs model-derived)
for k, (t, lab) in enumerate([("profile", "Root Zone"), ("shallow", "10 cm")]):
    d = ax_mm(158, YR + 29 - k * 29, 28, 17); d.axvline(0, color="#D0D0D0", lw=0.5, zorder=0)
    for i, s in enumerate(Y):
        for wht, col, off in [("observed", "black", 0.16), ("model (PlanetScope contribution)", PS, -0.16)]:
            r = Sl[(Sl.target == t) & (Sl.season == s) & (Sl.what == wht)]; assert len(r) == 1; r = r.iloc[0]
            d.plot([r.lo, r.hi], [2 - i + off] * 2, color=col, lw=0.9, solid_capstyle="butt"); d.plot(r.slope_pct_per_0p1_ndvi, 2 - i + off, "o", ms=3.2, color=col)
            rec(panel="d", item=wht, depth=lab, season=s, value=r.slope_pct_per_0p1_ndvi, lo=r.lo, hi=r.hi, n=int(r.n), n_dates=int(r.n_dates), source="canopy_sign_slopes_v1")
    d.set_ylim(-0.6, 2.6); d.set_yticks([2, 1, 0]); d.set_yticklabels([str(s) for s in Y]); d.tick_params(axis="y", length=0)
    d.set_xlim(-0.25, 0.15); d.set_xticks([-0.2, 0, 0.1]); d.set_xticklabels([MN + "0.2", "0", "0.1"])
    clean(d, ("bottom",)); d.set_title(lab, fontweight="bold", pad=3)
    if k: d.set_xlabel("% VWC per 0.1 NDVI")
title(146, H_ - 2, "(d)", "Response to Greening")
# ------------------------------------------------------------------ (c) sign matrix
GROUPS = [("Between Plots", [("between plots", "Season"), ("between plots, trend removed", "Date Trend Removed")]),
          ("Within Plot", [("season", "Season"), ("season, trend removed", "Date Trend Removed"), ("change within 4 days", "Change Within 4 Days")])]
CW, CH, GAPG = 13, 6.4, 2.4; X0 = {"profile": 62, "shallow": 110}; YT = YR - 33
title(2, YT + 16, "(c)", "Sign of Greenness and Moisture by Time Scale")
for t, lab in [("profile", "Root Zone"), ("shallow", "10 cm")]:
    BG.text(X0[t] + 1.5 * CW, YT + 7.2, lab, ha="center", va="bottom", fontweight="bold")
    for j, s in enumerate(Y): BG.text(X0[t] + (j + 0.5) * CW, YT + 1.4, str(s), ha="center", va="bottom")
y = YT
for gi, (gname, rows) in enumerate(GROUPS):
    if gi: y -= GAPG
    gtop = y
    for sc, rlab in rows:
        y -= CH
        BG.text(X0["profile"] - 2.2, y + CH / 2, rlab, ha="right", va="center")
        for t in ("profile", "shallow"):
            for j, s in enumerate(Y):
                r = Sr[(Sr.target == t) & (Sr.season == s) & (Sr.scale == sc)]; assert len(r) == 1; r = r.iloc[0]
                x = X0[t] + j * CW
                BG.add_patch(plt.Rectangle((x + 0.3, y + 0.3), CW - 0.6, CH - 0.6, facecolor=CM((r.R + 1) / 2), lw=0))
                BG.text(x + CW / 2, y + CH / 2, fmt(r.R), ha="center", va="center", fontweight="bold" if r.ci_excludes_0 else "normal",
                        color="white" if abs(r.R) > 0.55 else "black")
                rec(panel="c", item=sc, depth="Root Zone" if t == "profile" else "10 cm", season=s, value=r.R, lo=r.R_lo, hi=r.R_hi,
                    ci_excludes_0=bool(r.ci_excludes_0), n=int(r.n), n_dates=int(r.n_dates), source="canopy_sign_scale_R_v1")
    BG.text(2, (gtop + y) / 2, gname, ha="left", va="center", fontweight="bold")
    BG.plot([25.5, 25.5], [y + 0.6, gtop - 0.6], color="#9A9A9A", lw=0.6)          # bracket joining the rows of a group
YB = y
# colour key with its meaning at both ends
cb = ax_mm(168, YB + 5.5, 3.4, YT - YB - 9)
cb.imshow(np.linspace(1, -1, 200)[:, None], cmap=CM, vmin=-1, vmax=1, aspect="auto", extent=[0, 1, -1, 1])
cb.set_xticks([]); cb.yaxis.tick_right(); cb.set_yticks([-1, 0, 1]); cb.set_yticklabels([MN + "1", "0", "1"])
for s_ in cb.spines.values(): s_.set_visible(True); s_.set_linewidth(0.5)
BG.text(169.7, YT - 0.4, "Greener, Wetter", ha="center", va="bottom"); BG.text(169.7, YB + 2.6, "Greener, Drier", ha="center", va="top")
BG.text(180, YB + 5.5 + (YT - YB - 9) / 2, "R", ha="left", va="center")
# ------------------------------------------------------------------ legend (LRN-004/007): two centred rows
RR = fig.canvas.get_renderer()
def tw(t):
    x = BG.text(0, 0, t); w = x.get_window_extent(RR).width / fig.dpi * 25.4; x.remove(); return w
LGR = [[("rain", "Rain"), ("irr", "Irrigation, Irrigated Plots"), ("eto", "ETo")],
       [("obs", "Observed"), ("mod", "Model (PlanetScope Contribution)"), ("bold", "Bold R: 95 % CI Excludes 0")]]
lowest = min(t.get_window_extent(RR).y0 for t in BG.texts) / fig.dpi * 25.4
for r_, LG in enumerate(LGR):
    wsum = sum(5 + 1.6 + tw(t) for _, t in LG) + 6 * (len(LG) - 1); x = (W_ - wsum) / 2; yy = 10.5 - r_ * 5.8
    for k_, t in LG:
        if k_ == "rain": BG.add_patch(plt.Rectangle((x, yy - 1.5), 5, 3, facecolor=WATER, lw=0))
        elif k_ == "irr": BG.add_patch(plt.Rectangle((x, yy - 1.5), 5, 3, facecolor="white", edgecolor=WATER, hatch="//////", lw=0.5))
        elif k_ == "eto": BG.plot([x, x + 5], [yy, yy], color="black", lw=1.4, solid_capstyle="butt")
        elif k_ == "obs": BG.plot([x, x + 5], [yy, yy], color="black", lw=0.9); BG.plot(x + 2.5, yy, "o", ms=3.2, color="black")
        elif k_ == "mod": BG.plot([x, x + 5], [yy, yy], color=PS, lw=0.9); BG.plot(x + 2.5, yy, "o", ms=3.2, color=PS)
        elif k_ == "bold": BG.text(x + 2.5, yy, "0.5", ha="center", va="center", fontweight="bold")
        BG.text(x + 6.6, yy, t, ha="left", va="center"); x += 5 + 1.6 + tw(t) + 6
    rec(panel="legend", item="row_extent_mm", value=round((W_ - wsum) / 2, 1), value2=round((W_ + wsum) / 2, 1), note=f"y = {yy:.1f} mm")
rec(panel="layout", item="matrix_bottom_mm", value=round(YB, 1), note=f"lowest text before legend {lowest:.1f} mm")
pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME, "matrix bottom", round(YB, 1), [r for r in REC if r.get("panel") == "legend"])
