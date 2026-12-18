"""AquaFuse Fig. 9 - Image record (v2, 18 Dec 2026; from v1 of 14 Dec). v2 change: the 2 standard-quality
days whose plot-clearness was never returned (status "unchecked") are shown in one class with the cloud or shadow days,
renamed "Not Clear over Plots"; no separate status is drawn. Counts, sieve totals and all other panels are unchanged.
v1 notes follow. Concept 'the intermittent eye' with the recommended
options: (a) observation sieve, (b) PlanetScope vs Sentinel-2 plot NDVI, (c) sky calendar with
the cause of every missing PlanetScope day, (d) waiting time from storms and irrigations to the next clear image,
(e) fair-weather sampling (rain-day share and root-zone probe z on all days vs clear PlanetScope days). PNG only.

Every value is read from stored files (inputs/ holds copies):
(a), (c), (d), (e): 5_field_imagery/image_sampling_v1/ (rq3_06_image_sampling.py, verify 9/9 PASS):
    image_sieve_v1.csv, image_day_status_v1.csv, image_event_wait_v1.csv, image_fair_weather_v1.csv, image_probe_days_v1.csv
(b): planetscope_extract/ps_vs_s2_ndvi_pairs_v1.csv (94 plot pairs within +/-1 day); pixels per plot from
     rq3_table/rq3_ps_plot_day_v1.csv (ps_n_pixels_ge50) and rq3_s2_plot_day_v1.csv (s2_n_px_ge50).
Outputs: Fig9_image_record_v1.png (600 dpi), _plotted_values.csv, _caption.txt.
Set AQF_CHECK_PDF=<path> to also write a PDF for the Brain text check only (kept outside the figure folder).
"""
from pathlib import Path
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
INP = HERE / "inputs"
sys.path.insert(0, str(INP))
BRAIN = HERE.parents[2] / "Research Brain" / "templates"
for f in list((INP / "fonts").glob("*.ttf")) + (list((BRAIN / "fonts").glob("*.ttf")) if BRAIN.exists() else []):
    matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
NAME = "Fig9_image_record_v2"
WATER, PS, S2C, BOXG = "#0072B2", "#009E73", "#6E6E6E", "#BDBDBD"
ST_COL = {"used": PS, "cloud_or_shadow": "#7FCBB1", "test_only": "#C9E9DE"}       # lighter = dropped earlier in the sieve
BACK = "#F3F3F3"                                                                   # season window, no scene
SIEVE = [("season_days", "Season Days", "#E4E4E4"), ("any_planetscope_scene", "Any PlanetScope Scene", ST_COL["test_only"]),
         ("standard_quality", "Standard Quality", ST_COL["cloud_or_shadow"]), ("clear_over_plots_used", "Clear over Plots (Used)", PS),
         ("sentinel2_clear", "Sentinel-2 Clear", S2C)]
SHADE = {2023: "#B0B0B0", 2024: "#6A6A6A", 2025: "#000000"}
MK = {"Dryland": "o", "AquaSpy": "s", "Water Schedule": "^"}
Y = (2023, 2024, 2025)
REC = []
def rec(**kv): REC.append(kv)

SV = pd.read_csv(INP / "image_sieve_v1.csv")
DS = pd.read_csv(INP / "image_day_status_v1.csv", parse_dates=["date"])
N_UNCHK = int((DS.ps_status == "unchecked").sum()); assert N_UNCHK == 2
DS["ps_status"] = DS.ps_status.replace({"unchecked": "cloud_or_shadow"})   # v2: one "Not Clear over Plots" class
EV = pd.read_csv(INP / "image_event_wait_v1.csv", parse_dates=["date"])
FW = pd.read_csv(INP / "image_fair_weather_v1.csv")
PD = pd.read_csv(INP / "image_probe_days_v1.csv", parse_dates=["date_utc"])
PR = pd.read_csv(INP / "ps_vs_s2_ndvi_pairs_v1.csv")
RP = pd.read_csv(INP / "rq3_ps_plot_day_v1.csv"); RS = pd.read_csv(INP / "rq3_s2_plot_day_v1.csv")

# ------------------------------------------------------------------ checks
sv = SV.set_index(["season", "stage"]).days
assert [sv[(y, "clear_over_plots_used")] for y in Y] == [17, 37, 35] and sum(sv[(y, "sentinel2_clear")] for y in Y) == 25
for y in Y:
    d = DS[DS.season == y]
    assert len(d) == sv[(y, "season_days")] and (d.ps_status == "used").sum() == sv[(y, "clear_over_plots_used")]
    assert d.s2_clear.sum() == sv[(y, "sentinel2_clear")]
assert (EV.event == "storm").sum() == 43 and (EV.event == "irrigation").sum() == 47
assert len(PR) == 94 and PR.lag_days.abs().max() <= 1
R_ = np.corrcoef(PR.ps_ndvi, PR.s2_ndvi)[0, 1]; B_ = (PR.ps_ndvi - PR.s2_ndvi).mean()
assert round(R_, 2) == 0.95 and round(B_, 2) == 0.02                                             # stored headline
fw = FW.set_index(["season", "group"])
for y in Y:                                                                                      # z medians re-derived
    p = PD[PD.year == y]
    assert abs(p.z.median() - fw.loc[(str(y), "all_probe_days"), "z_median"]) < 1e-3
    assert abs(p[p.ps_day].z.median() - fw.loc[(str(y), "planetscope_days"), "z_median"]) < 1e-3
PXP = RP.groupby("treatment").ps_n_pixels_ge50.median(); PXS = RS.groupby("treatment").s2_n_px_ge50.median()

# ------------------------------------------------------------------ canvas (mm)
W_, H_ = 190, 234
fig = plt.figure(figsize=(W_ / 25.4, H_ / 25.4))
BG = fig.add_axes([0, 0, 1, 1]); BG.set_xlim(0, W_); BG.set_ylim(0, H_); BG.axis("off")
def ax_mm(x, y, w, h): return fig.add_axes([x / W_, y / H_, w / W_, h / H_])
def clean(ax, keep=("bottom", "left")):
    for sp in ("left", "right", "top", "bottom"):
        if sp not in keep: ax.spines[sp].set_visible(False)

# ------------------------------------------------------------------ (a) observation sieve = totals of the (c) rows
TOP1, HA = H_ - 10.0, 46.0
XA, WA = 34.0, 66.0
ax = ax_mm(XA, TOP1 - HA, WA, HA)
ORDER = [("used", PS), ("cloud_or_shadow", ST_COL["cloud_or_shadow"]), ("test_only", ST_COL["test_only"])]
RA, GA = 1.0, 0.85
for i, y in enumerate(Y):
    d = DS[DS.season == y]; y0 = i * (2 * RA + GA)
    n_season = len(d); ax.barh(y0, n_season, height=0.72, color=BACK, ec="#CFCFCF", lw=0.3, zorder=1)
    ax.barh(y0 + RA, n_season, height=0.72, color=BACK, ec="#CFCFCF", lw=0.3, zorder=1)
    left = 0
    for stt, col in ORDER:
        n = int((d.ps_status == stt).sum())
        if n == 0: continue
        if col is None: ax.barh(y0, n, left=left, height=0.72, color="white", ec=ST_COL["cloud_or_shadow"], hatch="xxxx", lw=0.3, zorder=2)
        else: ax.barh(y0, n, left=left, height=0.72, color=col, lw=0, zorder=2)
        if n >= 6: ax.text(left + n / 2, y0, str(n), ha="center", va="center", color="white" if stt == "used" else "black", zorder=3)
        rec(panel="a", season=y, item=f"planetscope_days_{stt}", value=n)
        left += n
    rec(panel="a", season=y, item="planetscope_days_no_scene", value=int((d.ps_status == "no_scene").sum()))
    ax.text(n_season - 1.5, y0, str(int((d.ps_status == "no_scene").sum())), ha="right", va="center", zorder=3)
    ax.text(n_season + 1.5, y0, str(n_season), ha="left", va="center")
    n2 = int(d.s2_clear.sum()); ax.barh(y0 + RA, n2, height=0.72, color=S2C, lw=0, zorder=2)
    ax.text(n2 + 1.5, y0 + RA, str(n2), ha="left", va="center", zorder=3)
    rec(panel="a", season=y, item="sentinel2_clear_days", value=n2); rec(panel="a", season=y, item="season_days", value=n_season)
    rec(panel="a", season=y, item="longest_gap_between_used_days", value=int(sv[(y, "longest_gap_between_used_days")]))
    assert left == sv[(y, "any_planetscope_scene")] and n_season == sv[(y, "season_days")]          # sieve = stacked statuses
    assert int((d.ps_status.isin(["used", "cloud_or_shadow", "unchecked"])).sum()) == sv[(y, "standard_quality")]
ax.set_ylim(3 * (2 * RA + GA) - GA - RA / 2 + 0.15, -RA / 2 - 0.15)
ax.set_yticks([i * (2 * RA + GA) + k * RA for i in range(3) for k in range(2)])
ax.set_yticklabels(["PlanetScope", "Sentinel-2"] * 3); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 110); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Season Days"); clean(ax, ("bottom",))
fig.canvas.draw()
for i, y in enumerate(Y):
    yc = ax.transData.transform((0, i * (2 * RA + GA) + RA / 2))[1] / fig.dpi * 25.4
    BG.text(1.0, yc, str(y), ha="left", va="center", fontweight="bold")
BG.text(0.2, H_ - 3.0, "(a)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ (b) cross-sensor consistency
XB = 128.0
ax = ax_mm(XB, TOP1 - HA, HA, HA)
ax.plot([0.1, 0.9], [0.1, 0.9], color="#8C8C8C", lw=0.6, ls=(0, (3, 2)), zorder=1)
for _, r in PR.iterrows():
    ax.plot(r.s2_ndvi, r.ps_ndvi, MK[r.treatment], ms=3.0, mfc="white", mec=SHADE[r.season], mew=0.7, zorder=3)
    rec(panel="b", season=r.season, plot=r.treatment, date=r.ps_date, item="ndvi_pair", value=round(r.ps_ndvi, 4),
        value2=round(r.s2_ndvi, 4), note=f"lag {r.lag_days} d")
ax.set_xlim(0.1, 0.9); ax.set_ylim(0.1, 0.9); ax.set_aspect("equal")
ax.set_xticks([0.2, 0.4, 0.6, 0.8]); ax.set_yticks([0.2, 0.4, 0.6, 0.8])
ax.set_xlabel("Sentinel-2 NDVI"); ax.set_ylabel("PlanetScope NDVI"); clean(ax)
ax.text(0.13, 0.87, f"R = {R_:.2f}\nBias = +{B_:.2f}", va="top", ha="left", linespacing=1.3)
rec(panel="b", item="R", value=round(R_, 4)); rec(panel="b", item="bias_ps_minus_s2", value=round(B_, 4))
for t in MK: rec(panel="b", plot=t, item="pixels_ge50_median", value=float(PXP[t]), value2=float(PXS[t]))
BG.text(XB - 18.5, H_ - 3.0, "(b)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ (c) sky calendar
XC, WC = 34.0, 152.0
RH, RGAP = 3.7, 0.55
ROWS = ["Rain", "Irrigation", "PlanetScope", "Sentinel-2"]
TOPC = TOP1 - HA - 22.0
SEASON_H = len(ROWS) * RH
for i, y in enumerate(Y):
    yb = TOPC - (i + 1) * SEASON_H - i * 4.0
    ax = ax_mm(XC, yb, WC, SEASON_H)
    off = pd.Timestamp(f"{y}-06-01")
    d = DS[DS.season == y]
    x0 = (d.date.min() - off).days; x1 = (d.date.max() - off).days + 1
    ax.add_patch(Rectangle((x0, 0), x1 - x0, SEASON_H, fc=BACK, ec="#CFCFCF", lw=0.3, zorder=0))
    for _, r in d.iterrows():
        x = (r.date - off).days
        if r.rain_mm >= 1: ax.add_patch(Rectangle((x + 0.08, 3 * RH + RGAP), 0.84, RH - 2 * RGAP, fc=WATER, ec="none"))
        if isinstance(r.irrigated_plots, str) and r.irrigated_plots:
            ax.add_patch(Rectangle((x + 0.08, 2 * RH + RGAP), 0.84, RH - 2 * RGAP, fc="white", ec=WATER, hatch="//////", lw=0.3))
        s = r.ps_status
        if s in ST_COL: ax.add_patch(Rectangle((x + 0.08, RH + RGAP), 0.84, RH - 2 * RGAP, fc=ST_COL[s], ec="none"))
        elif s == "unchecked":
            ax.add_patch(Rectangle((x + 0.08, RH + RGAP), 0.84, RH - 2 * RGAP, fc="white", ec=ST_COL["cloud_or_shadow"], hatch="xxxx", lw=0.3))
        if r.s2_clear: ax.add_patch(Rectangle((x + 0.08, RGAP), 0.84, RH - 2 * RGAP, fc=S2C, ec="none"))
        rec(panel="c", season=y, date=r.date.date(), item="day", value=r.rain_mm, note=f"{s}|s2={bool(r.s2_clear)}|irr={r.irrigated_plots if isinstance(r.irrigated_plots, str) else ''}")
    if y == 2023: ax.text((x0 + x1) / 2, 2.5 * RH, "No Log", ha="center", va="center", color="#555555")
    ax.set_xlim(0, 137); ax.set_ylim(0, SEASON_H)
    ax.set_yticks([(3.5 - k) * RH for k in range(4)]); ax.set_yticklabels(ROWS); ax.tick_params(axis="y", length=0)
    ms = [pd.Timestamp(f"{y}-{m:02d}-01") for m in (6, 7, 8, 9, 10)]
    ax.set_xticks([(m - off).days for m in ms]); ax.set_xticklabels([m.strftime("%b") for m in ms] if i == 2 else [])
    ax.tick_params(axis="x", length=2 if i == 2 else 0)
    clean(ax, ("bottom",) if i == 2 else ())
    BG.text(1.0, yb + SEASON_H / 2, str(y), ha="left", va="center", fontweight="bold")
BOTC = TOPC - 3 * SEASON_H - 8.0
BG.text(0.2, TOPC + 7.0, "(c)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ (d) waiting time
X0, PW = 24.5, 77.0
TOPD, HD = BOTC - 20.0, 44.0
ax = ax_mm(X0, TOPD - HD, PW, HD)
for sen, col, c in (("planetscope", PS, "wait_planetscope_d"), ("sentinel2", S2C, "wait_sentinel2_d")):
    for ev, ls in (("storm", "-"), ("irrigation", (0, (3.2, 1.6)))):
        w = EV[EV.event == ev][c].values.astype(float); n = len(w)
        xs = np.arange(0, 22); ys = np.array([(w <= k).sum() / n for k in xs])
        ax.step(xs, ys, where="post", color=col, ls=ls, lw=1.1, zorder=3)
        for k in (0, 1, 3, 7): rec(panel="d", sensor=sen, item=f"{ev}_share_within_{k}d", value=round(float((w <= k).sum() / n), 4),
                                    note=f"n={n}, no later image={int(np.isnan(w).sum())}")
        rec(panel="d", sensor=sen, item=f"{ev}_median_wait_d", value=float(np.nanmedian(w)))
ax.set_xlim(0, 21); ax.set_ylim(0, 1.0); ax.set_xticks([0, 3, 7, 14, 21])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_xlabel("Days to Next Clear Image"); ax.set_ylabel("Share of Events"); clean(ax)
BG.text(0.2, TOPD + 7.0, "(d)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ (e) fair-weather sampling
XE, WE = 128.0, 58.0
HE1, HE2, GE = 10.0, 26.0, 5.0
ax1 = ax_mm(XE, TOPD - HE1, WE, HE1)
ax2 = ax_mm(XE, TOPD - HE1 - GE - HE2, WE, HE2)
for i, y in enumerate(Y):
    for j, (grp, col) in enumerate((("all_probe_days", BOXG), ("planetscope_days", PS))):
        r = fw.loc[(str(y), grp)]; x = i * 3 + j
        ax1.bar(x, r.rain_day_share * 100, width=0.75, color=col, lw=0)
        ax1.text(x, r.rain_day_share * 100 + 2, f"{r.rain_day_share * 100:.0f}", ha="center", va="bottom")
        p = PD[(PD.year == y) & (PD.ps_day if j else True)].z.dropna()
        lo, hi = np.percentile(p, [5, 95])
        ax2.plot([x, x], [lo, r.z_q25], color="black", lw=0.6); ax2.plot([x, x], [r.z_q75, hi], color="black", lw=0.6)
        ax2.add_patch(Rectangle((x - 0.375, r.z_q25), 0.75, r.z_q75 - r.z_q25, fc=col, ec="black", lw=0.5, zorder=2))
        ax2.plot([x - 0.375, x + 0.375], [r.z_median, r.z_median], color="black", lw=1.0, zorder=3)
        rec(panel="e", season=y, group=grp, item="rain_day_share", value=r.rain_day_share, note=f"n_days={r.n_days}")
        rec(panel="e", season=y, group=grp, item="z_q25_median_q75", value=r.z_median, value2=f"{r.z_q25}|{r.z_q75}",
            note=f"whiskers p5-p95 {lo:.3f}|{hi:.3f}; n_plot_days={r.n_plot_days}")
ax1.set_ylim(0, 50); ax1.set_yticks([]); ax1.set_title("Rain Days (%)", pad=8, fontweight="bold")
ax1.set_xlim(-0.7, 7.7); ax1.set_xticks([]); clean(ax1, ("bottom",))
ax2.axhline(0, color="#8C8C8C", lw=0.5, ls=(0, (3, 2)), zorder=1)
ax2.set_xlim(-0.7, 7.7); ax2.set_xticks([0.5, 3.5, 6.5]); ax2.set_xticklabels([str(y) for y in Y]); ax2.tick_params(axis="x", length=0)
ax2.set_ylim(-2.5, 2.5); ax2.set_yticks([-2, -1, 0, 1, 2]); ax2.set_yticklabels(["−2", "−1", "0", "1", "2"])
ax2.set_ylabel(r"Probe 10-60 $\mathregular{cm}$ (z)"); clean(ax2)
BG.text(XB - 18.5, TOPD + 7.0, "(e)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ legend (LRN-004/007)
fig.canvas.draw(); RR = fig.canvas.get_renderer()
def tw(t):
    x = BG.text(0, 0, t); w = x.get_window_extent(RR).width / fig.dpi * 25.4; x.remove(); return w
lowest = min(a.get_tightbbox(RR).y0 for a in fig.axes if a is not BG) / fig.dpi * 25.4
yL = lowest - 8.5 - 2.0
ROW = [[("sw", WATER, "Rain"), ("hatch", "//////", "Irrigation"), ("sw", PS, "PlanetScope Clear"),
        ("sw", ST_COL["cloud_or_shadow"], "Not Clear over Plots")],
       [("sw", ST_COL["test_only"], "Test Quality Only"), ("bk", BACK, "No Scene"), ("sw", S2C, "Sentinel-2 Clear"),
        ("ln", "-", "After Storm"), ("ln", (0, (3.2, 1.6)), "After Irrigation")],
       [("mk", "Dryland", "Dryland"), ("mk", "AquaSpy", "AquaSpy"), ("mk", "Water Schedule", "Water Schedule"),
        ("se", 2023, "2023"), ("se", 2024, "2024"), ("se", 2025, "2025"),
        ("sw", BOXG, "All Probe Days")]]
for r, row in enumerate(ROW):
    wsum = sum(5 + 1.6 + tw(t) for _, _, t in row) + 6.0 * (len(row) - 1); x = (W_ - wsum) / 2; y = yL - r * 6.0
    for k, c, t in row:
        if k == "sw": BG.add_patch(Rectangle((x, y - 1.2), 5, 2.4, fc=c, ec="none"))
        elif k == "bk": BG.add_patch(Rectangle((x, y - 1.2), 5, 2.4, fc=c, ec="#CFCFCF", lw=0.3))
        elif k == "hatch": BG.add_patch(Rectangle((x, y - 1.2), 5, 2.4, fc="white", ec=WATER, hatch=c, lw=0.3))
        elif k == "hatchg": BG.add_patch(Rectangle((x, y - 1.2), 5, 2.4, fc="white", ec=ST_COL["cloud_or_shadow"], hatch=c, lw=0.3))
        elif k == "ln": BG.plot([x, x + 5], [y, y], color="black", ls=c, lw=1.1)
        elif k == "mk": BG.plot(x + 2.5, y, MK[c], ms=3.4, mfc="white", mec="black", mew=0.7)
        elif k == "se": BG.plot(x + 2.5, y, "o", ms=3.4, mfc="white", mec=SHADE[c], mew=0.9)
        BG.text(x + 6.6, y, t, ha="left", va="center"); x += 5 + 1.6 + tw(t) + 6.0
    rec(panel="legend", item="row_extent_mm", value=round((W_ - wsum) / 2, 1), value2=round((W_ + wsum) / 2, 1))
rec(panel="legend", item="lowest_text_to_first_row_mm", value=round(lowest - (yL + 2.0), 1), note=f"bottom row y = {yL - 12:.1f} mm")

pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME, "| bottom legend row y =", round(yL - 12, 1), "mm |", [r for r in REC if r.get("panel") == "legend"])
