"""AquaFuse Fig. 7 - irrigation-day response (v1, 13 Dec 2026). Concept ('each irrigation is a small trial with
an untreated twin'), recommended options (event-aligned medians approved; window -3..+3 d; one ladder marker per plot-season;
rain-confounded events shown faded; share-rising kept for the text). Layout: (a), (b) and (c) stacked, each
the full figure width. PNG only.

(a) Ledger: Kensington daily rain (solid bars, up) and every logged irrigation (hatched bars, down; square AquaSpy, triangle
    Water Schedule), 2024 and 2025. Events with rain >= 1 mm summed over the day before to the day after are faded (not
    tested, rq1_02_regime_gap.py rule); green bar = full canopy (Fig. 3 v2 plotted values: plot-mean PlanetScope NDVI >= half
    its seasonal amplitude).
(b) Event-aligned change since the day before each rain-free irrigation (value minus value on day -1, over the plot-season SD
    of that series), days -3..+3; median and interquartile range over events; a day is dropped from an event once a later
    day has rain >= 1 mm or irrigation. Irrigated probe, Dryland probe on the same dates (2025 Dryland 10 cm excluded), and
    the product pixel (same value over every plot). New derived numbers.
(c) Effect ladder read from rq1_irrigation_day_response.csv (box4_step2_v3): mean 2-day change on irrigation days minus
    control days (z of D2), 95 % CI; one marker per plot-season.
Inputs (inputs/): box4_analysis_long.csv, rq1_irrigation_days_used.csv, rq1_irrigation_day_response.csv.
Outputs: Fig7_irrigation_day_v1.png (600 dpi), _plotted_values.csv, _caption.txt.
Set AQF_CHECK_PDF=<path> to also write a PDF for the Brain text check only (kept outside the figure folder).
"""
from pathlib import Path
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
INP = HERE / "inputs"
sys.path.insert(0, str(INP))
BRAIN = HERE.parents[2] / "Research Brain" / "templates"
for f in list((INP / "fonts").glob("*.ttf")) + (list((BRAIN / "fonts").glob("*.ttf")) if BRAIN.exists() else []):
    matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
plt.rcParams.update({"hatch.linewidth": 0.45})
NAME = "Fig7_irrigation_day_v1"
WATER, PS, DAYBAND = "#0072B2", "#009E73", "#E3EEF6"
COL = {"probe_irr": "#000000", "probe_dry": "#8C8C8C", "SMAP_L4": "#56B4E9", "ERA5_Land": "#E69F00", "GLDAS_Noah": "#CC79A7"}
LAB = {"probe_irr": "Irrigated Probe", "probe_dry": "Dryland Probe", "SMAP_L4": "SMAP L4", "ERA5_Land": "ERA5-Land", "GLDAS_Noah": "GLDAS-Noah"}
ROWLAB = {"probe_irr": "Irrigated", "probe_dry": "Dryland", "SMAP_L4": "SMAP L4", "ERA5_Land": "ERA5-Land", "GLDAS_Noah": "GLDAS-Noah"}
MK = {"AquaSpy": "s", "Water Schedule": "^"}; SH = {2024: "#6A6A6A", 2025: "#000000"}
CANOPY = {2024: ("2024-07-28", "2024-09-16"), 2025: ("2025-07-14", "2025-09-10")}   # Fig3_three_seasons_v2_plotted_values.csv
TG = [("shallow", "10 cm"), ("profile", "10-60 cm")]
FADE = 0.32
REC = []
def rec(**kv): REC.append(kv)

L = pd.read_csv(INP / "box4_analysis_long.csv", parse_dates=["date_utc"])
rain = L.drop_duplicates("date_utc").set_index("date_utc").rain_mm.sort_index()
U = pd.read_csv(INP / "rq1_irrigation_days_used.csv", parse_dates=["date"])
R = pd.read_csv(INP / "rq1_irrigation_day_response.csv")
b = L[(L["product"] == "SMAP_L4") & (L.target == "profile")]
I = b[b.irrigation_mm > 0][["date_utc", "plot", "year", "irrigation_mm"]].copy()
I["rain_3d"] = [rain.reindex(pd.date_range(d - pd.Timedelta(days=1), d + pd.Timedelta(days=1))).fillna(0).sum() for d in I.date_utc]
I["tested"] = I.rain_3d < 1
used = set(zip(U["plot"], U.date))
assert all(((p, d) in used) == t for p, d, t in zip(I["plot"], I.date_utc, I.tested)), "ledger rule differs from step-2 event list"
assert len(I) == 47 and I.tested.sum() == 26
assert L[L.irrigation_mm > 0]["prod"].notna().all()          # every product has a value on every irrigation day

# ------------------------------------------------------------------ canvas (mm)
W_, H_ = 190, 193
fig = plt.figure(figsize=(W_ / 25.4, H_ / 25.4))
BG = fig.add_axes([0, 0, 1, 1]); BG.set_xlim(0, W_); BG.set_ylim(0, H_); BG.axis("off")
def ax_mm(x, y, w, h): return fig.add_axes([x / W_, y / H_, w / W_, h / H_])
X0, PW, PG = 24.5, 77.0, 8.0                 # two columns per row, identical in (a), (b), (c)
XS = [X0, X0 + PW + PG]

# ------------------------------------------------------------------ (a) ledger
HA = 27.0; TOPA = H_ - 12.0
for i, y in enumerate((2024, 2025)):
    ax = ax_mm(XS[i], TOPA - HA, PW, HA)
    d0, d1 = pd.Timestamp(f"{y}-06-25"), pd.Timestamp(f"{y}-09-20")
    r = rain[(rain.index >= d0) & (rain.index <= d1)]
    ax.bar(r.index, r.values, width=0.9, color=WATER, lw=0)
    for dt, v in r.items(): rec(panel="a", year=y, item="rain_mm", date=dt.date(), value=v)
    for p, off in (("AquaSpy", -0.24), ("Water Schedule", 0.24)):
        for _, e in I[(I.year == y) & (I["plot"] == p)].iterrows():
            a = 1.0 if e.tested else FADE; x = e.date_utc + pd.Timedelta(days=off)
            ax.bar(x, -e.irrigation_mm, width=0.46, color="white", edgecolor=WATER, hatch="//////", lw=0.5, alpha=a)
            ax.plot(x, -e.irrigation_mm - 3.4, MK[p], ms=2.9, mfc="black", mec="black", mew=0.4, alpha=a)
            rec(panel="a", year=y, item="irrigation_mm", plot=p, date=e.date_utc.date(), value=e.irrigation_mm,
                rain_3d_mm=round(e.rain_3d, 1), tested=bool(e.tested))
    c0, c1 = map(pd.Timestamp, CANOPY[y]); ax.plot([c0, c1], [43, 43], color=PS, lw=2.4, solid_capstyle="butt")
    rec(panel="a", year=y, item="full_canopy", start=c0.date(), end=c1.date())
    ax.axhline(0, color="black", lw=0.6); ax.set_xlim(d0, d1); ax.set_ylim(-34, 46)
    ax.set_yticks([-25, 0, 25]); ax.set_yticklabels(["25", "0", "25"])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=1)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_title(str(y), pad=8, fontweight="bold")
    if i == 0: ax.set_ylabel("Water (mm)")
    else: ax.set_yticklabels([])
BG.text(0.2, H_ - 3.0, "(a)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ (b) event-aligned trajectories
L["sd_o"] = L.groupby(["plot", "target", "product", "year"])["obs"].transform("std")
L["sd_p"] = L.groupby(["plot", "target", "product", "year"])["prod"].transform("std")
G = {k: g.set_index("date_utc").sort_index() for k, g in L.groupby(["plot", "target", "product"])}
K = list(range(-3, 4)); rows = []
for _, u in U.iterrows():
    t = u.target; pre = u.date - pd.Timedelta(days=1); irr = G[(u["plot"], t, "SMAP_L4")].irrigation_mm; stop = None
    for k in K:
        dd = u.date + pd.Timedelta(days=k)
        if stop is None and k >= 1 and (rain.get(dd, 0) >= 1 or irr.get(dd, 0) > 0): stop = k
        if stop is not None and k >= stop: continue
        for s, (pl, pr, c, sd) in {"probe_irr": (u["plot"], "SMAP_L4", "obs", "sd_o"), "probe_dry": ("Dryland", "SMAP_L4", "obs", "sd_o"),
                                   "SMAP_L4": (u["plot"], "SMAP_L4", "prod", "sd_p"), "ERA5_Land": (u["plot"], "ERA5_Land", "prod", "sd_p"),
                                   "GLDAS_Noah": (u["plot"], "GLDAS_Noah", "prod", "sd_p")}.items():
            if s == "probe_dry" and t == "shallow" and u.year == 2025: continue
            g = G[(pl, t, pr)]
            if dd in g.index and pre in g.index and np.isfinite(g.loc[dd, c]) and np.isfinite(g.loc[pre, c]):
                rows.append(dict(t=t, k=k, s=s, date=u.date, plot=u["plot"], v=(g.loc[dd, c] - g.loc[pre, c]) / g.loc[dd, sd]))
C = pd.DataFrame(rows)
HB = 36.0; TOPB = TOPA - HA - 18.0
for i, (t, tn) in enumerate(TG):
    ax = ax_mm(XS[i], TOPB - HB, PW, HB)
    ax.axvspan(-0.5, 0.5, color=DAYBAND, lw=0, zorder=0); ax.axhline(0, color="#BDBDBD", lw=0.6, zorder=1)
    for s in ("GLDAS_Noah", "ERA5_Land", "SMAP_L4", "probe_dry", "probe_irr"):
        q = C[(C.t == t) & (C.s == s)].groupby("k")
        m, lo, hi, n = q.v.median(), q.v.quantile(0.25), q.v.quantile(0.75), q.v.size()
        if s.startswith("probe"): ax.fill_between(m.index, lo, hi, color=COL[s], alpha=0.16 if s == "probe_irr" else 0.13, lw=0, zorder=2)
        ax.plot(m.index, m.values, color=COL[s], lw=1.5 if s == "probe_irr" else 1.0, ls=(0, (3, 1.5)) if s == "probe_dry" else "-",
                marker="o", ms=2.8, zorder=4 if s == "probe_irr" else 3)
        for k in m.index:
            rec(panel="b", depth=tn, series=LAB[s], day=int(k), n_events=int(n[k]), median_z=round(m[k], 4),
                q25_z=round(lo[k], 4), q75_z=round(hi[k], 4))
    ax.set_xticks(K); ax.set_xlim(-3.4, 3.4); ax.set_ylim(-1.6, 1.6); ax.set_yticks([-1, 0, 1]); ax.set_title(tn, pad=8)
    if i == 0: ax.set_ylabel("Change (z)"); ax.set_xlabel("Days Since Irrigation", x=(PW + PG / 2) / PW, ha="center")
    else: ax.set_yticklabels([])
BG.text(0.2, TOPB + 9.0, "(b)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ (c) effect ladder
SER = ["probe_irr", "probe_dry", "SMAP_L4", "ERA5_Land", "GLDAS_Noah"]
PY = [("AquaSpy", 2024), ("AquaSpy", 2025), ("Water Schedule", 2024), ("Water Schedule", 2025)]
HC = 38.0; TOPC = TOPB - HB - 22.5
for i, (t, tn) in enumerate(TG):
    ax = ax_mm(XS[i], TOPC - HC, PW, HC)
    ax.axvline(0, color="#BDBDBD", lw=0.6)
    for si, s in enumerate(SER):
        for j, (p, y) in enumerate(PY):
            name = {"probe_irr": f"probe_{p}", "probe_dry": "probe_Dryland"}.get(s, s)
            r = R[(R.target == t) & (R.irrigated_plot == p) & (R.year == y) & (R.series == name)]
            if r.empty: continue
            r = r.iloc[0]; yy = si + (j - 1.5) * 0.19
            ax.hlines(yy, r.ci_lo, r.ci_hi, color=COL[s], lw=0.9)
            ax.plot(r["diff"], yy, MK[p], ms=3.4, mfc=SH[y], mec=COL[s], mew=0.8, zorder=3)
            rec(panel="c", depth=tn, series=LAB[s], plot=p, year=y, n_irrigation_days=int(r.n_irrigation_days),
                n_control_days=int(r.n_control_days), metric="mean zD2 irrigation minus control", estimate=round(r["diff"], 4),
                ci_lo=round(r.ci_lo, 4), ci_hi=round(r.ci_hi, 4), share_rising=round(r.share_rising_on_irrigation_days, 3))
    ax.set_ylim(4.6, -0.6); ax.set_xlim(-1.4, 2.6); ax.set_xticks([-1, 0, 1, 2]); ax.set_title(tn, pad=8)
    ax.set_yticks(range(5)); ax.set_yticklabels([ROWLAB[s] for s in SER] if i == 0 else []); ax.tick_params(axis="y", length=0)
    if i == 0: ax.set_xlabel("Irrigation Minus Control Days (z)", x=(PW + PG / 2) / PW, ha="center")
BG.text(0.2, TOPC + 9.0, "(c)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ legend (LRN-004/007)
fig.canvas.draw(); R_ = fig.canvas.get_renderer()
def tw(t):
    x = BG.text(0, 0, t); w = x.get_window_extent(R_).width / fig.dpi * 25.4; x.remove(); return w
lowest = min(a.get_tightbbox(R_).y0 for a in fig.axes if a is not BG) / fig.dpi * 25.4
yL = lowest - 8.5 - 2.0
ROW = [[("line", s, LAB[s]) for s in ("probe_irr", "probe_dry", "SMAP_L4", "ERA5_Land", "GLDAS_Noah")],
       [("rain", None, "Rain"), ("irr", 1.0, "Irrigation, Tested"), ("irr", FADE, "Irrigation, Rain ± 1 d"), ("band", None, "Irrigation Day"), ("canopy", None, "Full Canopy")],
       [("mk", "AquaSpy", "AquaSpy"), ("mk", "Water Schedule", "Water Schedule"), ("yr", 2024, "2024"), ("yr", 2025, "2025")]]
for r, row in enumerate(ROW):
    wsum = sum(5 + 1.6 + tw(t) for _, _, t in row) + 6.0 * (len(row) - 1); x = (W_ - wsum) / 2; y = yL - r * 6.0
    for k, c, t in row:
        if k == "line":
            BG.plot([x, x + 5], [y, y], color=COL[c], lw=1.4, ls=(0, (3, 1.5)) if c == "probe_dry" else "-"); BG.plot(x + 2.5, y, "o", color=COL[c], ms=2.8)
        elif k == "rain": BG.add_patch(Rectangle((x + 1.5, y - 1.8), 2.0, 3.6, fc=WATER, ec="none"))
        elif k == "irr": BG.add_patch(Rectangle((x + 1.5, y - 1.8), 2.0, 3.6, fc="white", ec=WATER, hatch="//////", lw=0.5, alpha=c))
        elif k == "band": BG.add_patch(Rectangle((x, y - 1.8), 5, 3.6, fc=DAYBAND, ec="none"))
        elif k == "canopy": BG.plot([x, x + 5], [y, y], color=PS, lw=2.4, solid_capstyle="butt")
        elif k == "mk": BG.plot(x + 2.5, y, MK[c], ms=3.6, mfc="white", mec="black", mew=0.7)
        elif k == "yr": BG.plot(x + 2.5, y, "o", ms=3.6, mfc=SH[c], mec=SH[c])
        BG.text(x + 6.6, y, t, ha="left", va="center"); x += 5 + 1.6 + tw(t) + 6.0
    rec(panel="legend", metric="row_extent_mm", ci_lo=round((W_ - wsum) / 2, 1), ci_hi=round((W_ + wsum) / 2, 1))
rec(panel="legend", metric="lowest_text_to_first_row_mm", estimate=round(lowest - (yL + 2.0), 1), note=f"bottom row y = {yL - 12:.1f} mm")

pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME, "| bottom legend row y =", round(yL - 12, 1), "mm |", [r for r in REC if r.get("panel") == "legend"])
