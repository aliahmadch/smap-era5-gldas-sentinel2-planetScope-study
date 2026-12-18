"""AquaFuse Fig. 8 - RQ2 dry-alarm timing (v1, 13 Dec 2026). Concept 'two clocks' with the recommended options
: (a) alarm calendar with five rows per irrigated plot plus the Dryland probe as the rainfed
control (clipped bucket only in (c)); (b) calendar test on calendar dates, two seasons aligned with (a); (c) stacked hit /
late / miss bars with the hit CI and the chance line, plus Cohen's kappa rainfed vs irrigated; profile (10-60 cm) only;
layout as Fig. 7 (stacked, shared columns). PNG only. The exploratory date-percentile rank correlation is NOT used.

Every value is read from RQ2 box4_step4_v3 (rq2_01_irrigation_timing.py, master v3):
(a) days with relative dryness (percentile within the plot-season, pct_<source>) below 0.30, the script's alarm rule;
    logged irrigation days (irrigation_mm > 0) as vertical lines. Products are one pixel; each plot row uses that plot's
    percentile, which differs between plots only through the plot's valid-day mask (as analysed).
(b) pct_day_before of each of the 47 logged irrigations (rq2_irrigation_events_alarm.csv, threshold 0.30, profile); dots are
    the stored values for both plots; the product line is a guide through the per-date mean (plots differ by <= 0.06).
(c) left: hit / late / miss shares and the hit 95 % CI (rq2_irrigation_timing_summary.csv); chance = share of alarm days
    (0.296, every source except the clipped bucket). right: kappa with 95 % CI (rq2_dry_period_agreement.csv), rainfed
    (Dryland, 3 seasons) and irrigated (AquaSpy + Water Schedule, 3 seasons).
Inputs (inputs/): the four box4_step4_v3 CSVs. Outputs: Fig8_dry_alarm_v1.png (600 dpi), _plotted_values.csv, _caption.txt.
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
NAME = "Fig8_dry_alarm_v1"
THR = 0.30
WATER, ZONE = "#0072B2", "#F2E6D8"
SRC = ["probe", "SMAP_L4", "ERA5_Land", "GLDAS_Noah", "water_balance_rain_ETo"]
CS = SRC + ["bucket_clipped"]
COL = {"probe": "#000000", "dry": "#8C8C8C", "SMAP_L4": "#56B4E9", "ERA5_Land": "#E69F00", "GLDAS_Noah": "#CC79A7",
       "water_balance_rain_ETo": "#D55E00", "bucket_clipped": "#D55E00"}
LAB = {"probe": "Probe", "SMAP_L4": "SMAP L4", "ERA5_Land": "ERA5-Land", "GLDAS_Noah": "GLDAS-Noah",
       "water_balance_rain_ETo": "Water Balance", "bucket_clipped": "Clipped Bucket"}
MK = {"AquaSpy": "s", "Water Schedule": "^"}
SEAS = {2024: (pd.Timestamp("2024-06-08"), pd.Timestamp("2024-09-20")), 2025: (pd.Timestamp("2025-06-29"), pd.Timestamp("2025-10-12"))}
REC = []
def rec(**kv): REC.append(kv)

W = pd.read_csv(INP / "rq2_daily_relative_dryness.csv", parse_dates=["date_utc"])
A = pd.read_csv(INP / "rq2_irrigation_events_alarm.csv", parse_dates=["date"])
S = pd.read_csv(INP / "rq2_irrigation_timing_summary.csv")
K = pd.read_csv(INP / "rq2_dry_period_agreement.csv")
Wp = W[W.target == "profile"]
Ap = A[(A.threshold == THR) & (A.target == "profile")]
s3 = S[(S.threshold == THR) & (S.target == "profile")].set_index(["source", "metric"])
k3 = K[(K.threshold == THR) & (K.target == "profile") & (K.metric == "kappa")].set_index(["scope", "source"])

# ------------------------------------------------------------------ checks
for s in CS:
    g = Ap[Ap.source == s]
    assert len(g) == 47 and g.date.nunique() == 28 and g.pct_day_before.notna().all(), s        # no 'unobservable' event
    assert abs(g.hit.mean() - s3.loc[(s, "hit"), "estimate"]) < 1e-9
    assert abs((g.outcome == "late").mean() - s3.loc[(s, "late"), "estimate"]) < 1e-9
for _, e in Ap.iterrows():                                                                       # alarm rule re-applied
    d = Wp[(Wp["plot"] == e["plot"]) & (Wp.date_utc == e.date - pd.Timedelta(days=1))]
    assert len(d) == 1 and (d["pct_" + e.source].iloc[0] < THR) == e.hit
base = {s: round(float((Wp["pct_" + s] < THR).sum() / Wp["pct_" + s].notna().sum()), 3) for s in CS}
assert all(base[s] == 0.296 for s in SRC)
CHANCE = base["probe"]

# ------------------------------------------------------------------ canvas (mm)
W_, H_ = 190, 194
fig = plt.figure(figsize=(W_ / 25.4, H_ / 25.4))
BG = fig.add_axes([0, 0, 1, 1]); BG.set_xlim(0, W_); BG.set_ylim(0, H_); BG.axis("off")
def ax_mm(x, y, w, h): return fig.add_axes([x / W_, y / H_, w / W_, h / H_])
X0, PW, PG = 24.5, 77.0, 8.0
XS = [X0, X0 + PW + PG]
def months(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

# ------------------------------------------------------------------ (a) alarm calendar
RH = 3.9
rows = [("Dryland", "probe", "Dryland Probe")] + [(p, s, LAB[s]) for p in ("AquaSpy", "Water Schedule") for s in SRC]
GAPS = {1: 3.6, 6: 3.6}
ypos, y = [], 0.0
for i in range(len(rows)):
    y += GAPS.get(i, 0.0); ypos.append(y); y += RH
HA = y; TOPA = H_ - 12.0
for c, yr in enumerate((2024, 2025)):
    ax = ax_mm(XS[c], TOPA - HA, PW, HA)
    d0, d1 = SEAS[yr]; ax.set_xlim(d0 - pd.Timedelta(days=1), d1 + pd.Timedelta(days=1)); ax.set_ylim(HA, 0)
    for i, (p, s, lab) in enumerate(rows):
        g = Wp[(Wp["plot"] == p) & (Wp.year == yr)].sort_values("date_utc")
        on = (g["pct_" + s] < THR).values
        col = COL["dry"] if p == "Dryland" else COL[s]
        ax.plot([d0, d1], [ypos[i] + RH / 2] * 2, color="#E6E6E6", lw=0.4, zorder=0)
        for dt in g.date_utc[on]:
            ax.add_patch(Rectangle((mdates.date2num(dt) - 0.5, ypos[i] + 0.55), 1.0, RH - 1.1, fc=col, ec="none", zorder=2))
        # record alarm runs (start-end) for the plotted-values file
        runs, st = [], None
        for dt, o in zip(g.date_utc, on):
            if o and st is None: st = dt
            if not o and st is not None: runs.append((st, prev)); st = None
            prev = dt
        if st is not None: runs.append((st, prev))
        for a_, b_ in runs: rec(panel="a", year=yr, plot=p, source=s, item="alarm_run", date=a_.date(), date_end=b_.date())
        if p != "Dryland" and s == "probe":
            for dt in g.date_utc[g.irrigation_mm.fillna(0) > 0]:
                ax.plot([dt, dt], [ypos[i] - 0.2, ypos[i] + 5 * RH + 0.2], color=WATER, lw=0.6, zorder=3)
                rec(panel="a", year=yr, plot=p, item="irrigation", date=dt.date(), value=float(g.set_index("date_utc").irrigation_mm[dt]))
    for b, p in ((1, "AquaSpy"), (6, "Water Schedule")):
        ax.plot(mdates.date2num(d0) + 2, ypos[b] - 1.8, MK[p], ms=3.4, mfc="white", mec="black", mew=0.6, clip_on=False)
        ax.text(mdates.date2num(d0) + 5, ypos[b] - 1.8, p, ha="left", va="center")
    ax.set_yticks([ypos[i] + RH / 2 for i in range(len(rows))])
    ax.set_yticklabels([r[2] for r in rows] if c == 0 else []); ax.tick_params(axis="y", length=0)
    months(ax); ax.set_title(str(yr), pad=8, fontweight="bold")
    for sp in ("left", "right", "top"): ax.spines[sp].set_visible(False)
BG.text(0.2, H_ - 3.0, "(a)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ (b) percentile on the day before each irrigation
HB = 32.0; TOPB = TOPA - HA - 13.0
for c, yr in enumerate((2024, 2025)):
    ax = ax_mm(XS[c], TOPB - HB, PW, HB)
    d0, d1 = SEAS[yr]; ax.set_xlim(d0 - pd.Timedelta(days=1), d1 + pd.Timedelta(days=1)); ax.set_ylim(0, 1)
    ax.axhspan(0, THR, color=ZONE, lw=0, zorder=0)
    a = Ap[Ap.year == yr]
    for s in SRC[1:]:
        for p in ("AquaSpy", "Water Schedule"):
            for _, e in a[(a.source == s) & (a["plot"] == p)].iterrows():
                rec(panel="b", year=yr, plot=p, source=s, date=e.date.date(), value=e.pct_day_before)
        e = a[a.source == s]
        ax.plot(e.date, e.pct_day_before, "o", color=COL[s], ms=2.4, zorder=2)          # every event, both plots
        g = e.groupby("date").pct_day_before.mean().sort_index()   # guide line only: plots differ by <= 0.06 (masks)
        ax.plot(g.index, g.values, "-", color=COL[s], lw=0.9, zorder=2)
    for p in ("AquaSpy", "Water Schedule"):
        g = a[(a.source == "probe") & (a["plot"] == p)]
        ax.plot(g.date, g.pct_day_before, MK[p], ms=3.6, mfc="white", mec="black", mew=0.7, zorder=4, clip_on=False)
        for _, e in g.iterrows(): rec(panel="b", year=yr, plot=p, source="probe", date=e.date.date(), value=e.pct_day_before)
    months(ax)
    ax.set_yticks([0, 0.3, 0.5, 1.0]); ax.set_yticklabels(["0", "0.3", "0.5", "1"] if c == 0 else [])
    if c == 0: ax.set_ylabel("Percentile on Day Before")
BG.text(0.2, TOPB + 4.0, "(b)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ (c) scoreboard
HC = 28.0; TOPC = TOPB - HB - 19.0
ax = ax_mm(XS[0], TOPC - HC, PW, HC)
for i, s in enumerate(CS):
    h, l = s3.loc[(s, "hit"), "estimate"], s3.loc[(s, "late"), "estimate"]
    lo, hi = s3.loc[(s, "hit"), "ci_lo"], s3.loc[(s, "hit"), "ci_hi"]
    ax.barh(i, h, color=COL[s], height=0.62, lw=0)
    ax.barh(i, l, left=h, color=COL[s], alpha=0.35, height=0.62, lw=0)
    ax.barh(i, 1 - h - l, left=h + l, color="white", ec="#BBBBBB", lw=0.4, height=0.62)
    ax.plot([lo, hi], [i, i], color="black", lw=0.8, zorder=4)
    for lo_, hi_ in ((lo, lo), (hi, hi)): ax.plot([lo_, hi_], [i - 0.14, i + 0.14], color="black", lw=0.8, zorder=4)
    rec(panel="c_left", source=s, metric="hit", estimate=h, ci_lo=lo, ci_hi=hi)
    rec(panel="c_left", source=s, metric="late", estimate=l)
    rec(panel="c_left", source=s, metric="miss", estimate=s3.loc[(s, "miss"), "estimate"])
ax.axvline(CHANCE, color="black", ls=(0, (2, 1.5)), lw=0.7, zorder=5)
rec(panel="c_left", metric="chance_share_alarm_days", estimate=CHANCE, note=f"clipped bucket {base['bucket_clipped']}")
ax.set_ylim(len(CS) - 0.4, -0.6); ax.set_xlim(0, 1); ax.set_yticks(range(len(CS))); ax.set_yticklabels([LAB[s] for s in CS])
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.tick_params(axis="y", length=0); ax.set_xlabel("Share of 47 Irrigations"); ax.set_title("Alarm Before Irrigation", pad=8, fontweight="bold")
ax = ax_mm(XS[1], TOPC - HC, PW, HC)
for i, s in enumerate(CS[1:], start=1):
    for sc, mfc, dy in (("rainfed", "white", -0.16), ("irrigated", COL[s], 0.16)):
        r = k3.loc[(sc, s)]
        ax.plot([r.ci_lo, r.ci_hi], [i + dy] * 2, color=COL[s], lw=0.9)
        ax.plot(r.estimate, i + dy, "o", ms=3.6, mfc=mfc, mec=COL[s], mew=0.9, zorder=3)
        rec(panel="c_right", source=s, scope=sc, metric="kappa", estimate=r.estimate, ci_lo=r.ci_lo, ci_hi=r.ci_hi)
ax.axvline(0, color="black", lw=0.6)
ax.set_ylim(len(CS) - 0.4, -0.6); ax.set_xlim(-0.15, 0.8); ax.set_yticks(range(len(CS))); ax.set_yticklabels([])
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8"])
ax.tick_params(axis="y", length=0); ax.set_xlabel("Kappa vs Probe Dry Days"); ax.set_title("Dry Days Through the Season", pad=8, fontweight="bold")
BG.text(0.2, TOPC + 9.0, "(c)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ legend (LRN-004/007)
fig.canvas.draw(); R_ = fig.canvas.get_renderer()
def tw(t):
    x = BG.text(0, 0, t); w = x.get_window_extent(R_).width / fig.dpi * 25.4; x.remove(); return w
lowest = min(a.get_tightbbox(R_).y0 for a in fig.axes if a is not BG) / fig.dpi * 25.4
yL = lowest - 8.5 - 2.0
ROW = [[("sw", c, t) for c, t in (("probe", "Probe"), ("dry", "Dryland Probe"), ("SMAP_L4", "SMAP L4"), ("ERA5_Land", "ERA5-Land"),
                                    ("GLDAS_Noah", "GLDAS-Noah"), ("water_balance_rain_ETo", "Water Balance"))],
       [("irr", None, "Irrigation"), ("zone", None, "Alarm Zone"), ("bar", 1.0, "Hit"), ("bar", 0.35, "Late"), ("bar", 0.0, "Miss"),
        ("chance", None, "Chance"), ("k", "white", "Rainfed"), ("k", "#6A6A6A", "Irrigated")],
       [("mk", "AquaSpy", "AquaSpy"), ("mk", "Water Schedule", "Water Schedule")]]
for r, row in enumerate(ROW):
    wsum = sum(5 + 1.6 + tw(t) for _, _, t in row) + 6.0 * (len(row) - 1); x = (W_ - wsum) / 2; y = yL - r * 6.0
    for k, c, t in row:
        if k == "sw": BG.add_patch(Rectangle((x, y - 1.2), 5, 2.4, fc=COL[c], ec="none"))
        elif k == "irr": BG.plot([x + 2.5, x + 2.5], [y - 1.8, y + 1.8], color=WATER, lw=0.8)
        elif k == "zone": BG.add_patch(Rectangle((x, y - 1.8), 5, 3.6, fc=ZONE, ec="none"))
        elif k == "bar":
            if c > 0: BG.add_patch(Rectangle((x, y - 1.2), 5, 2.4, fc="#6A6A6A", alpha=c, ec="none"))
            else: BG.add_patch(Rectangle((x, y - 1.2), 5, 2.4, fc="white", ec="#BBBBBB", lw=0.4))
        elif k == "chance": BG.plot([x + 2.5, x + 2.5], [y - 1.8, y + 1.8], color="black", ls=(0, (2, 1.5)), lw=0.7)
        elif k == "k": BG.plot([x, x + 5], [y, y], color="#6A6A6A", lw=0.9); BG.plot(x + 2.5, y, "o", ms=3.6, mfc=c, mec="#6A6A6A", mew=0.9)
        elif k == "mk": BG.plot(x + 2.5, y, MK[c], ms=3.6, mfc="white", mec="black", mew=0.7)
        BG.text(x + 6.6, y, t, ha="left", va="center"); x += 5 + 1.6 + tw(t) + 6.0
    rec(panel="legend", metric="row_extent_mm", ci_lo=round((W_ - wsum) / 2, 1), ci_hi=round((W_ + wsum) / 2, 1))
rec(panel="legend", metric="lowest_text_to_first_row_mm", estimate=round(lowest - (yL + 2.0), 1), note=f"bottom row y = {yL - 12:.1f} mm")

pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME, "| bottom legend row y =", round(yL - 12, 1), "mm |", [r for r in REC if r.get("panel") == "legend"])
