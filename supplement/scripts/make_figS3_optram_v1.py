"""Fig. S3 - OPTRAM trapezoid (Supplement S8). Stored outputs of 5_field_imagery/rq3_optram_v1/rq3_03_optram_edges.py:
optram_bins_v1.csv (1st, 50th and 99th STR percentiles of 4.0 million clear 20 m Sentinel-2 pixels per 0.01 NDVI bin, 6 x 6 km
window, 50 clear dates) and optram_edges_v1.json (linear and exponential dry and wet edges). Plot values on the in-season
Sentinel-2 days from rq3_table/rq3_s2_plot_day_v1.csv. No probe data are used anywhere in the trapezoid."""
import json, numpy as np, pandas as pd
from common_s import *
B = pd.read_csv(INP / "optram_bins_v1.csv"); E = json.load(open(INP / "optram_edges_v1.json"))
S = pd.read_csv(INP / "rq3_s2_plot_day_v1.csv")
fig = hs.figure_mm(140, 104); REC = []
ax = fig.add_axes(hs.rect_mm(fig, 18, 26, 112, 70))
ax.plot(B.ndvi, B.str_p99, "o", ms=2.6, mfc="white", mec="#555555", mew=0.6)
ax.plot(B.ndvi, B.str_p01, "o", ms=2.6, mfc="#555555", mec="#555555", mew=0.6)
ax.plot(B.ndvi, B.str_median, color="#BDBDBD", lw=0.9)
x = np.linspace(0.1, 0.85, 200)
ax.plot(x, E["wet_exp"]["i"] * np.exp(E["wet_exp"]["s"] * x), color=WATER, lw=1.2)
ax.plot(x, E["dry_exp"]["i"] * np.exp(E["dry_exp"]["s"] * x), color="#D55E00", lw=1.2)
ax.plot(x, E["wet_linear"]["i"] + E["wet_linear"]["s"] * x, color=WATER, lw=0.9, ls=(0, (4, 2)))
ax.plot(x, E["dry_linear"]["i"] + E["dry_linear"]["s"] * x, color="#D55E00", lw=0.9, ls=(0, (4, 2)))
for p in PLOTS:
    d = S[S.treatment == p]
    ax.plot(d.s2_ndvi, d.s2_str, MK[p], ms=3.6, mfc="black", mec="white", mew=0.4, ls="none", zorder=4)
    for _, r in d.iterrows(): REC.append(dict(kind="plot", plot=p, date=r.date_utc, ndvi=r.s2_ndvi, str=r.s2_str))
for _, r in B.iterrows(): REC.append(dict(kind="bin", ndvi=r.ndvi, n=r.n, str_p01=r.str_p01, str_p50=r.str_median, str_p99=r.str_p99))
ax.set_xlim(0.1, 0.85); ax.set_ylim(0, 10); ax.set_xlabel("NDVI"); ax.set_ylabel("STR")
from matplotlib.lines import Line2D
H = [Line2D([], [], marker="o", ls="none", mfc="white", mec="#555555", ms=3), Line2D([], [], marker="o", ls="none", mfc="#555555", mec="#555555", ms=3),
     Line2D([], [], color="#BDBDBD"), Line2D([], [], color=WATER), Line2D([], [], color="#D55E00"), Line2D([], [], color="black", ls=(0, (4, 2))),
     Line2D([], [], marker="o", ls="none", mfc="black", mec="white", ms=3.6), Line2D([], [], marker="^", ls="none", mfc="black", mec="white", ms=3.6),
     Line2D([], [], marker="s", ls="none", mfc="black", mec="white", ms=3.6)]
L = ["99th Percentile", "1st Percentile", "Median", "Wet Edge", "Dry Edge", "Linear Edges", "Dryland", "Water Schedule", "AquaSpy"]
fig.legend(H, L, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.0)
save(fig, "FigS3_optram_trapezoid_v1", pd.DataFrame(REC))
