"""Fig. S2 - The 2025 Dryland 10 cm sensor (Supplement S3). Daily probe water content at 10 and 20 cm on the Dryland plot in 2024
and 2025, with Kensington rain. Reads stored files only: box4_step0_v3/probe_daily_all_depths.csv (M01 = 10 cm, M02 = 20 cm,
already converted to m3 m-3, UTC days) and master v3 (rain, UTC days)."""
import numpy as np, pandas as pd
from common_s import *
P = pd.read_csv(INP / "probe_daily_all_depths.csv", parse_dates=["date_utc"])
M = pd.read_csv(INP / "AquaFuse_Master_Matched_v3_2023-2025.csv", parse_dates=["date_utc"])
rain = M.drop_duplicates("date_utc").set_index("date_utc").kensington_rain_utc_day_mm
fig = hs.figure_mm(190, 78); REC = []
for k, y in enumerate((2024, 2025)):
    ax = fig.add_axes(hs.rect_mm(fig, 16 + k * 92, 22, 74, 44))
    d = P[(P["plot"] == "Dryland") & (P.year == y)].sort_values("date_utc")
    ax.plot(d.date_utc, d.M01, color="black", lw=1.0, label="10 cm")
    ax.plot(d.date_utc, d.M02, color=GREY, lw=1.0, ls=(0, (4, 2)), label="20 cm")
    r = rain[(rain.index >= d.date_utc.min()) & (rain.index <= d.date_utc.max())]
    axr = ax.twinx(); axr.bar(r.index, r.values, width=0.9, color=WATER, alpha=0.55, lw=0, zorder=0)
    axr.set_ylim(80, 0); axr.set_yticks([0, 20, 40]); axr.spines["top"].set_visible(False)
    if k == 1: axr.set_ylabel("Rain (mm)")
    ax.set_ylim(0.165, 0.215); ax.set_yticks([0.17, 0.18, 0.19, 0.20, 0.21])
    if k == 0: ax.set_ylabel(r"Water Content (m$^\mathregular{3}$ m$^{\mathregular{-3}}$)")
    ms = pd.date_range(f"{y}-06-01", f"{y}-10-01", freq="MS"); ax.set_xticks(ms); ax.set_xticklabels([m.strftime("%b") for m in ms])
    ax.set_xlim(pd.Timestamp(f"{y}-06-01"), pd.Timestamp(f"{y}-10-15"))
    hs.panel_title(ax, "ab"[k], f"Dryland {y}")
    for _, q in d.iterrows(): REC.append(dict(panel="ab"[k], date=q.date_utc.date(), vwc_10cm=q.M01, vwc_20cm=q.M02, rain_mm=float(rain.get(q.date_utc, np.nan))))
h, l = ax.get_legend_handles_labels()
from matplotlib.patches import Patch
fig.legend(h + [Patch(color=WATER, alpha=0.55)], l + ["Rain"], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=1.8)
save(fig, "FigS2_dryland_2025_v1", pd.DataFrame(REC))
