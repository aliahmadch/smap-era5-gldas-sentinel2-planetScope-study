"""Fig. S1 - Logger clock check (Supplement S1). Reads only stored outputs of 3_product_agreement/scripts/box4_00_prepare.py:
clock_check_harmonics.csv (extrapolated time of the surface temperature maximum minus solar noon, under a UTC and an ADT reading
of the file clock) and clock_check_irrigation_onset.csv (hour of the first 10 cm step after each logged irrigation, file clock)."""
import numpy as np, pandas as pd
from common_s import *
H = pd.read_csv(INP / "clock_check_harmonics.csv")
O = pd.read_csv(INP / "clock_check_irrigation_onset.csv")
fig = hs.figure_mm(190, 98); REC = []
ax = fig.add_axes(hs.rect_mm(fig, 40, 24, 62, 56))
rows = [(p, y) for p in PLOTS for y in (2023, 2024, 2025)]
for i, (p, y) in enumerate(rows):
    r = H[(H["plot"] == p) & (H.year == y)].iloc[0]
    u, a = r.surface_max_minus_solar_noon_if_UTC, r.surface_max_minus_solar_noon_if_ADT
    ax.plot([u, a], [i, i], color="#CFCFCF", lw=0.8, zorder=1)
    ax.plot(u, i, MK[p], ms=4.2, mfc="black", mec="black", zorder=3)
    ax.plot(a, i, MK[p], ms=4.2, mfc="white", mec="black", mew=0.8, zorder=3)
    REC += [dict(panel="a", plot=p, year=y, clock="UTC", hours_after_solar_noon=round(u, 3)),
            dict(panel="a", plot=p, year=y, clock="ADT", hours_after_solar_noon=round(a, 3))]
ax.axvline(0, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=0)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{p} {y}" for p, y in rows]); ax.invert_yaxis()
ax.tick_params(axis="y", length=0); ax.set_xlim(-1, 7); ax.set_xticks(range(-1, 8))
ax.set_xlabel("Surface Maximum After Solar Noon (h)"); clean(ax, ("bottom",))
hs.panel_title(ax, "a", "Soil-Temperature Timing", pad=44)
ax.plot([], [], "o", mfc="black", mec="black", ms=4.2, label="File Clock as UTC")
ax.plot([], [], "o", mfc="white", mec="black", ms=4.2, label="File Clock as ADT")
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), handlelength=1.0)
ax2 = fig.add_axes(hs.rect_mm(fig, 122, 24, 64, 56))
for k, p in enumerate(["Water Schedule", "AquaSpy"]):
    d = O[O["plot"] == p]
    jit = [(-0.2, 0.0, 0.2)[j % 3] for j in range(len(d))]
    ax2.plot(d.onset_hour, k + np.array(jit), MK[p], ms=3.8, mfc="white", mec="black", mew=0.7, ls="none")
    for _, r in d.iterrows(): REC.append(dict(panel="b", plot=p, date=r.date, onset_hour_file_clock=r.onset_hour, day_offset=r.onset_day_offset))
ax2.set_ylim(1.6, -0.6); ax2.set_yticks([0, 1]); ax2.set_yticklabels(["Water Schedule", "AquaSpy"]); ax2.tick_params(axis="y", length=0)
ax2.set_xlim(0, 24); ax2.set_xticks([0, 6, 12, 18, 24]); ax2.set_xlabel("Onset Hour, File Clock (h)")
sec = ax2.secondary_xaxis("top", functions=(lambda x: x - 3, lambda x: x + 3))
sec.set_xticks([-3, 3, 9, 15, 21]); sec.set_xticklabels(["21", "3", "9", "15", "21"]); sec.set_xlabel("Local Time (ADT) if File Clock Is UTC (h)", labelpad=4)
clean(ax2, ("bottom",)); hs.panel_title(ax2, "b", "Irrigation Onset at 10 cm", pad=44)
save(fig, "FigS1_clock_check_v1", pd.DataFrame(REC))
