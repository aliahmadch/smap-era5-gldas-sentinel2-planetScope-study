"""Fig. S4 - Plot contrasts in product agreement (Supplement S9). Difference in pooled R (irrigated plot minus Dryland), all three
seasons, within-season anomalies and day-to-day changes, with 95 % paired block-bootstrap CIs. Reads the stored
box4_step2_v3/rq1_regime_R_difference.csv (rq1_02_regime_gap.py; main rows, 2025 Dryland 10 cm excluded)."""
import pandas as pd
from common_s import *
D = pd.read_csv(INP / "rq1_regime_R_difference.csv"); D = D[(D.year.astype(str) == "all") & (~D.includes_dryland2025_shallow)]
fig = hs.figure_mm(190, 110); REC = []
PRODS = ["SMAP_L4", "ERA5_Land", "GLDAS_Noah"]; OFF = {"AquaSpy": -0.14, "Water Schedule": 0.14}
for i, (tgt, tname) in enumerate([("profile", "Root Zone"), ("shallow", "10 cm")]):
    for j, (view, vname) in enumerate([("anomaly", "Anomalies"), ("change", "Day-to-Day Changes")]):
        ax = fig.add_axes(hs.rect_mm(fig, 30 + j * 82, 66 - i * 40, 70, 28))
        for k, p in enumerate(PRODS):
            for pl in ("AquaSpy", "Water Schedule"):
                r = D[(D["product"] == p) & (D.target == tgt) & (D.view == view) & (D.irrigated_plot == pl)].iloc[0]
                y = k + OFF[pl]
                ax.plot([r.ci_lo, r.ci_hi], [y, y], color=C[p], lw=1.2)
                ax.plot(r.dR, y, MK[pl], ms=4.2, mfc=C[p] if pl == "AquaSpy" else "white", mec=C[p], mew=1.0)
                REC.append(dict(depth=tgt, view=view, product=p, irrigated_plot=pl, R_irrigated=r.R_irrigated, R_dryland=r.R_dryland, dR=r.dR, ci_lo=r.ci_lo, ci_hi=r.ci_hi))
        ax.axvline(0, color=GREY, lw=0.6, ls=(0, (3, 2)))
        ax.set_xlim(-0.6, 0.3); ax.set_xticks([-0.6, -0.4, -0.2, 0, 0.2])
        ax.set_ylim(2.5, -0.5); ax.set_yticks(range(3)); ax.tick_params(axis="y", length=0)
        ax.set_yticklabels([PNAME[p] for p in PRODS] if j == 0 else []); clean(ax, ("bottom",))
        hs.panel_title(ax, "abcd"[i * 2 + j], f"{tname}, {vname}")
        if i == 1: ax.set_xlabel("R Irrigated Plot − R Dryland")
from matplotlib.lines import Line2D
H = [Line2D([], [], marker="s", ls="none", mfc="black", mec="black", ms=4.2), Line2D([], [], marker="^", ls="none", mfc="white", mec="black", ms=4.2)]
fig.legend(H, ["AquaSpy − Dryland", "Water Schedule − Dryland"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
save(fig, "FigS4_plot_contrasts_v1", pd.DataFrame(REC))
