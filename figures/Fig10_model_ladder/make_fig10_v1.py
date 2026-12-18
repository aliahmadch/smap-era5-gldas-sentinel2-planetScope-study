"""AquaFuse Fig. 10 - RQ3 model ladder (v1, 14 Dec 2026). Concept 'the information staircase' with the
recommended options: irrigation block shown with the random-forest pair (the ridge run with
irrigation is unstable, R 0.73 -> 0.13, named in the caption); per-season panel left to Fig. 11; R only; Fig. 13 kept apart.
(a) held-out R (leave-one-year-out, 95 % date-cluster bootstrap CI) per configuration in blocks that share rows, model and
    validation, with the input-inclusion matrix underneath; step lines M0 -> M1 -> M2 in the first block only.
(b) paired gain in R from adding PlanetScope (stored DIFF rows M2 - M1) by depth x model x validation.
Every value is a stored row of 5_field_imagery/rq3_models_v1/rq3_model_scores_v1.csv (copy in inputs/).
Outputs: Fig10_model_ladder_v1.png (600 dpi), _plotted_values.csv, _caption.txt.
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
BRAIN = HERE.parents[2] / "Research Brain" / "templates" if len(HERE.parents) > 2 else HERE
for f in list((INP / "fonts").glob("*.ttf")) + (list((BRAIN / "fonts").glob("*.ttf")) if (BRAIN / "fonts").exists() else []):
    matplotlib.font_manager.fontManager.addfont(str(f))
import house_style as hs
hs.standard()
NAME = "Fig10_model_ladder_v1"
PS, S2C, WATER, DARK, BLOCK = "#009E73", "#6E6E6E", "#0072B2", "#4D4D4D", "#F4F4F4"
REC = []
def rec(**kv): REC.append(kv)
S = pd.read_csv(INP / "rq3_model_scores_v1.csv")
assert len(S) == 88
def get(t, m, cv, sub, f):
    r = S[(S.target == t) & (S.model == m) & (S.cv == cv) & (S.subset == sub) & (S.features == f)]
    assert len(r) == 1, (t, m, cv, sub, f); return r.iloc[0]

# ------------------------------------------------------------------ design of (a)
BLOCKS = [("All Image Days", "main", "ridge", [("M0_seasonality", "M0"), ("M1_products", "M1"),
                                                ("M2_products+PS", "M2"), ("M2_PS_only", "PlanetScope\nOnly")]),
          ("Sentinel-2 Days", "S2_days", "ridge", [("M1_products", "M1"), ("M2_products+PS", "M2"), ("M3_products+PS+S2", "M3")]),
          ("2024-2025 (RF)", "irrigation_2024_25", "rf", [("M2_products+PS", "M2"), ("M2_products+PS+irrigation", "M2 +\nIrrigation")])]
INPUTS = ["Season Day", "Products", "Rain and ETo", "PlanetScope", "Sentinel-2 SWIR", "Irrigation Log"]
USE = {"M0_seasonality": [0], "M1_products": [0, 1, 2], "M2_products+PS": [0, 1, 2, 3], "M2_PS_only": [0, 3],
       "M3_products+PS+S2": [0, 1, 2, 3, 4], "M2_products+PS+irrigation": [0, 1, 2, 3, 5]}
ON = {3: PS, 4: S2C, 5: WATER}
COLS, x, SPANS = [], 0.0, []
for lab, sub, m, cols in BLOCKS:
    x0 = x
    for f, tick in cols: COLS.append((x, sub, m, f, tick)); x += 1.0
    SPANS.append((x0 - 0.5, x - 0.5, lab, sub, m)); x += 0.7
# integrity: inside a block every column uses the same rows (n) and dates per depth
for b0, b1, lab, sub, m in SPANS:
    for t in ("profile", "shallow"):
        rows = [get(t, mm, "LOYO", s, f) for (xx, s, mm, f, _) in COLS if s == sub]
        assert len({(r.n, r.n_dates) for r in rows}) == 1, (lab, t)
        rec(panel="a", item="block_rows", block=lab, target=t, value=int(rows[0].n), value2=rows[0].n_dates)

W_, H_ = 190, 176
fig = plt.figure(figsize=(W_ / 25.4, H_ / 25.4))
BG = fig.add_axes([0, 0, 1, 1]); BG.set_xlim(0, W_); BG.set_ylim(0, H_); BG.axis("off")
def ax_mm(x, y, w, h): return fig.add_axes([x / W_, y / H_, w / W_, h / H_])
X0, WA = 36, 150
XL = (-0.85, COLS[-1][0] + 0.75)
ax = ax_mm(X0, H_ - 66, WA, 61)
for b0, b1, lab, sub, m in SPANS:
    ax.axvspan(b0, b1, color=BLOCK, zorder=0, lw=0); ax.text((b0 + b1) / 2, 0.985, lab, ha="center", va="top", fontweight="bold")
ax.axhline(0, color="#8C8C8C", lw=0.5, zorder=0.5)
for t, mfc, dx in (("profile", "black", -0.13), ("shallow", "white", 0.13)):
    pts = {}
    for (xc, sub, m, f, tick) in COLS:
        r = get(t, m, "LOYO", sub, f); xx = xc + dx
        ax.plot([xx, xx], [r.R_lo, r.R_hi], color="black", lw=0.8, zorder=2)
        ax.plot(xx, r.R, "o", ms=4.6, mfc=mfc, mec="black", mew=0.8, zorder=3)
        low = dx > 0 and sub == "main" and f in ("M0_seasonality", "M1_products")      # keep labels clear of the step line
        ax.text(xx + (0.09 if dx > 0 else -0.09), r.R - (0.035 if low else 0), f"{r.R:.2f}".replace("-", "−"),
                ha="left" if dx > 0 else "right", va="top" if low else "center")
        rec(panel="a", item="R_LOYO", block=sub, model=m, target=t, features=f, value=r.R, value2=r.R_lo, note=f"hi={r.R_hi}")
        if sub == "main": pts[f] = (xx, r.R)
    (x0, y0), (x1, y1), (x2, y2) = pts["M0_seasonality"], pts["M1_products"], pts["M2_products+PS"]
    ax.plot([x0, x1, x1], [y0, y0, y1], color=DARK, lw=1.2, zorder=1)
    ax.plot([x1, x2, x2], [y1, y1, y2], color=PS, lw=1.4, zorder=1)
ax.set_xlim(*XL); ax.set_ylim(-0.45, 1.0); ax.set_xticks([])
ax.set_yticks(np.arange(-0.4, 1.01, 0.2)); ax.set_yticklabels([f"{v:.1f}".replace("-", "−") for v in np.arange(-0.4, 1.01, 0.2)])
ax.set_ylabel("Held-Out R"); [ax.spines[s].set_visible(False) for s in ("top", "right", "bottom")]
BG.text(1.5, H_ - 2, "(a)", ha="left", va="top", fontweight="bold")
am = ax_mm(X0, H_ - 66 - 33, WA, 29)
for b0, b1, *_ in SPANS: am.axvspan(b0, b1, color=BLOCK, zorder=0, lw=0)
for i in range(len(INPUTS)): am.axhline(i, color="#E6E6E6", lw=0.6, zorder=0.5)
for (xc, sub, m, f, tick) in COLS:
    u = USE[f]
    for i in range(len(INPUTS)):
        am.plot(xc, i, "o", ms=4.2, color=ON.get(i, "black") if i in u else "#D9D9D9", zorder=2)
    am.plot([xc, xc], [min(u), max(u)], color="black", lw=0.8, zorder=1)
    rec(panel="a", item="inputs", block=sub, features=f, note="+".join(INPUTS[i] for i in u))
am.set_xlim(*XL); am.set_ylim(len(INPUTS) - 0.5, -0.5)
am.set_yticks(range(len(INPUTS))); am.set_yticklabels(INPUTS)
am.set_xticks([c[0] for c in COLS]); am.set_xticklabels([c[4] for c in COLS])
am.tick_params(length=0); [am.spines[s].set_visible(False) for s in am.spines]

# ------------------------------------------------------------------ (b) robustness of the PlanetScope step
ab = ax_mm(50, 22, 106, 42)
ROWS = [(t, m, cv) for t in ("profile", "shallow") for m in ("ridge", "rf") for cv in ("LOYO", "LOPO")]
yy = []
for i, (t, m, cv) in enumerate(ROWS):
    y = i + (0.6 if t == "shallow" else 0); yy.append(y)
    r = get(t, m, cv, "main", "DIFF R: M2_products+PS - M1_products")
    ab.plot([r.R_lo, r.R_hi], [y, y], color=PS, lw=1.1)
    ab.plot(r.R, y, "o", ms=4.6, mfc=PS if t == "profile" else "white", mec=PS, mew=0.9, zorder=3)
    ab.text(1.02, y, f"{r.R:+.2f} [{r.R_lo:.2f}, {r.R_hi:.2f}]".replace("-", "−"), ha="left", va="center", transform=ab.get_yaxis_transform())
    rec(panel="b", item="dR_M2_minus_M1", target=t, model=m, cv=cv, value=r.R, value2=r.R_lo, note=f"hi={r.R_hi}")
ab.axvline(0, color="black", lw=0.6)
ab.set_yticks(yy); ab.set_yticklabels([f"{'Root Zone' if t == 'profile' else '10 cm'}, {'RF' if m == 'rf' else 'Ridge'}, {cv}" for t, m, cv in ROWS])
ab.set_ylim(max(yy) + 0.55, -0.55); ab.set_xlim(-0.1, 0.53); ab.set_xticks(np.arange(-0.1, 0.51, 0.1))
ab.set_xticklabels([f"{v:+.1f}".replace("+0.0", "0").replace("-", "−") for v in np.arange(-0.1, 0.51, 0.1)])
ab.set_xlabel("Gain in R (M2 − M1)"); ab.tick_params(axis="y", length=0)
[ab.spines[s].set_visible(False) for s in ("top", "right", "left")]
BG.text(1.5, 76, "(b)", ha="left", va="top", fontweight="bold")

# ------------------------------------------------------------------ legend (LRN-004/007), one centred row
RR = fig.canvas.get_renderer()
def tw(t):
    x = BG.text(0, 0, t); w = x.get_window_extent(RR).width / fig.dpi * 25.4; x.remove(); return w
lowest = min(a.get_tightbbox(RR).y0 for a in fig.axes if a is not BG) / fig.dpi * 25.4
yL = lowest - 5.0
ROW = [("mk", "black", "Root Zone"), ("mk", "white", "10 cm"), ("ci", None, "95 % CI"),
       ("ln", DARK, "Products Step"), ("ln", PS, "PlanetScope Step")]
wsum = sum(5 + 1.6 + tw(t) for _, _, t in ROW) + 5.0 * (len(ROW) - 1); x = (W_ - wsum) / 2
for k, c, t in ROW:
    if k == "mk": BG.plot(x + 2.5, yL, "o", ms=4.0, mfc=c, mec="black", mew=0.8)
    elif k == "ci": BG.plot([x + 2.5, x + 2.5], [yL - 1.4, yL + 1.4], color="black", lw=0.8)
    elif k == "ln": BG.plot([x, x + 5], [yL, yL], color=c, lw=1.3)
    elif k == "dot": BG.plot(x + 2.5, yL, "o", ms=4.0, color=c)
    BG.text(x + 6.6, yL, t, ha="left", va="center"); x += 5 + 1.6 + tw(t) + 5.0
rec(panel="legend", item="row_extent_mm", value=round((W_ - wsum) / 2, 1), value2=round((W_ + wsum) / 2, 1), note=f"y = {yL:.1f} mm")

pd.DataFrame(REC).to_csv(HERE / f"{NAME}_plotted_values.csv", index=False)
fig.savefig(HERE / f"{NAME}.png", dpi=600)
if os.environ.get("AQF_CHECK_PDF"): fig.savefig(os.environ["AQF_CHECK_PDF"])   # check copy only, not a deliverable
print("saved", NAME, "| legend", REC[-1])
