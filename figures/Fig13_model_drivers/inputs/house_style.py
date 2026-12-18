"""House figure style (v1.0, 11 Dec 2026).

Paper-agnostic: palettes for
model groups / classes are passed in per paper (palette rules FIG-COL-001/002), not hard-coded.

Usage in any figure script:
    import sys, pathlib; sys.path.insert(0, "<Research Brain>/templates")
    import house_style as hs
    hs.standard()                                   # TNR, 10 pt everything, bold Title Case, spacing
    fig = hs.figure_mm(190, 120)                    # draw at print size (90 / 140 / 190 mm)
    ax = fig.add_axes(hs.rect_mm(fig, left=14, bottom=12, width=80, height=60))
    hs.panel_title(ax, "a", "Macro F1 in the Target Region")
    hs.save(fig, "out", "Fig4_example_v1", plotted=df)   # pdf + png + tif (600 dpi) + plotted-values csv

Rules encoded: FIG-TXT-001..003, FIG-TXT-005, FIG-LAY-004/005, FIG-WF-003.
"""
from pathlib import Path
import re
import matplotlib as mpl
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
for f in (HERE / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))

MM = 1 / 25.4
WIDTH_MM = {"single": 90, "onehalf": 140, "double": 190}       # RSE / Elsevier print widths
TEXT_PT = 10.0                                                 # one size for all text
LEGEND_PT = 10.0
GAP_MM = 8.0                                                   # minimum clear space between panels
AXIS_TITLE_GAP_MM = 2.6                                        # balanced x / y axis-title gap
OKABE_ITO = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
SITE_RED = "#E0303F"                                           # study sites on maps, with white halo

BASE_RC = {
    "font.family": "Times New Roman", "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "savefig.dpi": 600, "figure.dpi": 150, "pdf.fonttype": 42, "ps.fonttype": 42,
    "legend.frameon": False, "lines.linewidth": 1.0, "axes.unicode_minus": True,
}


def standard(text_pt=TEXT_PT, legend_pt=LEGEND_PT):
    """Apply the house standard: one text size everywhere, bold axis titles, Title Case for bold text."""
    mpl.rcParams.update(BASE_RC)
    mpl.rcParams.update({
        "font.size": text_pt, "axes.titlesize": text_pt, "axes.labelsize": text_pt,
        "xtick.labelsize": text_pt, "ytick.labelsize": text_pt, "legend.fontsize": legend_pt,
        "legend.title_fontsize": legend_pt, "figure.titlesize": text_pt,
        "legend.handletextpad": 0.5, "legend.columnspacing": 1.6, "legend.borderaxespad": 0.6,
        "legend.labelspacing": 0.6, "axes.labelweight": "bold", "axes.titlepad": 8,
        "axes.labelpad": AXIS_TITLE_GAP_MM / 25.4 * 72,       # same gap (pt) for x and y titles
    })
    _patch_bold_title_case()
    return text_pt, legend_pt


_SMALL = {"a", "an", "and", "as", "at", "but", "by", "for", "in", "nor", "of", "on", "or", "per", "the", "to",
          "vs", "vs.", "via", "with", "from"}
_UNITS = {"n", "m", "cm", "km", "mm", "ha", "px", "pp", "pt", "x"}


def title_case(s):
    """'AAFC field-survey points' -> 'AAFC Field-survey Points'. Words holding a capital or digit are kept;
    small words lower case except at a line start; units and panel letters unchanged."""
    out = []
    for line in str(s).split("\n"):
        words, first = line.split(" "), True
        for i, w in enumerate(words):
            core = w.lstrip("(\"'[")
            if w.startswith("("):
                first = True
            if re.fullmatch(r"\([a-zA-Z0-9,\-]{1,7}\)[,.:]?", w):
                new = w
            elif core.rstrip(",.:;)") in _UNITS:
                new = w
            elif not core or any(ch.isupper() or ch.isdigit() for ch in core) or core.startswith("$"):
                new = w
            elif core.lower() in _SMALL and not first:
                new = w
            else:
                k = len(w) - len(core)
                new = w[:k] + core[0].upper() + core[1:]
            words[i] = new
            if core and not core.startswith("("):
                first = False
        out.append(" ".join(words))
    return "\n".join(out)


def _is_bold(kw):
    fw = kw.get("fontweight", kw.get("weight"))
    return fw in ("bold", "heavy", "black", "semibold") or (isinstance(fw, (int, float)) and fw >= 600)


def _patch_bold_title_case():
    import matplotlib.axes
    import matplotlib.figure
    A, F = matplotlib.axes.Axes, matplotlib.figure.Figure
    if getattr(A, "_hs_patched", False):
        return
    st, at, ft, sx, sy = A.set_title, A.text, F.text, A.set_xlabel, A.set_ylabel

    def bold_lbl(k):
        return _is_bold(k) or str(mpl.rcParams.get("axes.labelweight")) == "bold"
    A.set_title = lambda self, label, *a, **k: st(self, title_case(label) if (_is_bold(k) or str(mpl.rcParams.get("axes.titleweight")) == "bold") else label, *a, **k)
    A.text = lambda self, x, y, s, *a, **k: at(self, x, y, title_case(s) if _is_bold(k) else s, *a, **k)
    F.text = lambda self, x, y, s, *a, **k: ft(self, x, y, title_case(s) if _is_bold(k) else s, *a, **k)
    A.set_xlabel = lambda self, label, *a, **k: sx(self, title_case(label) if bold_lbl(k) else label, *a, **k)
    A.set_ylabel = lambda self, label, *a, **k: sy(self, title_case(label) if bold_lbl(k) else label, *a, **k)
    A._hs_patched = True


def figure_mm(width_mm, height_mm):
    """A figure at final print size. Width must not exceed 190 mm (FIG-LAY-004)."""
    import matplotlib.pyplot as plt
    if width_mm > 190.5:
        raise ValueError(f"figure width {width_mm} mm > 190 mm (RSE double column)")
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def rect_mm(fig, left, bottom, width, height):
    """Axes rectangle in millimetres from the lower-left corner, so spacing notes map 1:1 ('+2 mm under legend')."""
    W, H = fig.get_size_inches() / MM
    return [left / W, bottom / H, width / W, height / H]


def panel_title(ax, letter, text, pad=8, **kw):
    """Top-left, bold, Title Case, one line, a fact not a question (FIG-TXT-005)."""
    if text.strip().endswith("?"):
        raise ValueError("panel titles state facts, not questions (FIG-TXT-005)")
    return ax.set_title(f"({letter}) {text}", loc="left", fontsize=TEXT_PT, fontweight="bold", pad=pad, **kw)


def shared_labels(fig, axes, xlabel=None, ylabel=None, gap_mm=AXIS_TITLE_GAP_MM):
    """One x title centred under the bottom row and one y title at the left-middle (FIG-TXT-006)."""
    fig.canvas.draw()
    W, H = fig.get_size_inches() / MM
    boxes = [a.get_position() for a in axes]
    x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
    y0, y1 = min(b.y0 for b in boxes), max(b.y1 for b in boxes)
    if xlabel:
        fig.text((x0 + x1) / 2, y0 - (gap_mm + 4.5) / H, xlabel, ha="center", va="top", fontweight="bold")
    if ylabel:
        fig.text(x0 - (gap_mm + 7.5) / W, (y0 + y1) / 2, ylabel, ha="right", va="center", rotation=90,
                 fontweight="bold")


def save(fig, outdir, stem, plotted=None, tif=True):
    """PDF (vector, TrueType) + PNG + TIF at 600 dpi + plotted-values CSV (FIG-WF-003, FIG-LAY-005)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.02)
    if tif:
        fig.savefig(outdir / f"{stem}.tif", dpi=600, bbox_inches="tight", pad_inches=0.02,
                    pil_kwargs={"compression": "tiff_lzw"})
    if plotted is not None:
        plotted.to_csv(outdir / f"{stem}_plotted_values.csv", index=False)
    return outdir / f"{stem}.pdf"
