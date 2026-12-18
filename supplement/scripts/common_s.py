"""Shared settings for the AquaFuse Supplement figures (18 Dec 2026). House style of the Research Brain template;
product colours and plot markers as in the main figures (Figs. 4, 5, 9). PNG at 600 dpi plus a plotted-values CSV; no PDF."""
from pathlib import Path
import sys
import matplotlib; matplotlib.use("Agg")
HERE = Path(__file__).resolve().parent
INP = HERE.parent / "inputs"
OUT = HERE.parent / "figs"
sys.path.insert(0, str(INP))
import house_style as hs
from matplotlib import font_manager
for f in (INP / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
hs.standard()
C = dict(SMAP_L4="#56B4E9", ERA5_Land="#E69F00", GLDAS_Noah="#CC79A7")
PNAME = dict(SMAP_L4="SMAP L4", ERA5_Land="ERA5-Land", GLDAS_Noah="GLDAS-Noah")
WATER = "#0072B2"; GREY = "#8C8C8C"
MK = {"Dryland": "o", "AquaSpy": "s", "Water Schedule": "^"}
PLOTS = ["Dryland", "Water Schedule", "AquaSpy"]
def save(fig, stem, plotted):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plotted.to_csv(OUT / f"{stem}_plotted_values.csv", index=False)
    print("saved", stem)
def clean(ax, keep=("left", "bottom")):
    for sp in ("top", "right", "left", "bottom"):
        if sp not in keep: ax.spines[sp].set_visible(False)
