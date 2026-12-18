"""Map helpers for house-style map figures (v1.2).

Taken from the AquaFuse benchmark Fig. 1 v5 script (11 Dec 2026), which follows the P03 Fig. 1 anatomy
(examples/figures/README.md). Use with templates/house_style.py. Every label stays real text in the PDF:
the halo is a separate layer underneath, so `rie.py check` can read font, size and overlaps.
"""
import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle

_RECORD = []
UTM = "EPSG:32620"   # default: UTM 20N (PEI); set map_helpers.UTM for other regions
WATER = np.array([0.105, 0.150, 0.205])   # flat water tone used with Sentinel-2 SCL class 6


def rec(kind, name, **kw):
    """Record a drawn element (goes into the plotted-values CSV)."""
    _RECORD.append({"kind": kind, "name": name, **kw})


def pixels_inside(tif, geom, frac=0.5, sub=10):
    with rasterio.open(tif) as src:
        tr, shp = src.transform, src.shape
    fine = rasterio.Affine(tr.a / sub, tr.b, tr.c, tr.d, tr.e / sub, tr.f)
    m = rasterize([(geom, 1)], out_shape=(shp[0] * sub, shp[1] * sub), transform=fine, dtype="uint8")
    f = m.reshape(shp[0], sub, shp[1], sub).mean(axis=(1, 3))
    return int((f >= frac).sum()), int((f >= 0.999).sum())


def halo_text(ax, x, y, s, color="white", halo="black", lw=1.6, **kw):
    """Halo as a separate path layer underneath; the visible label stays real text (checkable in the PDF)."""
    kw.setdefault("clip_on", True)
    ax.text(x, y, s, color=halo, path_effects=[pe.Stroke(linewidth=lw, foreground=halo)], zorder=19.9, **kw)
    return ax.text(x, y, s, color=color, zorder=20, **kw)


def letter(ax, l):
    ax.text(0.022, 0.975, f"({l})", transform=ax.transAxes, ha="left", va="top", fontweight="bold", zorder=30,
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.25", fc="white", ec="none", alpha=0.95))


def north_arrow(ax, x, y, color="white", halo="black", size=0.075):
    ax.annotate("", xy=(x, y), xytext=(x, y - size), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color=halo, lw=2.6), zorder=24)
    ax.annotate("", xy=(x, y), xytext=(x, y - size), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=color, lw=1.4), zorder=25)
    halo_text(ax, x, y + 0.012, "N", color=color, halo=halo, transform=ax.transAxes, ha="center", va="bottom")


def scale_bar(ax, x0f, y0f, length, unit_div, unit, color="white", halo="black"):
    """0 / mid / end scale bar (length in map metres) at axes-fraction position."""
    xl, yl = ax.get_xlim(), ax.get_ylim()
    x0 = xl[0] + x0f * (xl[1] - xl[0]); y0 = yl[0] + y0f * (yl[1] - yl[0])
    h = 0.012 * (yl[1] - yl[0])
    ax.add_patch(Rectangle((x0, y0), length, h, fc="none", ec=halo, lw=2.2, zorder=22))
    ax.add_patch(Rectangle((x0, y0), length / 2, h, fc=color, ec=color, lw=0.6, zorder=23))
    ax.add_patch(Rectangle((x0 + length / 2, y0), length / 2, h, fc=halo, ec=color, lw=0.6, zorder=23))
    for frac in (0, 0.5, 1):
        v = length * frac / unit_div
        lab = f"{v:g}"
        halo_text(ax, x0 + length * frac, y0 + h + 0.012 * (yl[1] - yl[0]), lab, color=color, halo=halo, ha="center", va="bottom")
    halo_text(ax, x0 + length + 0.02 * (xl[1] - xl[0]), y0 + h / 2, unit, color=color, halo=halo, ha="left", va="center")
    rec("scale_bar", ax.get_label(), length_m=length, unit=unit)


def fmt_deg(v, hemi, nd):
    return f"{abs(v):.{nd}f}°{hemi}"


def graticule(ax, lons, lats, nd, left=True, bottom=True, crs=None):
    """Degree ticks on the bottom and left edges of a projected panel (meridian/parallel crossings computed exactly).
    Western hemisphere / 40-50 N search band as written; widen la/lo for other regions."""
    to_utm = Transformer.from_crs("EPSG:4326", crs or UTM, always_xy=True)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    xt, xlab, yt, ylab = [], [], [], []
    for lon in lons:
        la = np.linspace(40, 50, 4001)
        xs, ys = to_utm.transform(np.full_like(la, lon), la)
        x = np.interp(yl[0], ys, xs)
        if xl[0] < x < xl[1]:
            xt.append(x); xlab.append(fmt_deg(lon, "W", nd))
    for lat in lats:
        lo = np.linspace(-70, -58, 4001)
        xs, ys = to_utm.transform(lo, np.full_like(lo, lat))
        y = np.interp(xl[0], xs, ys)
        if yl[0] < y < yl[1]:
            yt.append(y); ylab.append(fmt_deg(lat, "N", nd))
    ax.set_xticks(xt); ax.set_xticklabels(xlab)
    ax.set_yticks(yt); ax.set_yticklabels(ylab, rotation=90, va="center")
    ax.tick_params(length=2.5, width=0.6, pad=2)
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6)


def rgb_from(arr, scl=None, gain=1 / 0.15, gamma=1 / 1.55, desat=0.12):
    a = np.moveaxis(arr.astype(float) / 10000.0, 0, -1)
    rgb = np.clip(a * gain, 0, 1) ** gamma
    grey = rgb.mean(axis=2, keepdims=True)
    rgb = (1 - desat) * rgb + desat * grey
    if scl is not None:
        water = (scl == 6) | (scl == 0)
        rgb[water] = WATER
    return rgb


def show_raster(ax, path, scl_path=None, **kw):
    with rasterio.open(path) as src:
        arr = src.read(); b = src.bounds
    scl = rasterio.open(scl_path).read(1) if scl_path else None
    ax.imshow(rgb_from(arr, scl, **kw), extent=(b.left, b.right, b.bottom, b.top), origin="upper", interpolation="bilinear",
              zorder=1)


