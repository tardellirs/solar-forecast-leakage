"""Shared figure style (review/restructure-plan.md, Section 4). No figure defines colour, font or line width itself.

Font.  FONT = "lm": every string is typeset by pdflatex with Latin Modern (T1, lmodern, amsmath), the fonts of the
       paper. Matplotlib's `text.usetex` needs dvipng and cm-super (type1ec.sty), neither of which is installed
       here; the pgf backend gives the same result (LaTeX-typeset text, Type-1 Latin Modern embedded in the PDF)
       with pdflatex alone, so "lm" uses it. FONT = "stix" is the Times-like fallback without LaTeX.
Size.  Figures are made at the final print width (12.0 cm) and included with width=12cm; the point sizes below
       are therefore the sizes on paper. Axes are placed in centimetres (`axes_cm`), nothing is rescaled on saving.
Output. Vector PDF plus a 300 dpi PNG preview rendered FROM that PDF (pdftoppm), so the preview is the PDF.
"""
import shutil
import subprocess
from pathlib import Path

import matplotlib

FONT = "lm"  # "lm" | "stix"
matplotlib.use("pgf" if FONT == "lm" else "pdf")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

CM = 1 / 2.54
WIDTH = 12.0  # cm, full print width

# ---------------------------------------------------------------- type sizes (pt, on paper)
FS_LABEL, FS_TICK, FS_CELL, FS_PANEL = 8.0, 7.0, 6.5, 8.0
FS_MIN = 6.5

# ---------------------------------------------------------------- line widths (pt) and markers
LW_DATA, LW_MAIN, LW_CYCLE, LW_AXIS, LW_GRID, LW_ONE, LW_CI = 1.0, 1.4, 0.5, 0.5, 0.3, 0.6, 0.9
A_CYCLE = 0.35               # opacity of per-cycle lines
MS_CYCLE, A_POINT = 2.5, 0.7  # per-cycle point (diameter in pt), opacity
MS_AGG, MEW_AGG = 5.0, 0.5   # pooled ratio: diamond with a white edge

# ---------------------------------------------------------------- palette (Okabe-Ito), fixed assignment
INK = "#222222"
GRID = "#E0E0E0"
GREY = {"dark": "#666666", "mid": "#888888", "light": "#AAAAAA", "control": "#999999"}
SHADE, SHADE2 = "#EDEDED", "#F6F6F6"  # neutral spans (never a data colour)
REGIME = {"none": INK, "global": "#D55E00", "separate": "#E69F00",
          "causal_expand": "#0072B2", "causal_long": "#0072B2", "causal_fixed": "#56B4E9"}
REGIME_NAME = {"none": "no decomposition", "global": "global", "separate": "separate blocks",
               "causal_fixed": "causal, fixed window", "causal_expand": "causal, expanding window"}
MODEL = {"AR": INK, "ridge": INK, "LSTM": "#009E73", "DLinear": "#CC79A7",
         "ML": GREY["dark"], "persistence": GREY["mid"], "climatology": GREY["light"]}
MODEL_MARKER = {"AR": "o", "ridge": "o", "LSTM": "s", "DLinear": "^", "ML": "D"}
PALETTE_CATEGORICAL = ("#D55E00", "#E69F00", "#0072B2", "#56B4E9", "#009E73", "#CC79A7")
# single-hue blue sequence for the data overview (Fig. 1): blocks light to dark, pale test shading, dark series
BLOCK = {"train": "#C6DBEF", "val": "#6BAED6", "test": "#08519C"}
SHADE_TEST, SERIES_DARK = "#EAF2FA", "#08306B"


def diverging():
    """Vermilion - white - blue, for log(ratio); centred on 1, saturated at 1/4 and 4. Below 1 = vermilion."""
    cmap = LinearSegmentedColormap.from_list("ratio", ["#8F3F00", "#D55E00", "#F3B58C", "#FFFFFF",
                                                       "#8DBFE0", "#0072B2", "#004A75"], N=256)
    return cmap, LogNorm(0.25, 4.0)


# ---------------------------------------------------------------- rcParams
def apply():
    rc = {
        "font.size": FS_TICK, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_TICK,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_TICK,
        "axes.linewidth": LW_AXIS, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": LW_AXIS, "ytick.major.width": LW_AXIS,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "axes.labelpad": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": LW_GRID,
        "axes.axisbelow": True, "lines.linewidth": LW_DATA, "lines.solid_capstyle": "round",
        "lines.markersize": 3.0, "hatch.linewidth": 0.4, "hatch.color": GREY["light"],
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.2, "legend.labelspacing": 0.25, "legend.columnspacing": 1.2,
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.format": "pdf", "pdf.fonttype": 42,
    }
    if FONT == "lm":
        rc.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
                   "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}"})
    else:
        rc.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})
    plt.rcParams.update(rc)


apply()


# ---------------------------------------------------------------- layout in centimetres
def figure(height, width=WIDTH):
    return plt.figure(figsize=(width * CM, height * CM))


def axes_cm(fig, left, bottom, width, height, **kw):
    """Axes at a position given in cm from the lower-left corner of the figure."""
    W, H = fig.get_size_inches() / CM
    return fig.add_axes([left / W, bottom / H, width / W, height / H], **kw)


def panel_label(ax, letter, dx=-0.95, dy=0.12):
    """'(a)' in upright 8 pt, outside the axes at the upper left; dx, dy in cm from the axes corner."""
    fig = ax.figure
    W, H = fig.get_size_inches() / CM
    b = ax.get_position()
    fig.text(b.x0 + dx / W, b.y1 + dy / H, f"({letter})", fontsize=FS_PANEL, ha="left", va="bottom", color=INK)


def facet_header(ax, text):
    ax.set_title(text, fontsize=FS_TICK, pad=3.0, color=INK)


# ---------------------------------------------------------------- ratio axes
def _plain(v, _pos=None):
    return f"{v:g}"


def ratio_axis(ax, lo=0.25, hi=4.0, ticks=(0.25, 0.5, 1, 2, 4), axis="y", labels=True):
    """Logarithmic ratio axis with plain-number ticks and the ratio = 1 line drawn behind the data."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    (ax.set_ylim if axis == "y" else ax.set_xlim)(lo, hi)
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(_plain))
    if not labels:
        ax.tick_params(**{f"label{'left' if axis == 'y' else 'bottom'}": False})
    (ax.axhline if axis == "y" else ax.axvline)(1.0, color=INK, lw=LW_ONE, zorder=1.5)


# ---------------------------------------------------------------- marks
def jitter(n, width=0.16):
    """Deterministic horizontal offsets for n per-cycle points (ordered by cycle), within +-width."""
    return (np.arange(n) / (n - 1) - 0.5) * 2 * width if n > 1 else np.zeros(1)


def cycle_points(ax, x, y, color, **kw):
    """Per-cycle points: 2.5 pt, opacity 0.7, thin white edge so overlapping points stay countable."""
    return ax.plot(x, y, ls="none", marker="o", ms=MS_CYCLE, mfc=color, mec="white", mew=0.25,
                   alpha=A_POINT, zorder=3, clip_on=False, **kw)


def pooled_mark(ax, x, ratio, lo, hi, color, marker="D", ms=MS_AGG, hollow=False):
    """Pooled ratio: diamond with a white edge (hollow: white fill, coloured edge); interval as a 0.9 pt bar
    without caps."""
    ax.plot([x, x], [lo, hi], color=color, lw=LW_CI, solid_capstyle="butt", zorder=4)
    if hollow:
        ax.plot([x], [ratio], ls="none", marker=marker, ms=ms, mfc="white", mec=color, mew=LW_CI, zorder=5)
    else:
        ax.plot([x], [ratio], ls="none", marker=marker, ms=ms, mfc=color, mec="white", mew=MEW_AGG, zorder=5)


def handle(color=INK, marker=None, ls="-", lw=LW_DATA, ms=3.5, mfc=None, alpha=1.0, mec=None):
    """Legend symbol built on its own (never carries the error bar)."""
    return Line2D([], [], color=color, marker=marker, ls=ls, lw=lw, ms=ms, alpha=alpha,
                  mfc=color if mfc is None else mfc, mec=color if mec is None else mec)


def reserve_span(ax, x0, x1, label="reserve (not evaluated)"):
    """The untouched reserve (2023 onwards): an empty hatched span. No reserve data is ever read or drawn."""
    ax.axvspan(x0, x1, facecolor="none", edgecolor=GREY["light"], hatch="////", lw=0, zorder=0)
    ax.text((x0 + x1) / 2, 0.97, label, transform=ax.get_xaxis_transform(), rotation=90,
            ha="center", va="top", fontsize=FS_CELL, color=GREY["dark"])


# ---------------------------------------------------------------- output
def check_text(fig):
    """Every text of the figure is at least FS_MIN pt (figures are printed at 100 %)."""
    small = [(t.get_text(), t.get_fontsize()) for t in fig.findobj(matplotlib.text.Text)
             if t.get_text().strip() and t.get_visible() and t.get_fontsize() < FS_MIN - 1e-9]
    assert not small, f"text below {FS_MIN} pt: {small}"


def save(fig, outdir, name):
    """<name>.pdf (vector, fonts embedded, exact print size) and <name>.png (300 dpi, rendered from the PDF)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    check_text(fig)
    pdf = outdir / f"{name}.pdf"
    fig.savefig(pdf)
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(pdf), str(outdir / name)], check=True)
    else:  # no poppler: let matplotlib rasterise (pgf needs pdftocairo or ghostscript for this)
        fig.savefig(outdir / f"{name}.png", dpi=300)
    plt.close(fig)
    return pdf


# ---------------------------------------------------------------- annotated matrices of ratios
def cell_fmt(v):
    return f"{v:.2f}" if v < 9.995 else (f"{v:.1f}" if v < 99.95 else f"{v:.0f}")


def heat(ax, M, x0=0.0, y0=0.0, fmt=cell_fmt, fontsize=FS_CELL):
    """Cells coloured by log(ratio) on the diverging scale (saturated at 1/4 and 4), with the value written.
    Row i is drawn at y0 + i (use an inverted y axis), column j at x0 + j. NaN = not run: left empty."""
    from matplotlib.patches import Rectangle
    cmap, norm = diverging()
    M = np.atleast_2d(M)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if not np.isfinite(v):
                ax.add_patch(Rectangle((x0 + j, y0 + i), 1, 1, fc="#F4F4F4", ec="white", lw=0.6))
                continue
            rgba = cmap(norm(min(max(v, 0.25), 4.0)))
            ax.add_patch(Rectangle((x0 + j, y0 + i), 1, 1, fc=rgba, ec="white", lw=0.6))
            lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax.text(x0 + j + 0.5, y0 + i + 0.53, fmt(v), ha="center", va="center", fontsize=fontsize,
                    color="white" if lum < 0.5 else INK)


def matrix_axes(ax, ncol, nrow):
    ax.set_xlim(0, ncol)
    ax.set_ylim(nrow, 0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])
    ax.set_yticks([])


def ratio_colorbar(ax, label="RMSE ratio"):
    """Horizontal colour bar of the diverging scale with ticks 0.25, 0.5, 1, 2, 4."""
    cmap, _ = diverging()
    ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto", extent=(-2, 2, 0, 1))
    ax.set_yticks([])
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.grid(False)
    ax.tick_params(length=2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(label, fontsize=FS_TICK, labelpad=1.5)
