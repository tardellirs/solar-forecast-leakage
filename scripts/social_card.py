"""Repository social-preview card (1280 x 640 px), drawn from results/lead_curve.csv.

    python3 -I scripts/social_card.py      # writes figures/social_card.png (needs matplotlib)

The plot is panel (a) of Figure 1: pooled RMSE of the autoregression on the 13-month smoothed SSN, cycles 12-24,
fed smoothed inputs and placed at its nominal horizon, against the same model fed raw inputs at the effective lead.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402

import csv  # noqa: E402
from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "figures"
S1, S2 = "#0072B2", "#D55E00"      # raw inputs (blue), smoothed inputs (vermilion): the palette of figstyle.py
INK, INK2 = "#222222", "#666666"


def read(name):
    with open(RES / name, newline="") as fh:
        return list(csv.DictReader(fh))


def pooled(rows, model, key="lead"):
    acc = defaultdict(lambda: [0.0, 0])
    for r in rows:
        if r["model"] == model:
            a = acc[int(r[key])]
            a[0] += float(r["sse"])
            a[1] += int(r["n"])
    L = np.array(sorted(acc))
    return L, np.array([np.sqrt(acc[k][0] / acc[k][1]) for k in L])

BG, MUTED = "#ffffff", "#8a8a8a"


def main():
    rows = read("lead_curve.csv")
    La, ra = pooled(rows, "AR-A")
    Lb, rb = pooled(rows, "AR-B")
    half, h = 6, 12

    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)
    # left: text block (GitHub crops nothing at 2:1, but keep a 60 px margin)
    fig.text(0.047, 0.865, "SOLAR PHYSICS  ·  REPRODUCIBILITY PACKAGE", fontsize=13, color=S1, weight="bold")
    fig.text(0.047, 0.80, "Effective lead time and\ndecomposition leakage in\ndata-driven solar forecasts",
             fontsize=31, color=INK, weight="bold", va="top", linespacing=1.15)
    fig.text(0.047, 0.485, "Centred smoothing shifts the effective lead:\n"
                           "6 months for the 13-month SSN, 40 days for 81-day F10.7.\n"
                           "Decomposing over the forecast span leaks the future.",
             fontsize=14.5, color=INK2, va="top", linespacing=1.5)
    fig.text(0.047, 0.13, "SILSO SN v2.0  ·  F10.7  ·  VMD  ·  rolling origin over 13 cycles  ·  protocol + deviation log",
             fontsize=11.5, color=MUTED)

    ax = fig.add_axes([0.615, 0.2, 0.345, 0.6], facecolor=BG)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    keep = La + half >= 1
    ax.plot(La[keep] + half, ra[keep], color=S2, lw=3, ls=(0, (5, 2.5)), label="smoothed inputs, nominal horizon")
    keep = Lb >= 1
    ax.plot(Lb[keep], rb[keep], color=S1, lw=3, label="raw inputs, effective lead")
    ya, yb = ra[La == h - half][0], rb[Lb == h][0]
    ax.plot([h, h], [ya, yb], color=INK2, lw=1.2, ls=":")
    ax.annotate("", xy=(h - half, ya), xytext=(h, ya), arrowprops=dict(arrowstyle="->", color=INK, lw=1.6))
    ax.text(h - half / 2, ya + 1.2, "6 mo", ha="center", va="bottom", fontsize=12, color=INK, weight="bold")
    for y, c in ((ya, S2), (yb, S1)):
        ax.plot([h], [y], "o", ms=9, color=c, mec=BG, mew=2, zorder=5)
    ax.text(h + 1.2, ya, "reported as 12-month", va="center", fontsize=12, color=INK)
    ax.text(h + 1.2, yb, "12-month effective lead", va="center", fontsize=12, color=INK)
    xmax = float(Lb.max())
    leg = ax.legend(loc="upper left", fontsize=11.5, frameon=False, handlelength=2.6, borderaxespad=0.2)
    for t in leg.get_texts():
        t.set_color(INK)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, None)
    ax.tick_params(colors=INK2, labelsize=11)
    ax.set_xlabel("forecast horizon (months)", fontsize=12, color=INK)
    ax.set_ylabel("pooled RMSE, smoothed SSN", fontsize=12, color=INK)
    fig.savefig(OUT / "social_card.png", dpi=100, facecolor=BG)
    plt.close(fig)
    print("written:", OUT / "social_card.png")


if __name__ == "__main__":
    main()
