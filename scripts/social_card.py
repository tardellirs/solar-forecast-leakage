"""Repository social-preview card (1280 x 640 px), drawn from the result files.

    python3 -I scripts/social_card.py      # writes figures/social_card.png (needs matplotlib)

Needs the downloaded data (data/README.md) and the saved test predictions of the full run (results/decomp_pred).

Left: title and the two findings. Right, top: pooled RMSE of the autoregression on the 13-month smoothed SSN,
cycles 12-24, fed smoothed inputs and placed at its nominal horizon, against the same model fed raw inputs at the
effective lead (panel a of Figure 3). Right, bottom: one-month RMSE ratio to no decomposition in each of the 13 test
cycles, ridge regression with the modes and the raw series as inputs, VMD alpha = 1000 (panel b of Figure 5).
Bottom strip: yearly mean of the monthly sunspot number, 1749-2022 (the 2023+ reserve is not read).
"""
import csv
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, DATA, OUT = ROOT / "results", ROOT / "data", ROOT / "figures"

BG, PANEL = "#0b1324", "#111c33"
INK, INK2, MUTED, GRID = "#f3f5f9", "#b8c2d3", "#7d8aa3", "#243150"
SUN, SKY = "#f0a43a", "#5fb8ec"          # smoothed inputs / global regime ; raw inputs / causal regimes
LEAK = "#ff7a59"                          # global decomposition: the leak
REG = {"global": LEAK, "separate": "#cc79a7", "causal_fixed": "#9ad0f0", "causal_expand": SKY}
REG_NAME = {"global": "global", "separate": "separate blocks", "causal_fixed": "causal, fixed",
            "causal_expand": "causal, expanding"}
CYCLES = tuple(range(12, 25))
RESERVE_FROM = 2023                       # never read


def pick_font():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Avenir Next", "Helvetica Neue", "Inter", "Source Sans 3", "DejaVu Sans"):
        if name in have:
            return name
    return "DejaVu Sans"


def pooled_lead(model):
    acc = defaultdict(lambda: [0.0, 0])
    with open(RES / "lead_curve.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["model"] == model:
                a = acc[int(r["lead"])]
                a[0] += float(r["sse"])
                a[1] += int(r["n"])
    L = np.array(sorted(acc))
    return L, np.array([np.sqrt(acc[k][0] / acc[k][1]) for k in L])


def cycle_ratios(h=1):
    def load(where, c):
        d = np.load(RES / "decomp_pred" / f"ssn_{where}_{'a0' if where == 'none' else 'a1000'}_c{c}.npz")
        key = "direct" if where == "none" else "modes_plus_raw"
        return d["y"], d[f"h{h}|{key}|float32"].astype(float)
    out = {}
    for w in REG:
        r = []
        for c in CYCLES:
            y, p0 = load("none", c)
            y1, p = load(w, c)
            assert np.array_equal(y, y1)
            r.append(np.sqrt(np.sum((p - y) ** 2) / np.sum((p0 - y) ** 2)))
        out[w] = np.array(r)
    pooled = {}
    with open(RES / "decomp_inference.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if (r["series"] == "ssn" and r["use"] == "modes_plus_raw" and float(r["alpha"]) == 1000.0
                    and int(r["lead"]) == h):
                pooled[r["where"]] = float(r["ratio"])
    return out, pooled


def yearly_ssn():
    acc = defaultdict(list)
    for ln in (DATA / "SN_m_tot_V2.0.txt").read_text().splitlines():
        p = ln.split()
        if len(p) >= 4 and int(p[0]) < RESERVE_FROM:
            acc[int(p[0])].append(float(p[3]))
    yr = np.array(sorted(acc))
    assert all(len(acc[y]) == 12 for y in yr)
    return yr, np.array([np.mean(acc[y]) for y in yr])


def style_axes(ax):
    ax.set_facecolor("none")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=10.5, length=3, width=0.8)
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def card_panel(fig, x, y, w, h):
    """Rounded backdrop, in figure pixels."""
    W, H = fig.get_size_inches() * fig.dpi
    fig.patches.append(FancyBboxPatch((x / W, y / H), w / W, h / H, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=PANEL, ec="#1d2944", lw=1.0, zorder=0))


def main():
    plt.rcParams["font.family"] = pick_font()
    W, H = 1280, 640
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    px = lambda x, y: (x / W, y / H)  # noqa: E731

    # ---------------------------------------------------------------- sunspot stripes along the bottom edge
    yr, ssn = yearly_ssn()
    assert yr[0] == 1749 and yr[-1] < RESERVE_FROM
    sax = fig.add_axes([0, 0, 1, 16 / H])
    cmap = LinearSegmentedColormap.from_list("sun", ["#1a2440", "#5a3a2a", "#c8662a", SUN, "#ffe1a0"])
    sax.imshow(ssn[None, :], aspect="auto", cmap=cmap, vmin=0, vmax=np.percentile(ssn, 98),
               extent=(yr[0], yr[-1] + 1, 0, 1), interpolation="nearest")
    sax.set_axis_off()
    fig.text(*px(56, 24), f"yearly sunspot number, {yr[0]}–{yr[-1]}", fontsize=9.5, color=MUTED,
             va="bottom")

    # ---------------------------------------------------------------- left column: title and findings
    fig.text(*px(56, 578), "SOLAR PHYSICS   ·   OPEN PROTOCOL, CODE AND DATA", fontsize=12, color=SUN,
             weight="bold", va="center")
    fig.text(*px(54, 552), "Effective lead time and\ndecomposition leakage in\ndata-driven solar forecasts",
             fontsize=31, color=INK, weight="bold", va="top", linespacing=0.98)

    def finding(y, big, col, line1, line2):
        fig.text(*px(56, y), big, fontsize=40, color=col, weight="bold", va="center", ha="left")
        fig.text(*px(214, y + 13), line1, fontsize=14, color=INK, va="center")
        fig.text(*px(214, y - 12), line2, fontsize=14, color=INK2, va="center")

    finding(316, "6 mo", SUN, "less real lead in a “12-month” forecast",
            "made from 13-month smoothed inputs")
    finding(234, "8×", LEAK, "lower error when the decomposition",
            "sees the future — no gain when causal")
    fig.text(*px(56, 152), "Sunspot number and F10.7  ·  rolling origin over 13 cycles\n"
                           "VMD, wavelet and CEEMDAN  ·  ridge, LSTM and DLinear",
             fontsize=11.5, color=MUTED, va="center", linespacing=1.55)
    fig.text(*px(56, 96), "github.com/tardellirs/solar-forecast-leakage", fontsize=12.5, color=INK2,
             va="center", weight="bold")

    # ---------------------------------------------------------------- right, top: the lead shift
    X0, PW = 668, 556
    card_panel(fig, X0, 344, PW, 262)
    fig.text(*px(X0 + 20, 586), "Same error, six months later", fontsize=13.5, color=INK, weight="bold",
             va="center")
    fig.text(*px(X0 + 20, 564), "pooled RMSE of forecasts of the smoothed sunspot number, 13 test cycles",
             fontsize=10.5, color=MUTED, va="center")
    ax = fig.add_axes([(X0 + 62) / W, 392 / H, (PW - 86) / W, 152 / H])
    style_axes(ax)
    ax.set_zorder(2)
    half, h = 6, 12
    La, ra = pooled_lead("AR-A")
    Lb, rb = pooled_lead("AR-B")
    ka, kb = La + half >= 1, Lb >= 1
    xa, ya_ = La[ka] + half, ra[ka]
    xb, yb_ = Lb[kb], rb[kb]
    common = np.intersect1d(xa, xb)
    ax.fill_between(common, np.interp(common, xa, ya_), np.interp(common, xb, yb_), color=SUN, alpha=0.20, lw=0)
    ax.plot(xa, ya_, color=SUN, lw=2.6, ls=(0, (4.5, 2.2)))
    ax.plot(xb, yb_, color=SKY, lw=2.8, solid_capstyle="round")
    y_rep, y_true = ra[La == h - half][0], rb[Lb == h][0]
    ax.annotate("", xy=(h - half + 0.15, y_rep), xytext=(h - 0.25, y_rep),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, mutation_scale=12))
    ax.text(h - half / 2, y_rep, "6 mo", ha="center", va="center", fontsize=11, color=INK, weight="bold", zorder=7,
            bbox=dict(boxstyle="round,pad=0.18", fc=PANEL, ec="none"))
    ax.plot([h, h], [y_rep, y_true], color=INK2, lw=1.0, ls=":")
    for yv, c in ((y_rep, SUN), (y_true, SKY)):
        ax.plot([h], [yv], "o", ms=8.5, color=c, mec=PANEL, mew=2.2, zorder=6)
    ax.text(h + 0.9, y_rep - 0.6, "reported as 12-month\n(smoothed inputs)", va="top", fontsize=10.5, color=SUN,
            linespacing=1.15)
    ax.text(h - 0.9, y_true + 0.8, "true 12-month lead\n(raw inputs)", va="bottom", ha="right", fontsize=10.5,
            color=SKY, linespacing=1.15)
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_ylim(0, 40)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlabel("forecast horizon (months)", fontsize=10.5, color=INK2, labelpad=2)
    ax.set_ylabel("RMSE", fontsize=10.5, color=INK2, labelpad=4)

    # ---------------------------------------------------------------- right, bottom: the 13 cycles by regime
    card_panel(fig, X0, 56, PW, 270)
    fig.text(*px(X0 + 20, 306), "Leakage: the future makes the forecast look better", fontsize=13.5, color=INK,
             weight="bold", va="center")
    fig.text(*px(X0 + 20, 284), "1-month RMSE relative to no decomposition, one dot per test cycle (12–24)",
             fontsize=10.5, color=MUTED, va="center")
    bx = fig.add_axes([(X0 + 150) / W, 104 / H, (PW - 176) / W, 156 / H])
    style_axes(bx)
    bx.set_zorder(2)
    bx.grid(False, axis="y")
    ratios, pooled = cycle_ratios(1)
    order = ["global", "separate", "causal_fixed", "causal_expand"]
    lo, hi = 0.08, max(16.0, float(max(r.max() for r in ratios.values())) * 1.3)
    rng = np.random.default_rng(3)
    bx.axvspan(lo, 1, color=LEAK, alpha=0.06, lw=0)
    bx.axvline(1, color=INK2, lw=1.1, ls=(0, (3, 2)))
    for i, w in enumerate(order):
        yv = len(order) - 1 - i
        r = ratios[w]
        bx.scatter(r, yv + rng.uniform(-0.2, 0.2, len(r)), s=30, color=REG[w], alpha=0.9, edgecolor=PANEL,
                   linewidth=0.8, zorder=4)
        bx.scatter([np.median(r)], [yv], s=150, marker="|", color=INK, linewidth=2.2, zorder=5)
    bx.set_xscale("log")
    bx.set_xlim(lo, hi)
    ticks = [t for t in (0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32) if lo <= t <= hi]
    names = {0.125: "1/8", 0.25: "1/4", 0.5: "1/2"}
    bx.set_xticks(ticks)
    bx.set_xticklabels([names.get(t, f"{t:g}") for t in ticks])
    bx.minorticks_off()
    bx.set_yticks(range(len(order)))
    bx.set_yticklabels([REG_NAME[w] for w in reversed(order)], fontsize=11)
    for t, w in zip(bx.get_yticklabels(), reversed(order)):
        t.set_color(REG[w])
    bx.tick_params(axis="y", length=0, pad=8)
    bx.spines["left"].set_visible(False)
    bx.set_ylim(-0.6, len(order) - 0.4)
    bx.text(1.0, len(order) - 0.45, " no gain", color=INK2, fontsize=10, va="bottom", ha="left")
    bx.text(lo * 1.08, len(order) - 0.45, "looks better", color=LEAK, fontsize=10, va="bottom", ha="left")
    bx.text(hi / 1.08, len(order) - 0.45, "looks worse", color=MUTED, fontsize=10, va="bottom", ha="right")
    bx.set_xlabel("RMSE ratio (log scale);  bar = median of the 13 cycles", fontsize=10, color=INK2, labelpad=3)

    # checks against the result files
    assert abs(pooled["global"] - 0.121) < 5e-4, pooled["global"]
    assert 0.98 < pooled["causal_expand"] < 1.02 and 0.98 < pooled["causal_fixed"] < 1.02
    assert (ratios["global"] < 0.2).all()
    assert abs(1 / pooled["global"] - 8.26) < 0.05   # the "8x" of the card

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "social_card.png", dpi=100, facecolor=BG)
    plt.close(fig)
    print("written:", OUT / "social_card.png")


if __name__ == "__main__":
    main()
