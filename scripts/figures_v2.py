"""Prototype figures in the new style (review/restructure-plan.md, Sections 3 and 4). No model is refitted.

    .venv-fig/bin/python -I scripts/figures_v2.py      -> figures/v2/fig03_lead.{pdf,png}, fig05_leak.{pdf,png}

Fig. 2  fig:lead   (a) what a centred 13-month target needs, on the observed rise of Cycle 23;
                   (b) pooled RMSE of the smoothed SSN against effective lead L, with the 13 test cycles;
                   (c) the same for the 81-day centred F10.7 (3 test cycles).
Fig. 6  fig:leak   (a) one test cycle at h = 6 (the cycle whose global ratio is the median of the 13): observed
                   series and three forecasts, with their absolute errors; (b) per-cycle RMSE ratios to no
                   decomposition for the four regimes at h = 1, 6, 12, 24, pooled ratio and 132-month block interval.

Every number drawn is read from results/ (or, for Fig. 2a, from data/ through lead_curve.load, which cuts the
reserve from 2023 on). Each function ends with asserts against the result files; a failed assert stops the script.
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))  # -I drops the script directory

import numpy as np  # noqa: E402

import figstyle as fs  # noqa: E402  (selects the backend; import before pyplot)
from matplotlib.patches import Rectangle  # noqa: E402

RES, OUT = ROOT / "results", ROOT / "figures" / "v2"
CHECKS = []


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    CHECKS.append((name, got, want, tol, ok))
    assert ok, f"{name}: got {got!r}, result file has {want!r} (tolerance {tol})"


def read(name):
    with open(RES / name, newline="") as fh:
        return list(csv.DictReader(fh))


# ================================================================ Fig. 2
def lead_table(name, models):
    """model -> lead -> cycle -> (sse, n, rmse) from a lead-curve CSV."""
    t = {m: defaultdict(dict) for m in models}
    for r in read(name):
        if r["model"] in t:
            t[r["model"]][int(r["lead"])][int(r["cycle"])] = (float(r["sse"]), int(r["n"]), float(r["rmse"]))
    return t


def pooled(t, model):
    L = np.array(sorted(t[model]))
    return L, np.array([np.sqrt(sum(v[0] for v in t[model][k].values()) / sum(v[1] for v in t[model][k].values()))
                        for k in L])


def txt_table(name, ncol):
    """Rows 'L h v1 .. vn' of the printed pooled table in a lead-curve .txt -> {L: [v1..vn]}."""
    out = {}
    for line in (RES / name).read_text().splitlines():
        p = line.split()
        if len(p) == ncol + 2 and re.fullmatch(r"-?\d+", p[0]) and re.fullmatch(r"-?\d+", p[1]):
            out[int(p[0])] = [float(v) for v in p[2:]]
    return out


def lead_panel(ax, t, half, unit, models, cycles, ymax, xticks, markers):
    L, _ = pooled(t, "AR-B")
    ax.axvspan(L.min() - 0.03 * (L.max() - L.min()), 0, color=fs.SHADE, lw=0, zorder=0)
    for c in cycles:  # the test cycles one by one (AR, raw inputs)
        ax.plot(L, [t["AR-B"][k][c][2] for k in L], color=fs.INK, lw=fs.LW_CYCLE, alpha=fs.A_CYCLE, zorder=2)
    kw = dict(marker="o", ms=2.4, mec="white", mew=0.3) if markers else {}
    if "climatology" in models:
        ax.plot(*pooled(t, "climatology"), color=fs.MODEL["climatology"], lw=fs.LW_DATA, ls=(0, (1, 1.6)), zorder=3)
    ax.plot(*pooled(t, "persistence"), color=fs.MODEL["persistence"], lw=fs.LW_DATA, ls=(0, (1, 1.6)), zorder=3)
    ax.plot(*pooled(t, "AR-A"), color=fs.INK, lw=fs.LW_DATA, ls=(0, (3.2, 1.6)), zorder=4)
    ax.plot(*pooled(t, "AR-B"), color=fs.INK, lw=fs.LW_MAIN, zorder=5, **kw)
    ax.set_xlim(L.min() - 0.03 * (L.max() - L.min()), L.max() + 0.03 * (L.max() - L.min()))
    ax.set_ylim(0, ymax)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"${x}$" for x in xticks])
    ax.set_xlabel(f"Effective lead $L$ ({unit})")


def shift_mark(ax, x_true, x_nom, y_rep, y_true, txt_rep, txt_true, off_rep, off_true):
    """Open circle: the value where it is reported (nominal horizon). Arrow: to the lead it belongs to.
    Filled circle: the same model at that effective lead."""
    ax.annotate("", xy=(x_true, y_rep), xytext=(x_nom, y_rep), zorder=6,
                arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.36", color=fs.REGIME["global"],
                                lw=0.9, shrinkA=2.6, shrinkB=1.0))
    ax.plot([x_nom, x_nom], [y_rep, y_true], color=fs.REGIME["global"], lw=0.6, ls=(0, (1, 1.5)), zorder=6)
    ax.plot([x_nom], [y_rep], "o", ms=4.2, mfc="white", mec=fs.REGIME["global"], mew=0.9, zorder=7, clip_on=False)
    ax.plot([x_nom], [y_true], "o", ms=4.2, mfc=fs.REGIME["global"], mec="white", mew=0.5, zorder=7, clip_on=False)
    for (x, y), txt, (dx, dy, ha, va) in (((x_nom, y_rep), txt_rep, off_rep), ((x_nom, y_true), txt_true, off_true)):
        ax.annotate(txt, xy=(x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=fs.FS_TICK, linespacing=1.15, zorder=8,
                    bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.9))


def fig_lead():
    r"""Caption draft (paste into LaTeX):

    \caption{Because the smoothed target is a centred mean, a forecast at nominal horizon 1 predicts a month that
    is already five months old: the error at an effective lead of one month is ten times larger (11.41 against
    1.13). (a) Rise of Solar Cycle 23 seen from an origin $t$: monthly sunspot numbers observed up to $t$ (filled)
    and later (open), and the 13-month smoothed series, known only up to $t-6$ (solid; dashed afterwards). The
    bracket marks the 13 months averaged in the target at $h=3$, those already observed in grey; the rulers count
    the same months as nominal horizon $h$ and as effective lead $L=h-6$. (b) Pooled RMSE against $L$ for the
    linear autoregression with raw (solid) and smoothed (dashed) inputs, thin lines for single test cycles,
    persistence and climatology dotted; in the grey band the target month is already observed, and the arrow moves
    the error reported at $h=1$ to its effective lead. (c) The same for the 81-day centred F10.7, $L=h-40$ days.}
    % src: scripts/figures_v2.py fig_lead; results/lead_curve.csv, results/lead_curve_f107.csv (pooled RMSE =
    %      sqrt(sum sse / sum n)), checked against lead_curve.txt and lead_curve_f107.txt; data/SN_m_tot_V2.0.txt,
    %      data/SN_ms_tot_V2.0.txt via lead_curve.load (panel a)
    """
    from lead_curve import RAW, RESERVE, SM, month  # load() cuts the reserve; nothing from 2023 on is in RAW or SM

    fig = fs.figure(9.0)
    # ------------------------------------------------ (a) the target window on observed data
    t0 = month(1998, 6)                       # an origin on the rise of Cycle 23 (minimum 1996-08)
    lo, hi = t0 - 24, t0 + 24
    assert hi + 6 < RESERVE
    yr = lambda i: 1749 + (np.asarray(i) + 0.5) / 12  # noqa: E731  mid-month, in years
    ax = fs.axes_cm(fig, 1.15, 6.05, 10.55, 2.45)
    h_ex = 3
    tau = t0 - 6 + h_ex                       # target month of nominal horizon h = 3
    win = np.arange(tau - 6, tau + 7)
    n_seen = int(np.sum(win <= t0))
    ytop = 262.0
    yb0 = 240.0                                # height of the bracket
    ax.add_patch(Rectangle((yr(win[0] - 0.5), 0), (t0 - win[0] + 1) / 12, yb0, fc=fs.SHADE, lw=0, zorder=0))
    past, fut = np.arange(lo, t0 + 1), np.arange(t0 + 1, hi + 1)
    ax.plot(yr(fut), RAW[fut], "o", ms=2.3, mfc="white", mec=fs.GREY["light"], mew=0.5, zorder=2)
    ax.plot(yr(past), RAW[past], "o", ms=2.3, mfc=fs.GREY["dark"], mec="none", zorder=3)
    k = np.arange(lo, t0 - 6 + 1)
    ax.plot(yr(k), SM[k], color=fs.INK, lw=fs.LW_MAIN, zorder=4)
    k = np.arange(t0 - 6, hi + 1)
    ax.plot(yr(k), SM[k], color=fs.INK, lw=fs.LW_DATA, ls=(0, (3.2, 1.6)), zorder=4)
    ax.axvline(yr(t0), color=fs.INK, lw=0.6, zorder=1)
    ax.plot([yr(tau)], [SM[tau]], "o", ms=4.2, mfc="white", mec=fs.REGIME["global"], mew=0.9, zorder=6)
    yb = yb0                                  # bracket: the 13 months averaged in the target
    ax.plot([yr(win[0] - 0.5), yr(win[-1] + 0.5)], [yb, yb], color=fs.REGIME["global"], lw=1.0, zorder=5,
            solid_capstyle="butt")
    for x in (yr(win[0] - 0.5), yr(win[-1] + 0.5)):
        ax.plot([x, x], [yb - 7, yb], color=fs.REGIME["global"], lw=1.0, zorder=5, solid_capstyle="butt")
    ax.plot([yr(tau), yr(tau)], [SM[tau] + 7, yb], color=fs.REGIME["global"], lw=0.6, ls=(0, (1, 1.5)), zorder=5)
    ax.text(yr(win[0] - 0.5) - 0.04, yb - 2, f"target window, $h = {h_ex}$", ha="right",
            va="center", fontsize=fs.FS_TICK)
    ax.text(yr(t0) + 0.03, 4, "origin $t$", ha="left", va="bottom", fontsize=fs.FS_TICK)
    assert np.nanmax(RAW[lo:hi + 1]) < yb0 - 12  # no observed value is hidden by the bracket or cut by the axis
    ax.set_xlim(yr(lo - 0.9), yr(hi + 0.9))
    ax.set_ylim(0, ytop)
    ax.set_yticks([0, 100, 200])
    ax.set_ylabel("Sunspot number")
    ax.set_xticks([1997, 1998, 1999, 2000])
    ax.set_xticklabels(["1997", "1998", "1999", "2000"])
    ax.xaxis.set_minor_locator(fs.FixedLocator(np.arange(1996.5, 2000.6, 0.25)))
    fs.panel_label(ax, "a", dx=-1.05)
    # two rulers under the time axis: the same months counted as nominal horizon and as effective lead
    rl = fs.axes_cm(fig, 1.15, 4.83, 10.55, 0.80, sharex=ax)
    rl.set_ylim(0, 2)
    rl.axis("off")
    hs = (0, 3, 6, 12, 18, 24, 30)
    for row, (name, off) in enumerate((("$h$", 0), ("$L$", -6))):
        y = 1.62 - row * 0.95
        rl.plot([yr(t0 - 6), yr(hi)], [y, y], color=fs.INK, lw=fs.LW_AXIS, clip_on=False)
        if row == 1:
            rl.add_patch(Rectangle((yr(t0 - 6), y - 0.62), 6 / 12, 0.62, fc=fs.SHADE, lw=0, zorder=0, clip_on=False))
        for h in hs:
            x = yr(t0 - 6 + h)
            rl.plot([x, x], [y, y - 0.16], color=fs.INK, lw=fs.LW_AXIS, clip_on=False)
            bold = h == h_ex
            rl.text(x, y - 0.22, f"${h + off}$", ha="center", va="top", fontsize=fs.FS_TICK,
                    color=fs.REGIME["global"] if bold else fs.INK)
        rl.text(yr(t0 - 6) - 0.17, y - 0.30, name, ha="right", va="center", fontsize=fs.FS_TICK)
    ax.plot([yr(tau), yr(tau)], [0, SM[tau] - 7], color=fs.REGIME["global"], lw=0.6, ls=(0, (1, 1.5)), zorder=1)

    # ------------------------------------------------ (b) SSN, (c) F10.7
    ts = lead_table("lead_curve.csv", ("AR-A", "AR-B", "persistence", "climatology"))
    tf = lead_table("lead_curve_f107.csv", ("AR-A", "AR-B", "persistence"))
    axb = fs.axes_cm(fig, 1.15, 1.22, 4.75, 2.75)
    axc = fs.axes_cm(fig, 6.95, 1.22, 4.75, 2.75)
    lead_panel(axb, ts, 6, "months", ("climatology",), range(12, 25), 85, (-6, 0, 6, 12, 18, 24), False)
    lead_panel(axc, tf, 40, "days", (), (22, 23, 24), 22, (-40, -20, 0, 20, 40, 54), True)
    axb.set_ylabel("RMSE")
    fs.facet_header(axb, "13-month smoothed sunspot number")
    axc.set_ylabel("RMSE (sfu)")
    fs.facet_header(axc, "81-day centred F10.7")
    axb.set_yticks([0, 20, 40, 60, 80])
    axc.set_yticks([0, 5, 10, 15, 20])
    La, ra = pooled(ts, "AR-A")
    Lb, rb = pooled(ts, "AR-B")
    Fa, fa = pooled(tf, "AR-A")
    Fb, fb = pooled(tf, "AR-B")
    s = dict(zip(La, ra))
    f = dict(zip(Fa, fa))
    shift_mark(axb, -5, 1, s[-5], s[1], f"{s[-5]:.2f}", f"{s[1]:.2f}",
               (6, -0.8, "left", "bottom"), (6, 3.5, "left", "center"))
    shift_mark(axc, 14, 54, f[14], f[54], f"{f[14]:.2f}", f"{f[54]:.2f}",
               (2, -5, "right", "top"), (2, 13, "right", "bottom"))
    axc.plot([54, 54], [f[54], f[54] + 2.3], color=fs.REGIME["global"], lw=0.6, ls=(0, (1, 1.5)), zorder=6)
    # direct labels
    Lp, rp = pooled(ts, "persistence")
    axb.text(17.2, 71, "persistence", ha="right", va="bottom", fontsize=fs.FS_TICK, color=fs.INK)
    axb.text(-6.5, 38.5, "climatology", ha="left", va="bottom", fontsize=fs.FS_TICK, color=fs.INK)
    axc.text(21, 14.3, "persistence", ha="right", va="bottom", fontsize=fs.FS_TICK)
    fs.panel_label(axb, "b", dx=-1.05, dy=0.08)
    fs.panel_label(axc, "c", dx=-0.95, dy=0.08)
    fig.legend([fs.handle(lw=fs.LW_MAIN), fs.handle(ls=(0, (3.2, 1.6))), fs.handle(lw=fs.LW_CYCLE, alpha=0.6)],
               ["AR, raw inputs", "AR, smoothed inputs", "each test cycle (raw inputs)"],
               loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=3, handlelength=1.9)

    # ------------------------------------------------ checks against the result files
    check("fig2 AR-A pooled RMSE at L=-5 (nominal h=1)", round(s[-5], 2), 1.13, 0)
    check("fig2 AR-A pooled RMSE at L=1", round(s[1], 2), 11.41, 0)
    ref = txt_table("lead_curve.txt", 4)      # persistence, climatology, AR-A, AR-B
    assert len(ref) == 31
    Lc, rc = pooled(ts, "climatology")
    worst = max(max(abs(dict(zip(Lx, rx))[k] - ref[k][j]) for k in ref)
                for j, (Lx, rx) in enumerate(((Lp, rp), (Lc, rc), (La, ra), (Lb, rb))))
    check("fig2 SSN curves vs lead_curve.txt (31 leads x 4 models), max abs diff", worst, 0.0, 0.00501)
    reff = txt_table("lead_curve_f107.txt", 4)  # persistence, McNish-Lincoln, AR-A, AR-B
    assert len(reff) == 12
    Fp, fp = pooled(tf, "persistence")
    worst = max(max(abs(dict(zip(Lx, rx))[k] - reff[k][j]) for k in reff)
                for j, (Lx, rx) in ((0, (Fp, fp)), (2, (Fa, fa)), (3, (Fb, fb))))
    check("fig2 F10.7 curves vs lead_curve_f107.txt (12 leads x 3 models), max abs diff", worst, 0.0, 0.00501)
    check("fig2 F10.7 AR-A pooled RMSE at L=14 (nominal h=54)", round(f[14], 2), 10.31, 0)
    check("fig2 F10.7 AR-A pooled RMSE at L=54", round(f[54], 2), reff[54][2], 0)
    check("fig2 (a) observed months in the h=3 window", n_seen, 10, 0)
    return fs.save(fig, OUT, "fig03_lead")


# ================================================================ Fig. 6
REGIMES = ("global", "separate", "causal_fixed", "causal_expand")
HORIZONS = (1, 6, 12, 24)
CYCLES = tuple(range(12, 25))
USE_MAIN = "modes_plus_raw"   # headline use of the modes: reconstructs the input and nests the undecomposed model
USE_PLANNED = "mode_sum"      # pre-specified use: one model per mode, forecasts summed (deviation D21)
# Ratio [95% interval] of the planned variant as printed in ESM Table S26 (formerly body Table 3), checked below
PLANNED_TABLE = {("global", 1): (0.496, 0.479, 0.514), ("global", 6): (0.481, 0.451, 0.522),
                 ("global", 12): (0.676, 0.629, 0.735), ("global", 24): (0.825, 0.764, 0.895),
                 ("separate", 1): (0.520, 0.479, 0.585), ("separate", 6): (2.105, 0.768, 3.464),
                 ("separate", 12): (0.856, 0.729, 1.024), ("separate", 24): (0.936, 0.852, 1.047),
                 ("causal_fixed", 1): (1.135, 1.084, 1.186), ("causal_fixed", 6): (1.144, 1.061, 1.232),
                 ("causal_fixed", 12): (1.213, 1.114, 1.296), ("causal_fixed", 24): (1.160, 1.075, 1.225),
                 ("causal_expand", 1): (1.094, 1.067, 1.123), ("causal_expand", 6): (1.060, 1.014, 1.098),
                 ("causal_expand", 12): (1.042, 0.991, 1.084), ("causal_expand", 24): (1.026, 0.970, 1.067)}
TICK_NAME = {"global": "global", "separate": "separate", "causal_fixed": "causal, fixed",
             "causal_expand": "causal, expanding"}


def load_pred(where, c):
    d = np.load(RES / "decomp_pred" / f"ssn_{where}_{'a0' if where == 'none' else 'a1000'}_c{c}.npz")
    key = "direct" if where == "none" else USE_MAIN
    return d["tau"], d["y"], {h: d[f"h{h}|{key}|float32"].astype(float) for h in HORIZONS}


def fig_leak():
    r"""Caption: see artigo/paper/results.tex, fig:leak (the LaTeX file is the master copy).

    Panel (b) draws the main variant (USE_MAIN, filled diamonds, per-cycle points) and the planned, pre-specified
    variant (USE_PLANNED, hollow diamonds, pooled ratio and interval only; deviation D21). The planned values are
    checked against ESM Table S26 (PLANNED_TABLE).
    % src: scripts/figures_v2.py fig_leak; results/decomp_pred/ssn_{none_a0,global_a1000,separate_a1000,
    %      causal_fixed_a1000,causal_expand_a1000}_c{12..24}.npz (h*|modes_plus_raw|float32, h*|direct|float32);
    %      results/decomp_inference.csv (uses modes_plus_raw and mode_sum: ratio, ci132_lo, ci132_hi); medians
    %      checked against results/decomp_summary.txt
    """
    pred = {(w, c): load_pred(w, c) for w in ("none",) + REGIMES for c in CYCLES}
    sse = {}
    for (w, c), (tau, y, p) in pred.items():
        assert np.array_equal(tau, pred[("none", c)][0]) and np.array_equal(y, pred[("none", c)][1]), (w, c)
        for h in HORIZONS:
            sse[w, c, h] = float(np.sum((p[h] - y) ** 2))
    ratio = {(w, h): np.array([np.sqrt(sse[w, c, h] / sse["none", c, h]) for c in CYCLES])
             for w in REGIMES for h in HORIZONS}
    inf = {(r["where"], int(r["lead"])): r for r in read("decomp_inference.csv")
           if r["series"] == "ssn" and float(r["alpha"]) == 1000.0 and r["use"] == USE_MAIN}
    assert len(inf) == 16
    inf_p = {(r["where"], int(r["lead"])): r for r in read("decomp_inference.csv")
             if r["series"] == "ssn" and float(r["alpha"]) == 1000.0 and r["use"] == USE_PLANNED}
    assert len(inf_p) == 16

    # the cycle of panel (a): fixed rule, the median of the 13 global ratios at h = 6
    h_a = 6
    order = np.argsort(ratio["global", h_a])
    c_a = CYCLES[order[len(CYCLES) // 2]]
    tau, y, _ = pred[("none", c_a)]
    yr = 1749 + (tau + 0.5) / 12
    rmse = {w: np.sqrt(sse[w, c_a, h_a] / len(y)) for w in ("none", "global", "causal_expand")}

    fig_h, up = 12.4, 0.4   # 0.4 cm more than before for the third legend row (planned variant)
    fig = fs.figure(fig_h)
    L, Wd = 1.45, 10.27
    ax = fs.axes_cm(fig, L, 7.75 + up, Wd, 3.45)
    er = fs.axes_cm(fig, L, 5.95 + up, Wd, 1.55, sharex=ax)
    col = {"none": fs.GREY["mid"], "global": fs.REGIME["global"], "causal_expand": fs.REGIME["causal_expand"]}
    lw = {"none": fs.LW_DATA, "global": fs.LW_MAIN, "causal_expand": fs.LW_DATA}
    zo = {"none": 3, "causal_expand": 4, "global": 5}
    ax.plot(yr, y, color=fs.INK, lw=0.45, zorder=6)
    ax.plot(yr, y, "o", ms=2.0, mfc=fs.INK, mec="white", mew=0.25, zorder=7)
    for w in ("none", "causal_expand", "global"):
        p = pred[(w, c_a)][2][h_a]
        ax.plot(yr, p, color=col[w], lw=lw[w], zorder=zo[w])
        er.plot(yr, np.abs(p - y), color=col[w], lw=0.7 if w != "global" else 1.0, zorder=zo[w])
    top_a = max(float(np.max(y)), *(float(np.max(pred[(w, c_a)][2][h_a])) for w in ("none", "causal_expand", "global")))
    ax.set_ylim(0, 1.2 * top_a)   # head room for the panel title: no curve reaches it
    ax.set_ylabel("Monthly sunspot number")
    ax.tick_params(labelbottom=False)
    ax.set_xlim(yr[0] - 0.15, yr[-1] + 0.15)
    er.set_ylim(0, None)
    er.set_ylabel("Absolute error")
    er.xaxis.set_major_locator(fs.FixedLocator(np.arange(1700, 2030, 1)))
    er.xaxis.set_major_formatter(fs.FuncFormatter(lambda v, _p: f"{v:.0f}"))
    names = {"none": "no decomposition", "global": "global decomposition", "causal_expand": "causal, expanding window"}
    ax.legend([fs.handle(lw=0.45, marker="o", ms=2.0), fs.handle(col["global"], lw=lw["global"]),
               fs.handle(col["none"], lw=lw["none"]), fs.handle(col["causal_expand"], lw=lw["causal_expand"])],
              ["observed", f"global decomposition (RMSE {rmse['global']:.1f})",
               f"no decomposition (RMSE {rmse['none']:.1f})",
               f"causal, expanding window (RMSE {rmse['causal_expand']:.1f})"],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handlelength=1.8, borderaxespad=0.1)
    ax.text(0.012, 0.95, f"Cycle {c_a}, forecasts made $h = {h_a}$ months ahead", transform=ax.transAxes,
            ha="left", va="top", fontsize=fs.FS_TICK)
    fs.panel_label(ax, "a", dx=-1.35)

    # ------------------------------------------------ (b) the 13 cycles, by regime and horizon
    gap = 0.22
    fw = (Wd - 3 * gap) / 4
    jit = fs.jitter(len(CYCLES), 0.11)
    x_pts, x_main, x_plan, ms_plan = -0.25, 0.08, 0.43, fs.MS_AGG - 1.0   # offsets within the slot of a regime
    lo, hi = 0.09, 22.0
    assert min(r_.min() for r_ in ratio.values()) > lo
    assert all(lo < float(q[k]) < hi for q in inf_p.values() for k in ("ratio", "ci132_lo", "ci132_hi"))
    for j, h in enumerate(HORIZONS):
        a = fs.axes_cm(fig, L + j * (fw + gap), 1.15 + up, fw, 3.55)
        fs.ratio_axis(a, lo, hi, ticks=(0.125, 0.25, 0.5, 1, 2, 4, 8, 16), labels=j == 0)
        for i, w in enumerate(REGIMES):
            r = ratio[w, h]
            inside = r <= hi
            fs.cycle_points(a, i + x_pts + jit[inside], r[inside], fs.REGIME[w])
            for k in np.flatnonzero(~inside):  # beyond the axis: drawn at the edge, with its value
                a.plot([i + x_pts + jit[k]], [hi * 0.93], marker="^", ms=3.2, mfc=fs.REGIME[w], mec="white", mew=0.25,
                       ls="none", zorder=3, clip_on=False)
                a.text(i + x_pts + jit[k] + 0.13, hi * 0.93, f"cycle {CYCLES[k]}: {r[k]:.1f}", ha="left",
                       va="center", fontsize=fs.FS_CELL)
            q = inf[w, h]
            fs.pooled_mark(a, i + x_main, float(q["ratio"]), float(q["ci132_lo"]), float(q["ci132_hi"]), fs.REGIME[w])
            q = inf_p[w, h]
            fs.pooled_mark(a, i + x_plan, float(q["ratio"]), float(q["ci132_lo"]), float(q["ci132_hi"]), fs.REGIME[w],
                           ms=ms_plan, hollow=True)
        a.set_xlim(-0.5, 3.64)
        a.set_xticks([])
        fs.facet_header(a, f"$h = {h}$ month" + ("s" if h > 1 else ""))
        if j == 0:
            a.set_ylabel("RMSE ratio to\nno decomposition", linespacing=1.1)
            fs.panel_label(a, "b", dx=-1.35, dy=0.12)
    x0 = 1.05 / 12.0
    fig.legend([fs.handle(fs.REGIME[w], marker="D", ls="none", ms=fs.MS_AGG - 0.5, mec="white") for w in REGIMES],
               [fs.REGIME_NAME[w] for w in REGIMES], loc="lower left", bbox_to_anchor=(x0 - 0.012, 0.78 / fig_h),
               ncol=4, handletextpad=0.1, columnspacing=1.0, borderaxespad=0)
    fig.legend([fs.handle(fs.GREY["dark"], marker="o", ls="none", ms=fs.MS_CYCLE, alpha=fs.A_POINT),
                fs.handle(fs.GREY["dark"], marker="D", ls="none", ms=fs.MS_AGG - 0.5, mec="white"),
                fs.handle(fs.GREY["dark"], marker="|", ls="none", ms=6.0, lw=fs.LW_CI)],
               ["one test cycle", "pooled over the 13 cycles", "95\\% block-bootstrap interval"],
               loc="lower left", bbox_to_anchor=(x0 - 0.012, 0.42 / fig_h), ncol=3, handletextpad=0.1,
               columnspacing=1.0, borderaxespad=0)
    fig.legend([fs.handle(fs.GREY["dark"], marker="D", ls="none", ms=fs.MS_AGG - 0.5, mec="white"),
                fs.handle(fs.GREY["dark"], marker="D", ls="none", ms=ms_plan - 0.5, mfc="white")],
               ["main variant: modes and raw lags", "planned variant: one model per mode, summed"],
               loc="lower left", bbox_to_anchor=(x0 - 0.012, 0.06 / fig_h), ncol=2, handletextpad=0.1,
               columnspacing=0.6, borderaxespad=0)

    # ------------------------------------------------ checks against the result files
    worst_r = worst_m = 0.0
    for w in REGIMES:
        for h in HORIZONS:
            got = np.sqrt(sum(sse[w, c, h] for c in CYCLES) / sum(sse["none", c, h] for c in CYCLES))
            worst_r = max(worst_r, abs(got - float(inf[w, h]["ratio"])))
            worst_m = max(worst_m, abs(np.median(ratio[w, h]) - float(inf[w, h]["median_cycle_ratio"])))
            assert int(np.sum(ratio[w, h] < 1)) == int(inf[w, h]["wins"]), (w, h)
    check("fig6 pooled ratio from per-cycle predictions vs decomp_inference.csv (16 cells), max abs diff", worst_r, 0.0, 0.001)
    check("fig6 median per-cycle ratio vs decomp_inference.csv (16 cells), max abs diff", worst_m, 0.0, 0.001)
    # decomp_summary.txt: 'global 1000 mode_sum  13/13 0.49 ...' (wins / median per-cycle ratio at h = 1, 6, 12, 24)
    line = next(ln for ln in (RES / "decomp_summary.txt").read_text().splitlines()
                if re.match(rf"\s*global\s+1000\s+{USE_MAIN}\s+13/13\s", ln))
    med = [float(m) for m in re.findall(r"\d+/13\s+(\d\.\d\d)", line)][:4]
    worst_s = max(abs(round(float(np.median(ratio["global", h])), 2) - m) for h, m in zip(HORIZONS, med))
    check("fig6 global medians vs decomp_summary.txt (4 horizons, 2 decimals)", worst_s, 0.0, 1e-9)
    check("fig6 headline (modes + raw): global, h=1", round(float(inf["global", 1]["ratio"]), 3), 0.121, 0)
    check("fig6 headline (modes + raw): global, h=24", round(float(inf["global", 24]["ratio"]), 3), 0.583, 0)
    check("fig6 headline (modes + raw): causal expanding, h=1", round(float(inf["causal_expand", 1]["ratio"]), 3), 0.996, 0)
    worst_t = max(abs(round(float(inf_p[w, h][k]), 3) - want[n])
                  for (w, h), want in PLANNED_TABLE.items() for n, k in enumerate(("ratio", "ci132_lo", "ci132_hi")))
    check("fig6 planned variant (mode_sum): ratio and interval vs ESM Table S26 (16 cells x 3), max abs diff", worst_t, 0.0, 1e-9)
    check("fig6 D21 disclosure: planned global, h=1", round(float(inf_p["global", 1]["ratio"]), 3), 0.496, 0)
    check("fig6 caption: cycle of panel (a)", c_a, 20, 0)
    check("fig6 caption: (cycle, horizon) pairs in which the global regime is below 1", int(sum((ratio["global", h] < 1).sum() for h in HORIZONS)), 52, 0)
    check("fig6 caption: causal expanding, pooled ratios within 3% of 1 (of 4)",
          sum(abs(float(inf["causal_expand", h]["ratio"]) - 1) < 0.03 for h in HORIZONS), 4, 0)
    check("fig6 caption: per-cycle ratios beyond the axis", int(sum((r_ > hi).sum() for r_ in ratio.values())), 1, 0)
    check("fig6 cycle of panel (a) has the median global ratio at h=6",
          float(ratio["global", h_a][CYCLES.index(c_a)]), float(inf["global", h_a]["median_cycle_ratio"]), 0.001)
    print(f"fig6: panel (a) shows Cycle {c_a}; per-cycle ratios beyond the axis: "
          + ", ".join(f"{w} h={h} C{CYCLES[k]}={ratio[w, h][k]:.2f}" for w in REGIMES for h in HORIZONS
                      for k in np.flatnonzero(ratio[w, h] > hi)))
    return fs.save(fig, OUT, "fig05_leak")


# ================================================================ shared readers
_INF = {}


def inference(name="decomp_inference.csv"):
    if name not in _INF:
        _INF[name] = read(name)
    return _INF[name]


def inf_cell(rows, **kw):
    """The single row of an inference CSV matching series/where/alpha/use/lead."""
    hit = [r for r in rows if all((float(r[k]) == v) if k in ("alpha", "lead") else (r[k] == v) for k, v in kw.items())]
    assert len(hit) == 1, (kw, len(hit))
    return hit[0]


USES = ("modes_plus_raw", "mode_sum", "all_modes_direct")   # the headline use first
USE_NAME = {"mode_sum": "per-mode sum", "modes_plus_raw": "modes + raw", "all_modes_direct": "modes only",
            "modes_channels": "modes only"}


# ================================================================ Fig. 1
def fig_data():
    r"""Caption draft (paste into LaTeX):

    \caption{Every test cycle is forecast by models fitted only to the cycles before it. (a) Monthly sunspot
    number (grey) and its 13-month smoothed series (black) with the 13 test cycles numbered and shaded
    alternately. (b) Rolling origin: for each test cycle (dark), the two preceding cycles are the validation block
    (mid grey) and everything earlier the training block (light grey). (c) Daily F10.7 (grey), its 81-day centred
    mean (black) and the blocks of its three test cycles; radio bursts leave the axis. Data from January 2023
    onwards are a reserve that was never read (hatched).}
    % src: scripts/figures_v2.py fig_data; data/SN_m_tot_V2.0.txt, data/SN_ms_tot_V2.0.txt (lead_curve.load),
    %      data/SW-All.csv (decomp_matrix.load_f107); cycle minima lead_curve.MINIMA; block limits checked against
    %      results/decomp_blocks.csv
    """
    import datetime as dt

    from decomp_matrix import MINIMA, load_f107
    from lead_curve import MINS, RAW, RESERVE, SM

    fig = fs.figure(10.6)
    Lm, Wd = 1.15, 10.55
    yr = lambda i: 1749 + np.asarray(i) / 12  # noqa: E731
    x_end = 2030.0
    tone = fs.BLOCK   # training / validation / test: light to dark blue

    def reserve(ax, label):
        ax.axvspan(2023.0, x_end, facecolor="none", edgecolor=fs.GREY["mid"], hatch="/////", lw=0, zorder=0)
        if label:
            ax.text(2022.0, 0.97, "reserve", transform=ax.get_xaxis_transform(), rotation=90,
                    ha="right", va="top", fontsize=fs.FS_CELL)

    # ---------------- (a) sunspot number
    ax = fs.axes_cm(fig, Lm, 7.20, Wd, 2.95)
    k = np.arange(RESERVE)
    assert len(RAW) == RESERVE and yr(k[-1]) < 2023.0   # nothing from the reserve exists in memory
    for c in range(12, 25):
        if c % 2 == 0:
            ax.axvspan(yr(MINS[c]), yr(MINS[c + 1]), color=fs.SHADE_TEST, lw=0, zorder=0)
        ax.text(yr((MINS[c] + MINS[c + 1]) / 2), 0.985, str(c), transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=fs.FS_CELL)
    ax.plot(yr(k), RAW, color=fs.GREY["light"], lw=0.35, zorder=2)
    ax.plot(yr(k), SM, color=fs.SERIES_DARK, lw=fs.LW_DATA, zorder=3)
    reserve(ax, False)
    ax.set_xlim(1749, x_end)
    ax.set_ylim(0, 440)
    ax.set_yticks([0, 100, 200, 300, 400])
    ax.set_ylabel("Sunspot number")
    ax.tick_params(labelbottom=False)
    fs.panel_label(ax, "a", dx=-1.05)

    # ---------------- (b) rolling origin
    lad = fs.axes_cm(fig, Lm, 4.55, Wd, 2.35, sharex=ax)
    for c in range(12, 25):
        for (a, b), role in (((0, MINS[c - 2]), "train"), ((MINS[c - 2], MINS[c]), "val"), ((MINS[c], MINS[c + 1]), "test")):
            lad.plot([yr(a), yr(b)], [c, c], color=tone[role], lw=3.0, solid_capstyle="butt", zorder=3)
    reserve(lad, True)
    lad.set_ylim(24.8, 11.2)
    lad.set_yticks([12, 16, 20, 24])
    lad.set_ylabel("Test cycle")
    lad.grid(False)
    lad.xaxis.set_major_locator(fs.FixedLocator(np.arange(1750, 2030, 50)))
    lad.xaxis.set_minor_locator(fs.FixedLocator(np.arange(1750, 2031, 10)))
    lad.legend([fs.handle(tone[r], lw=3.0) for r in ("train", "val", "test")], ["training", "validation", "test"],
               loc="upper right", bbox_to_anchor=(0.945, 1.0), handlelength=1.3)
    fs.panel_label(lad, "b", dx=-1.05)

    # ---------------- (c) F10.7
    f, fmins = load_f107()
    d0 = dt.date(*MINIMA[22], 1) - dt.timedelta(days=int(fmins[22]))
    year0 = d0.year + (d0 - dt.date(d0.year, 1, 1)).days / 365.25
    fy = lambda i: year0 + np.asarray(i) / 365.25  # noqa: E731
    n = len(f)
    assert d0 + dt.timedelta(days=n - 1) == dt.date(2022, 12, 31)
    sm = np.full(n, np.nan)
    cs = np.r_[0, np.cumsum(f)]
    sm[40:n - 40] = (cs[81:] - cs[:n - 80]) / 81
    axf = fs.axes_cm(fig, Lm, 1.55, Wd, 2.25)
    for c in (22, 23, 24):
        if c % 2 == 0:
            axf.axvspan(fy(fmins[c]), fy(fmins[c + 1]), color=fs.SHADE_TEST, lw=0, zorder=0)
        axf.text(fy((fmins[c] + fmins[c + 1]) / 2), 0.985, str(c), transform=axf.get_xaxis_transform(), ha="center",
                 va="top", fontsize=fs.FS_CELL)
    axf.plot(fy(np.arange(n)), f, color=fs.GREY["light"], lw=0.3, zorder=2, rasterized=True)
    axf.plot(fy(np.arange(n)), sm, color=fs.SERIES_DARK, lw=fs.LW_DATA, zorder=3)
    reserve(axf, False)
    axf.set_xlim(fy(0) - 1, x_end)
    axf.set_ylim(50, 400)
    axf.set_yticks([100, 200, 300, 400])
    axf.set_ylabel("F10.7 (sfu)")
    axf.tick_params(labelbottom=False)
    fs.panel_label(axf, "c", dx=-1.05)
    ml = fs.axes_cm(fig, Lm, 0.62, Wd, 0.75, sharex=axf)
    for c in (22, 23, 24):
        for (a, b), role in (((0, fmins[c - 1]), "train"), ((fmins[c - 1], fmins[c]), "val"), ((fmins[c], fmins[c + 1]), "test")):
            ml.plot([fy(a), fy(b)], [c, c], color=tone[role], lw=3.0, solid_capstyle="butt", zorder=3)
    reserve(ml, False)
    ml.set_ylim(24.7, 21.3)
    ml.set_yticks([22, 23, 24])
    ml.grid(False)
    ml.xaxis.set_major_locator(fs.FixedLocator(np.arange(1950, 2030, 10)))

    # ---------------- checks
    blocks = {(r["series"], r["cycle"], r["block"]): (int(r["lo"]), int(r["hi"])) for r in read("decomp_blocks.csv")
              if r["where"] == "separate" and float(r["alpha"]) == 1000.0}
    bad = sum(blocks["ssn", str(c), "train"][1] != MINS[c - 2] or blocks["ssn", str(c), "train+val"][1] != MINS[c]
              or blocks["ssn", str(c), "test"][1] != MINS[c + 1] for c in range(12, 25))
    check("fig1 SSN block limits (13 cycles x train/validation/test end) differing from decomp_blocks.csv", bad, 0, 0)
    bad = sum(blocks["f107", str(c), "train"][1] != fmins[c - 1] or blocks["f107", str(c), "train+val"][1] != fmins[c]
              or blocks["f107", str(c), "test"][1] != fmins[c + 1] for c in (22, 23, 24))
    check("fig1 F10.7 block limits (3 cycles) differing from decomp_blocks.csv", bad, 0, 0)
    check("fig1 last month drawn (year) is before the reserve", float(yr(k[-1])) < 2023 and float(fy(n - 1)) < 2023.0, 1, 0)
    return fs.save(fig, OUT, "fig01_data")


# ================================================================ Fig. 3
def refs_tables():
    """(model, L) -> arrays over cycles 12..24 of sse and n, as lead_refs.py builds them."""
    per = defaultdict(dict)
    for r in read("lead_refs.csv"):
        per[(r["model"], int(r["lead"]))][int(r["cycle"])] = (float(r["sse"]), int(r["n"]))
    for r in read("lead_curve.csv"):
        if int(r["lead"]) in HORIZONS and r["model"] in ("AR-A", "AR-B"):
            per[(r["model"], int(r["lead"]))][int(r["cycle"])] = (float(r["sse"]), int(r["n"]))
    for r in read("lead_nets.csv"):
        if int(r["lead"]) in HORIZONS:
            per[(f"{r['model']}-{r['inputs']}", int(r["lead"]))][int(r["cycle"])] = (float(r["sse"]), int(r["n"]))
    return {k: (np.array([v[c][0] for c in CYCLES]), np.array([v[c][1] for c in CYCLES])) for k, v in per.items()
            if len(v) == len(CYCLES)}


def fig_refs():
    r"""Caption draft (paste into LaTeX):

    \caption{At an effective lead of one month the three models have lower error than the McNish--Lincoln
    forecast; from six months on none is distinguishable from it, and the spread between test cycles is wider than
    the difference between models. (a) RMSE ratio of the linear autoregression (AR-B), the LSTM and DLinear, all
    with raw inputs, to the re-implemented McNish--Lincoln forecast of the 13-month smoothed sunspot number at
    four effective leads $L$ (months): one point per test cycle, diamond = ratio pooled over the 13 cycles, bar =
    95\% interval from resampling cycles; labels name the extreme cycles. (b) The per-cycle ratio of AR-B for
    every test cycle and lead. Below 1: lower error than McNish--Lincoln.}
    % src: scripts/figures_v2.py fig_refs; results/lead_refs.csv (mcnish_lincoln_1949), results/lead_curve.csv,
    %      results/lead_nets.csv; intervals recomputed as scripts/lead_refs.py (same seed and draw order) and
    %      checked against results/lead_refs.txt lines 21, 23, 25
    """
    per = refs_tables()
    REF = "mcnish_lincoln_1949"
    order = ["persistence", "climatology_lc", "mcnish_lincoln", "mcnish_lincoln_1949", "analog", "AR-A", "AR-B",
             "LSTM-A", "LSTM-B", "DLinear-A", "DLinear-B"]      # the order of draws in lead_refs.py
    rng = np.random.default_rng(20261208)
    ci = {}
    for m in order:
        if m == REF:
            continue
        for L in HORIZONS:
            idx = rng.integers(0, 13, size=(4000, 13))
            if (m, L) in per:
                sa, sb = per[(m, L)][0], per[(REF, L)][0]
                ci[m, L] = tuple(np.percentile(np.sqrt(sa[idx].sum(1) / sb[idx].sum(1)), [2.5, 97.5]))
    models = (("AR-B", fs.MODEL["AR"], "o"), ("LSTM-B", fs.MODEL["LSTM"], "s"), ("DLinear-B", fs.MODEL["DLinear"], "^"))
    ratio = {(m, L): np.sqrt((per[(m, L)][0] / per[(m, L)][1]) / (per[(REF, L)][0] / per[(REF, L)][1]))
             for m, _, _ in models for L in HORIZONS}
    pooled_r = {(m, L): float(np.sqrt(per[(m, L)][0].sum() / per[(REF, L)][0].sum())) for m, _, _ in models for L in HORIZONS}

    fig = fs.figure(5.9)
    Lm, fw, gap, fh, bot = 1.15, 1.52, 0.14, 4.45, 0.72
    LO3, HI3 = 0.42, 2.5
    lo, hi = 0.5, 2.0
    jit = fs.jitter(13, 0.15)
    for j, L in enumerate(HORIZONS):
        a = fs.axes_cm(fig, Lm + j * (fw + gap), bot, fw, fh)
        fs.ratio_axis(a, LO3, HI3, ticks=(0.5, 0.7, 1, 1.4, 2), labels=j == 0)
        allr = np.concatenate([ratio[m, L] for m, _, _ in models])
        assert allr.min() > LO3 and allr.max() < HI3
        for i, (m, col, mk) in enumerate(models):
            r = ratio[m, L]
            a.plot(i - 0.13 + jit, r, ls="none", marker=mk, ms=fs.MS_CYCLE + (0.5 if mk != "o" else 0), mfc=col, mec="white", mew=0.25,
                   alpha=fs.A_POINT, zorder=3)
            fs.pooled_mark(a, i + 0.30, pooled_r[m, L], *ci[m, L], col, ms=fs.MS_AGG - 0.5)
            for kk in (int(np.argmin(r)), int(np.argmax(r))):   # the extreme cycle of each model, by number
                if r[kk] in (allr.min(), allr.max()):
                    a.annotate(str(CYCLES[kk]), xy=(i - 0.13 + jit[kk], r[kk]), xytext=(0, 3.5 if r[kk] > 1 else -3.5),
                               textcoords="offset points", ha="center", va="bottom" if r[kk] > 1 else "top",
                               fontsize=fs.FS_CELL)
        a.set_xlim(-0.55, 2.65)
        a.set_xticks([])
        fs.facet_header(a, f"$L = {L}$")
        if j == 0:
            a.set_ylabel("RMSE ratio to McNish--Lincoln")
            fs.panel_label(a, "a", dx=-1.05)
    fig.legend([fs.handle(c, marker=mk, ls="none", ms=3.4, mec="white") for _, c, mk in models]
               + [fs.handle(fs.GREY["dark"], marker="D", ls="none", ms=fs.MS_AGG - 0.5, mec="white")],
               ["AR-B", "LSTM-B", "DLinear-B", "pooled, 95\\% interval"], loc="lower left",
               bbox_to_anchor=((Lm - 0.1) / 12, 0.05 / 5.9), ncol=4, handletextpad=0.1, columnspacing=0.9, borderaxespad=0)
    # ---------------- (b) AR-B / ML, every cycle and lead
    mx = fs.axes_cm(fig, 8.75, bot, 2.95, fh)
    fs.matrix_axes(mx, 4, 13)
    M = np.stack([ratio["AR-B", L] for L in HORIZONS], 1)
    fs.heat(mx, M)
    mx.set_yticks(np.arange(13) + 0.5)
    mx.set_yticklabels([str(c) for c in CYCLES])
    mx.set_ylabel("Test cycle")
    mx.xaxis.tick_top()
    mx.set_xticks(np.arange(4) + 0.5)
    mx.set_xticklabels([f"${L}$" for L in HORIZONS])
    mx.tick_params(pad=1.5)
    mx.text(-0.1, -0.33, "$L$", ha="right", va="center", fontsize=fs.FS_TICK)
    fs.panel_label(mx, "b", dx=-0.95, dy=0.35)

    # ---------------- checks against lead_refs.txt (first block = against mcnish_lincoln_1949)
    txt = (RES / "lead_refs.txt").read_text().split("Per cycle against mcnish_lincoln_1949")[1].split("Per cycle against")[0]
    worst, wins_bad = 0.0, 0
    for m, label in (("AR-B", "AR-B (lead_curve)"), ("LSTM-B", "LSTM-B"), ("DLinear-B", "DLinear-B")):
        line = next(ln for ln in txt.splitlines() if ln.startswith(label))
        cells = re.findall(r"(\d+)/13\s+([\d.]+)\s+p=[\d.]+\s+([\d.]+)\[\s*([\d.]+),\s*([\d.]+)\]", line)
        assert len(cells) == 4, line
        for L, (w, med, r, lo_, hi_) in zip(HORIZONS, cells):
            wins_bad += int(np.sum(ratio[m, L] < 1)) != int(w)
            worst = max(worst, abs(np.median(ratio[m, L]) - float(med)), abs(pooled_r[m, L] - float(r)),
                        abs(ci[m, L][0] - float(lo_)), abs(ci[m, L][1] - float(hi_)))
    check("fig3 pooled ratio, median and 95% interval vs lead_refs.txt (3 models x 4 leads), max abs diff", worst, 0.0, 0.00501)
    check("fig3 cycles won vs lead_refs.txt, cells that differ", wins_bad, 0, 0)
    check("fig3 headline: cycles in which AR-B beats McNish-Lincoln at L=1", int(np.sum(ratio["AR-B", 1] < 1)), 10, 0)
    models3 = ("AR-B", "LSTM-B", "DLinear-B")
    check("fig3 caption: models whose 95% interval lies below 1 at L=1", sum(ci[m, 1][1] < 1 for m in models3), 3, 0)
    check("fig3 caption: (model, lead) pairs with L>=6 whose 95% interval excludes 1",
          sum(not (ci[m, L][0] <= 1 <= ci[m, L][1]) for m in models3 for L in HORIZONS[1:]), 0, 0)
    return fs.save(fig, OUT, "fig10_refs")


# ================================================================ Fig. 7
def fig_controls():
    r"""Caption draft (paste into LaTeX):

    \caption{The gain of the global decomposition is as large on series in which there is nothing more to
    learn: it is produced by the decomposition, not by the Sun. RMSE ratio to no decomposition for the global and
    the causal expanding-window decomposition at four horizons $h$ (months): the sunspot number (diamond), 20
    phase-randomised surrogates of it (grey points), an AR(1) series (square) and white noise (circle). Ridge
    regression with modes and raw series as inputs, $\alpha=1000$; below 1 means lower apparent error than without
    decomposition.}
    % src: scripts/figures_v2.py fig_controls; results/decomp_inference.csv (series ssn, ar1, wn, surr00..19;
    %      alpha 1000; use modes_plus_raw), checked against results/decomp_summary.txt (controls table)
    """
    rows = inference()
    WH = ("global", "causal_expand")
    val = lambda s, w, h: float(inf_cell(rows, series=s, where=w, alpha=1000.0, use=USE_MAIN, lead=h)["ratio"])  # noqa: E731
    surr = [f"surr{i:02d}" for i in range(20)]
    fig = fs.figure(4.75)
    Lm, gap = 1.45, 0.22
    fw = (10.27 - 3 * gap) / 4
    lo, hi = 0.08, 2.0
    jit = fs.jitter(20, 0.2)
    GX = 1.35   # distance between the two groups
    for j, h in enumerate(HORIZONS):
        a = fs.axes_cm(fig, Lm + j * (fw + gap), 1.05, fw, 3.05)
        fs.ratio_axis(a, lo, hi, ticks=(0.125, 0.25, 0.5, 1, 2), labels=j == 0)
        a.set_xlim(-0.6, GX + 0.6)
        a.set_xticks([0, GX])
        a.tick_params(axis="x", length=0, pad=3)
        a.set_xticklabels(["global", "causal"])
        for i, w in zip((0, GX), WH):
            s_ = np.array([val(k, w, h) for k in surr])
            assert min(s_.min(), val("ar1", w, h), val("wn", w, h), val("ssn", w, h)) > lo
            a.plot(i - 0.12 + jit, s_, ls="none", marker="o", ms=fs.MS_CYCLE, mfc=fs.GREY["control"], mec="white",
                   mew=0.25, alpha=fs.A_POINT, zorder=3)
            a.plot([i + 0.26], [val("ar1", w, h)], ls="none", marker="s", ms=3.6, mfc="white", mec=fs.GREY["dark"], mew=0.8, zorder=4)
            a.plot([i + 0.42], [val("wn", w, h)], ls="none", marker="o", ms=3.8, mfc="white", mec=fs.GREY["dark"], mew=0.8, zorder=4)
            a.plot([i - 0.42], [val("ssn", w, h)], ls="none", marker="D", ms=fs.MS_AGG, mfc=fs.REGIME[w], mec="white",
                   mew=fs.MEW_AGG, zorder=5)
        fs.facet_header(a, f"$h = {h}$")
        if j == 0:
            a.set_ylabel("RMSE ratio to\nno decomposition", linespacing=1.1)
    fig.legend([fs.handle(fs.REGIME["global"], marker="D", ls="none", ms=4.5, mec="white"),
                fs.handle(fs.GREY["control"], marker="o", ls="none", ms=fs.MS_CYCLE, alpha=fs.A_POINT),
                fs.handle(fs.GREY["dark"], marker="s", ls="none", ms=3.6, mfc="white"),
                fs.handle(fs.GREY["dark"], marker="o", ls="none", ms=3.8, mfc="white")],
               ["sunspot number", "20 surrogates", "AR(1)", "white noise"], loc="lower left",
               bbox_to_anchor=((Lm - 0.1) / 12, 0.08 / 4.75), ncol=4, handletextpad=0.1, columnspacing=1.0, borderaxespad=0)

    # ---------------- checks against decomp_summary.txt (controls table: median [min, max] of the surrogates)
    txt = (RES / "decomp_summary.txt").read_text().splitlines()
    worst = 0.0
    for w in WH:
        for s_name in ("surrogates", "ar1", "wn"):
            line = next(ln for ln in txt if re.match(rf"\s*{w}\s+{USE_MAIN}\s+{s_name}\s", ln))
            if s_name == "surrogates":
                cells = re.findall(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", line)
                for h, (med, mn, mxv) in zip(HORIZONS, cells):
                    s_ = np.array([val(k, w, h) for k in surr])
                    worst = max(worst, abs(np.median(s_) - float(med)), abs(s_.min() - float(mn)), abs(s_.max() - float(mxv)))
            else:
                for h, v in zip(HORIZONS, line.split()[3:7]):
                    worst = max(worst, abs(val(s_name, w, h) - float(v)))
    check("fig7 surrogates (median, min, max), AR(1), white noise vs decomp_summary.txt (modes + raw), max abs diff", worst, 0.0, 0.00501)
    check("fig7 headline: global, SSN, h=1", round(val("ssn", "global", 1), 3), 0.121, 0)
    check("fig7 headline: global, AR(1), h=6", round(val("ar1", "global", 6), 2), 0.31, 0)
    return fs.save(fig, OUT, "fig06_controls")


# ================================================================ Fig. 8
def fig_matrix():
    r"""Caption draft (paste into LaTeX):

    \caption{The pattern does not depend on the choices of the experiment: every cell of the global regime is
    below 1, and the causal regimes stay close to 1 or above it. (a) Ridge regression: RMSE ratio to no
    decomposition, pooled over the 13 test cycles, by regime and use of the modes (rows; the main use, modes + raw,
    first) and by $\alpha$ and horizon $h$ in months (columns). (b) LSTM and DLinear at $\alpha=1000$, by use of
    the modes (rows) and by regime and horizon (columns). Colour follows the logarithm of the ratio and saturates
    at 1/4 and 4.}
    % src: scripts/figures_v2.py fig_matrix; results/decomp_inference.csv (series ssn; uses mode_sum,
    %      modes_plus_raw, all_modes_direct), results/decomp_nets_{LSTM,DLinear}_inference.csv
    """
    rows = inference()
    alphas = (200.0, 1000.0, 5000.0)
    fig = fs.figure(10.8)
    H = 10.8
    # ---------------- ridge: 12 rows (regime x use) by 12 columns (alpha x h)
    x_lab, cw, ch, ggap, rgap = 2.75, 0.725, 0.40, 0.16, 0.10
    top = H - 1.0
    width = 12 * cw + 2 * ggap
    height = 12 * ch + 3 * rgap
    ax = fs.axes_cm(fig, x_lab, top - height, width, height)
    ax.set_xlim(0, width / cw)
    ax.set_ylim(height / ch, 0)
    ax.grid(False)
    ax.axis("off")
    M = {}
    for i, w in enumerate(REGIMES):
        y0 = i * (3 + rgap / ch)
        for u_i, u in enumerate(USES):
            ax.text(-0.12, y0 + u_i + 0.53, USE_NAME[u], ha="right", va="center", fontsize=fs.FS_TICK)
        ax.add_patch(Rectangle((-2.72, y0 + 0.04), 0.14, 2.92, fc=fs.REGIME[w], lw=0, clip_on=False))
        ax.text(-3.2, y0 + 1.5, TICK_NAME[w].replace(", ", ",\n"), ha="center", va="center", rotation=90,
                fontsize=fs.FS_TICK, linespacing=1.05)
        for g, al in enumerate(alphas):
            x0 = g * (4 + ggap / cw)
            blk = np.array([[float(inf_cell(rows, series="ssn", where=w, alpha=al, use=u, lead=h)["ratio"])
                             for h in HORIZONS] for u in USES])
            M[w, al] = blk
            fs.heat(ax, blk, x0=x0, y0=y0)
            if i == 0:
                ax.text(x0 + 2, -1.08, f"$\\alpha = {al:.0f}$", ha="center", va="bottom", fontsize=fs.FS_TICK)
                for k, h in enumerate(HORIZONS):
                    ax.text(x0 + k + 0.5, -0.18, f"${h}$", ha="center", va="bottom", fontsize=fs.FS_TICK)
    ax.text(-0.12, -0.18, "$h$", ha="right", va="bottom", fontsize=fs.FS_TICK)
    fig.text(0.1 / 12, (top + 0.55) / H, "(a)", fontsize=fs.FS_PANEL, ha="left", va="bottom")
    fig.text(0.75 / 12, (top + 0.55) / H, "ridge regression", fontsize=fs.FS_TICK, ha="left", va="bottom")
    # ---------------- networks: 5 rows (model x use) by 16 columns (regime x h), alpha = 1000
    nets = {m: inference(f"decomp_nets_{m}_inference.csv") for m in ("LSTM", "DLinear")}
    nrows = (("LSTM", "mode_sum"), ("LSTM", "modes_channels"), ("DLinear", "modes_plus_raw"), ("DLinear", "mode_sum"),
             ("DLinear", "modes_channels"))
    cw2, g2 = 0.535, 0.13
    width2 = 16 * cw2 + 3 * g2
    top2 = top - height - 1.45
    h2 = 5 * ch + rgap
    bx = fs.axes_cm(fig, x_lab, top2 - h2, width2, h2)
    bx.set_xlim(0, width2 / cw2)
    bx.set_ylim(h2 / ch, 0)
    bx.axis("off")
    N = {}
    for r_i, (m, u) in enumerate(nrows):
        y = r_i + (rgap / ch if m == "DLinear" else 0)
        bx.text(-0.15, y + 0.53, USE_NAME[u], ha="right", va="center", fontsize=fs.FS_TICK)
        for g, w in enumerate(REGIMES):
            x0 = g * (4 + g2 / cw2)
            v = np.array([[float(inf_cell(nets[m], series="ssn", where=w, alpha=1000.0, use=u, lead=h)["ratio"]) for h in HORIZONS]])
            N[m, u, w] = v[0]
            fs.heat(bx, v, x0=x0, y0=y)
            if r_i == 0:
                bx.add_patch(Rectangle((x0 + 0.03, -1.22), 3.94, 0.16, fc=fs.REGIME[w], lw=0, clip_on=False))
                bx.text(x0 + 2, -1.32, TICK_NAME[w], ha="center", va="bottom", fontsize=fs.FS_TICK)
                for k, h in enumerate(HORIZONS):
                    bx.text(x0 + k + 0.5, -0.18, f"${h}$", ha="center", va="bottom", fontsize=fs.FS_TICK)
    for m, y in (("LSTM", 1.0), ("DLinear", 2 + rgap / ch + 1.5)):
        bx.text(-3.95, y, m, ha="center", va="center", rotation=90, fontsize=fs.FS_TICK)
        bx.add_patch(Rectangle((-3.65, y - (1.0 if m == "LSTM" else 1.5) + 0.04), 0.16, (2 if m == "LSTM" else 3) - 0.08,
                               fc=fs.MODEL[m], lw=0, clip_on=False))
    bx.text(-0.15, -0.18, "$h$", ha="right", va="bottom", fontsize=fs.FS_TICK)
    fig.text(0.1 / 12, (top2 + 0.78) / H, "(b)", fontsize=fs.FS_PANEL, ha="left", va="bottom")
    fig.text(0.75 / 12, (top2 + 0.78) / H, "networks, $\\alpha = 1000$", fontsize=fs.FS_TICK, ha="left", va="bottom")
    cb = fs.axes_cm(fig, x_lab + 2.2, 0.80, 4.6, 0.2)
    fs.ratio_colorbar(cb, "RMSE ratio to no decomposition")

    # ---------------- checks: the headline cells and the sign pattern claimed in the text
    assert USES[0] == "modes_plus_raw" and USES[1] == "mode_sum"
    check("fig8 global, alpha 1000, modes + raw, h=1", round(float(M["global", 1000.0][0, 0]), 3), 0.121, 0)
    check("fig8 causal expanding, alpha 1000, modes + raw, h=1", round(float(M["causal_expand", 1000.0][0, 0]), 3), 0.996, 0)
    check("fig8 global, alpha 1000, per-mode sum, h=1", round(float(M["global", 1000.0][1, 0]), 3), 0.496, 0)
    check("fig8 causal expanding, alpha 1000, per-mode sum, h=1", round(float(M["causal_expand", 1000.0][1, 0]), 3), 1.094, 0)
    check("fig8 separate, alpha 1000, per-mode sum, h=1", round(float(M["separate", 1000.0][1, 0]), 3), 0.520, 0)
    check("fig8 global cells (3 alpha x 3 uses x 4 h) below 1", int(sum((M["global", a] < 1).sum() for a in alphas)), 36, 0)
    n_caus = int(sum((M[w, a] < 1).sum() for w in ("causal_fixed", "causal_expand") for a in alphas))
    print(f"fig8: causal cells below 1 (ridge): {n_caus} of 72; largest ridge ratio "
          f"{max(v.max() for v in M.values()):.1f}; largest network ratio {max(v.max() for v in N.values()):.1f}")
    return fs.save(fig, OUT, "fig07_matrix")


# ================================================================ Fig. 5
def fig_modes():
    r"""Caption draft (paste into LaTeX):

    \caption{Each mode of a global decomposition is a two-sided filter, so the features available at a forecast
    origin depend on samples that come after it. (a) Monthly sunspot number (grey) around an origin $t$ in Cycle 20
    and the first mode from three decompositions: global (solid orange), global after every sample later than $t$
    is replaced by noise (dashed orange), and causal expanding-window, which ends at $t$ (blue). (b) Absolute
    change of each global mode inside the window of lagged features that ends at $t$ when the future is replaced;
    the largest change is 36.53, and the causal modes do not change. (c) Impulse responses of the four global modes
    against the offset in months; the shaded half acts on future samples. (d) Share of squared weight on future
    samples for three values of $\alpha$ (modes 1--4, dark to light); the dashed line is the limit of a symmetric
    filter with no weight at lag 0, and the share approaches it as $\alpha$ grows because the weight at lag 0
    shrinks.}
    % src: scripts/figures_v2.py fig_modes; results/fig_modes.npz (scripts/fig_modes_data.py, reproduces
    %      results/decomp_diag.txt line 4); results/filter_weights.npz, checked against decomp_diag.txt lines 10-12
    """
    d = np.load(RES / "fig_modes.npz")
    fw = np.load(RES / "filter_weights.npz")
    t, P = int(d["t"]), int(d["p"])
    yr = lambda i: 1749 + (np.asarray(i) + 0.5) / 12  # noqa: E731
    g, g2, ca, x, x2 = d["global_modes"], d["global_noise_modes"], d["causal_modes"], d["x"], d["x_noise"]
    lo, hi = t - P, t + 60
    fig = fs.figure(9.4)
    Lm, Wd = 1.15, 10.55
    ax = fs.axes_cm(fig, Lm, 5.55, Wd, 3.05)
    k = np.arange(lo, hi + 1)
    ax.axvspan(yr(t), yr(hi + 1), color=fs.SHADE, lw=0, zorder=0)
    ax.plot(yr(k), x[k], color=fs.GREY["light"], lw=0.45, zorder=2)
    kc = np.arange(lo, t + 1)
    ax.plot(yr(k), g2[0, k], color=fs.REGIME["global"], lw=fs.LW_DATA, ls=(0, (3.2, 1.6)), zorder=4)
    ax.plot(yr(k), g[0, k], color=fs.REGIME["global"], lw=fs.LW_MAIN, zorder=5)
    ax.plot(yr(kc), ca[0, kc], color=fs.REGIME["causal_expand"], lw=fs.LW_MAIN, zorder=6)
    ax.axvline(yr(t), color=fs.INK, lw=0.6, zorder=3)
    ax.text(yr(t) + 0.12, 0.96, "origin $t$", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=fs.FS_TICK)
    ax.set_xlim(yr(lo), yr(hi))
    ax.set_ylim(0, 380)
    ax.set_yticks([0, 100, 200, 300])
    assert np.nanmax(x[k]) < 380 and np.nanmax(g[0, k]) < 380   # nothing is cut by the axis
    ax.set_ylabel("Sunspot number")
    ax.tick_params(labelbottom=False)
    ax.legend([fs.handle(fs.REGIME["global"], lw=fs.LW_MAIN), fs.handle(fs.REGIME["global"], ls=(0, (3.2, 1.6))),
               fs.handle(fs.REGIME["causal_expand"], lw=fs.LW_MAIN)],
              ["global", "global, future replaced", "causal, expanding"], loc="lower left",
              bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.8, borderaxespad=0.1, title="mode 1 only:",
              title_fontsize=fs.FS_TICK, alignment="left")
    fs.panel_label(ax, "a", dx=-1.05)
    # (b) change of each mode inside the feature window
    st = fs.axes_cm(fig, Lm, 3.95, Wd, 1.35, sharex=ax)
    st.axvspan(yr(t), yr(hi + 1), color=fs.SHADE, lw=0, zorder=0)
    tones = ("#222222", "#5A5A5A", "#8A8A8A", "#B4B4B4")
    kw_ = np.arange(t - P + 1, t + 1)
    diff = np.abs(g[:, kw_] - g2[:, kw_])
    mm, mt = int(d["max_mode"]), int(d["max_time"])
    greys = iter(("#6E6E6E", "#989898", "#BEBEBE"))     # the mode with the largest change in ink, the others in greys
    col_b = {m: (fs.INK if m == mm else next(greys)) for m in range(4)}
    for m in sorted(range(4), key=lambda m: m == mm):
        st.plot(yr(kw_), diff[m], color=col_b[m], lw=1.0 if m == mm else 0.6, zorder=4 if m == mm else 3)
    for m, y_lab in zip(np.argsort(-diff[:, -1]), (33.0, 23.5, 14.0, 4.0)):   # direct labels at the right end, fanned out
        st.plot([yr(t), yr(t + 5)], [diff[m, -1], y_lab], color=col_b[m], lw=0.5, zorder=4, solid_capstyle="butt")
        st.text(yr(t + 5.6), y_lab, f"mode {m + 1}", ha="left", va="center", fontsize=fs.FS_CELL)
    st.plot([yr(mt)], [diff[mm, mt - kw_[0]]], "o", ms=3.6, mfc=fs.INK, mec="white", mew=0.5, zorder=6)
    st.annotate(f"{float(d['max_change']):.2f} (mode {mm + 1})", xy=(yr(mt), diff[mm, mt - kw_[0]]), xytext=(5, -1),
                textcoords="offset points", ha="left", va="center", fontsize=fs.FS_TICK,
                bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.9))
    st.axvline(yr(t), color=fs.INK, lw=0.6, zorder=3)
    st.set_ylim(0, 42)
    st.set_yticks([0, 20, 40])
    st.set_ylabel("$|$change$|$")
    st.xaxis.set_major_locator(fs.FixedLocator(np.arange(1955, 1975, 2)))
    st.xaxis.set_major_formatter(fs.FuncFormatter(lambda v, _p: f"{v:.0f}"))
    fs.panel_label(st, "b", dx=-1.05, dy=-0.1)
    # (c) impulse responses, alpha = 1000
    off, C = fw["offsets"], fw["a1000"]
    share = {a: np.array([np.sum(fw[f"a{a}"][m][off > 0] ** 2) / np.sum(fw[f"a{a}"][m] ** 2) for m in range(4)])
             for a in (200, 1000, 5000)}
    tw, tg = 1.62, 0.2
    sel = np.abs(off) <= 36
    for m in range(4):
        a = fs.axes_cm(fig, Lm + m * (tw + tg), 0.95, tw, 1.75)
        a.axvspan(0, 36, color=fs.SHADE, lw=0, zorder=0)
        a.fill_between(off[sel], 0, C[m][sel], color=tones[1], lw=0, alpha=0.35, zorder=2)
        a.plot(off[sel], C[m][sel], color=fs.INK, lw=0.7, zorder=3)
        a.axhline(0, color=fs.INK, lw=0.4, zorder=1)
        a.set_xlim(-36, 36)
        a.set_xticks([-24, 0, 24])
        a.set_xticklabels(["$-24$", "$0$", "$24$"])
        lim = np.abs(C[:, sel]).max() * 1.08
        a.set_ylim(-lim * 0.92, lim)
        a.set_yticks([0])
        a.tick_params(labelleft=m == 0)
        a.grid(False)
        fs.facet_header(a, f"mode {m + 1}")
        if m == 0:
            a.set_ylabel("Weight")
            fs.panel_label(a, "c", dx=-1.05)
    fig.text((Lm + 2 * tw + 1.5 * tg) / 12, 0.12 / 9.4, "Offset (months)", ha="center", va="bottom", fontsize=fs.FS_LABEL)
    # (d) future share by alpha and mode
    x_d = Lm + 4 * (tw + tg) + 1.05
    c = fs.axes_cm(fig, x_d, 0.95, 12 - 0.3 - x_d, 1.75)
    c.axhline(0.5, color=fs.INK, lw=0.5, ls=(0, (3.2, 1.6)), zorder=1)
    for i, a_ in enumerate((200, 1000, 5000)):
        for m in range(4):
            c.plot([i + (m - 1.5) * 0.16], [share[a_][m]], "o", ms=3.4, mfc=tones[m], mec="white", mew=0.3, zorder=3)
    c.set_xlim(-0.55, 2.55)
    c.set_xticks([0, 1, 2])
    c.set_xticklabels(["200", "1000", "5000"])
    c.set_ylim(0, 0.56)
    c.set_yticks([0, 0.25, 0.5])
    c.set_yticklabels(["0", "0.25", "0.5"])
    c.set_xlabel("$\\alpha$")
    c.set_ylabel("Future share")
    fs.panel_label(c, "d", dx=-1.0)

    # ---------------- checks
    line = next(ln for ln in (RES / "decomp_diag.txt").read_text().splitlines() if re.match(r"\s*global\s+max", ln))
    check("fig5 largest change of a global mode feature vs decomp_diag.txt", float(d["max_change"]), float(line.split("=")[1]), 0.005)
    check("fig5 largest change as recomputed from the plotted curves", float(diff.max()), float(d["max_change"]), 1e-9)
    worst = 0.0
    for a_ in (200, 1000, 5000):
        line = next(ln for ln in (RES / "decomp_diag.txt").read_text().splitlines() if re.match(rf"\s*alpha\s+{a_}:", ln))
        vals = [float(v) for v in re.findall(r"future ([\d.]+)", line)]
        assert len(vals) == 4
        worst = max(worst, max(abs(share[a_][m] - vals[m]) for m in range(4)))
    check("fig5 future share of squared weight vs decomp_diag.txt (3 alpha x 4 modes), max abs diff", worst, 0.0, 0.00501)
    check("fig5 mode with the largest change (caption and label: mode 3)", mm + 1, 3, 0)
    check("fig5 month of the largest change relative to the origin (caption: -113)", mt - t, -113, 0)
    for m, v in enumerate((12.3, 12.4, 13.0, 2.4)):
        check(f"fig5 caption: change of mode {m + 1} at t", round(float(abs(g[m, t] - g2[m, t])), 1), v, 0)
    w0 = {(int(a_), int(m_)): float(z_) for a_, m_, z_ in re.findall(r"alpha\s+(\d+) mode (\d): future share [\d.]+\s+zero-lag share ([\d.]+)",
                                                                      (RES / "filter_weights.txt").read_text())}
    assert len(w0) == 12
    check("fig5 (d) caption: future share vs (1 - zero-lag share)/2 from filter_weights.txt (12 values), max abs diff",
          max(abs(share[a_][m] - (1 - w0[a_, m]) / 2) for a_ in (200, 1000, 5000) for m in range(4)), 0.0, 0.002)
    print(f"fig5: change of the global modes AT the origin t (modes 1-4): {np.round(d['change_at_t'], 2)}; the 36.53 of "
          f"the diagnostic is mode {mm + 1} at t{mt - t:+d} months")
    return fs.save(fig, OUT, "fig04_modes")


# ================================================================ Fig. 9
def fig_instab():
    r"""Caption draft (paste into LaTeX):

    \caption{Decomposing the test block on its own is unstable: when its modes settle on other periods than in
    the fitting block, the forecast diverges. (a) Per-cycle RMSE ratio to no decomposition in the separate-block
    regime with the modes alone as inputs, by test cycle and horizon $h$ in months; colour as in
    Fig.~\ref{fig:matrix}. (b) Centre periods of the four modes in the fitting block (open) and in the test block
    (filled) of each test cycle, modes 1--4 from dark to light; the band marks 11 years. (c) Cycle 12, $h=1$:
    observed monthly sunspot number (black) and the forecast (orange), whose RMSE is 247.1 against 20.8 without
    decomposition at the same ridge penalty.}
    % src: scripts/figures_v2.py fig_instab; results/decomp_pred/ssn_separate_a1000_c*.npz and ssn_none_a0_c*.npz
    %      (h*|all_modes_direct|float32), checked against decomp_inference.csv and decomp_summary.txt;
    %      results/decomp_nets_blocks.csv and results/separate_block_check.txt (periods, counterfactual RMSE)
    """
    sse, sse0, keep = {}, {}, {}
    for c in CYCLES:
        d = np.load(RES / "decomp_pred" / f"ssn_separate_a1000_c{c}.npz")
        d0 = np.load(RES / "decomp_pred" / f"ssn_none_a0_c{c}.npz")
        assert np.array_equal(d["tau"], d0["tau"])
        for h in HORIZONS:
            p = d[f"h{h}|all_modes_direct|float32"].astype(float)
            sse[c, h] = float(np.sum((p - d["y"]) ** 2))
            sse0[c, h] = float(np.sum((d0[f"h{h}|direct|float32"].astype(float) - d0["y"]) ** 2))
            if c == 12 and h == 1:
                keep = dict(tau=d["tau"], y=d["y"], p=p, p0=d0["h1|direct|float32"].astype(float))
    M = np.array([[np.sqrt(sse[c, h] / sse0[c, h]) for h in HORIZONS] for c in CYCLES])
    fig = fs.figure(7.3)
    mx = fs.axes_cm(fig, 1.05, 0.55, 2.9, 5.95)
    fs.matrix_axes(mx, 4, 13)
    fs.heat(mx, M)
    mx.set_yticks(np.arange(13) + 0.5)
    mx.set_yticklabels([str(c) for c in CYCLES])
    mx.set_ylabel("Test cycle")
    mx.xaxis.tick_top()
    mx.set_xticks(np.arange(4) + 0.5)
    mx.set_xticklabels([f"${h}$" for h in HORIZONS])
    mx.tick_params(pad=1.5)
    mx.text(-0.1, -0.28, "$h$", ha="right", va="center", fontsize=fs.FS_TICK)
    fs.panel_label(mx, "a", dx=-0.95, dy=0.35)
    # (b) centre periods by block
    blk = {(r["cycle"], r["block"]): [float(r[f"period{k}"]) for k in range(4)] for r in read("decomp_nets_blocks.csv")
           if r["where"] == "separate"}
    bx = fs.axes_cm(fig, 5.35, 3.95, 6.35, 2.75)
    tones = ("#222222", "#5A5A5A", "#8A8A8A", "#B4B4B4")
    bx.axhspan(120, 145, color=fs.SHADE, lw=0, zorder=0)
    bx.text(24.75, 160, "11 yr", ha="right", va="bottom", fontsize=fs.FS_CELL)
    for c in CYCLES:
        for k in range(4):
            bx.plot([c - 0.17], [blk[str(c), "train+val"][k]], "o", ms=3.2, mfc="white", mec=tones[k], mew=0.8, zorder=3)
            bx.plot([c + 0.17], [blk[str(c), "test"][k]], "o", ms=3.4, mfc=tones[k], mec="white", mew=0.3, zorder=4)
    bx.set_yscale("log")
    bx.set_ylim(1.8, 12000)
    bx.yaxis.set_major_locator(fs.FixedLocator([3, 10, 100, 1000, 10000]))
    bx.yaxis.set_minor_locator(fs.NullLocator())
    bx.yaxis.set_major_formatter(fs.FuncFormatter(lambda v, _p: f"{v:g}"))
    bx.set_xlim(11.4, 24.9)
    bx.set_xticks(list(CYCLES))
    bx.set_xlabel("Test cycle")
    bx.set_ylabel("Period (months)")
    for k, f_ in enumerate((1.0, 1.0, 1.25, 0.8)):   # mode numbers at the right; 3 and 4 nudged apart
        bx.text(24.95, blk["24", "test"][k] * f_, f"{k + 1}", ha="left", va="center", fontsize=fs.FS_CELL, clip_on=False)
    bx.legend([fs.handle(tones[0], marker="o", ls="none", ms=3.2, mfc="white"), fs.handle(tones[0], marker="o", ls="none", ms=3.4)],
              ["fitting block", "test block"], loc="upper right", bbox_to_anchor=(1.0, 1.04), ncol=2, handletextpad=0.1,
              columnspacing=1.0)
    fs.panel_label(bx, "b", dx=-1.25)
    # (c) cycle 12, h = 1
    cx = fs.axes_cm(fig, 5.35, 0.62, 6.35, 2.2)
    yrs = 1749 + (keep["tau"] + 0.5) / 12
    cx.plot(yrs, keep["y"], color=fs.INK, lw=0.45, zorder=4)
    cx.plot(yrs, keep["y"], "o", ms=1.8, mfc=fs.INK, mec="white", mew=0.2, zorder=5)
    cx.plot(yrs, keep["p"], color=fs.REGIME["separate"], lw=fs.LW_DATA, zorder=3)
    big = float(np.max(np.abs(keep["p"])))
    assert np.abs(keep["p"]).max() < 400 and keep["y"].max() < 400   # the whole forecast fits: no cut of the axis
    cx.set_ylim(-400, 400)
    cx.set_yticks([-400, -200, 0, 200, 400])
    cx.set_yticklabels(["$-400$", "$-200$", "0", "200", "400"])
    cx.axhline(0, color=fs.INK, lw=0.4, zorder=1)
    cx.set_xlim(yrs[0] - 0.15, yrs[-1] + 0.15)
    cx.xaxis.set_major_locator(fs.FixedLocator(np.arange(1880, 1892, 2)))
    cx.xaxis.set_major_formatter(fs.FuncFormatter(lambda v, _p: f"{v:.0f}"))
    cx.set_ylabel("Sunspot number")
    cx.text(1883.4, 385, "Cycle 12, $h = 1$", ha="center", va="top", fontsize=fs.FS_TICK)
    cx.text(1884.8, -390, "separate blocks, modes only", ha="center", va="bottom", fontsize=fs.FS_TICK)
    cx.text(1885.0, 178, "observed", ha="left", va="bottom", fontsize=fs.FS_TICK)
    fs.panel_label(cx, "c", dx=-1.25)

    # ---------------- checks
    rows = inference()
    worst = max(abs(np.sqrt(sum(sse[c, h] for c in CYCLES) / sum(sse0[c, h] for c in CYCLES))
                    - float(inf_cell(rows, series="ssn", where="separate", alpha=1000.0, use="all_modes_direct", lead=h)["ratio"]))
                for h in HORIZONS)
    check("fig9 pooled ratio (separate, modes only) from per-cycle predictions vs decomp_inference.csv, max abs diff", worst, 0.0, 0.001)
    line = next(ln for ln in (RES / "decomp_summary.txt").read_text().splitlines()
                if re.match(r"\s*separate\s+1000\s+all_modes_direct\s+\d+/13\s", ln))
    cells = re.findall(r"(\d+)/13\s+(\d\.\d\d)", line)[:4]
    bad = sum(int(w) != int(np.sum(M[:, j] < 1)) or abs(round(float(np.median(M[:, j])), 2) - float(med)) > 1e-9
              for j, (w, med) in enumerate(cells))
    check("fig9 cycles won and median per-cycle ratio vs decomp_summary.txt, cells that differ", bad, 0, 0)
    chk = (RES / "separate_block_check.txt").read_text()
    per12 = [float(v) for v in re.search(r"c12 test\s+\[.*?periods\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", chk).groups()]
    check("fig9 Cycle 12 test-block periods vs separate_block_check.txt, max abs diff",
          max(abs(a - b) for a, b in zip(blk["12", "test"], per12)), 0.0, 0.05)
    own = float(re.search(r"cycle 12 h=1:.*?saved ([\d.]+)", chk).group(1))
    rm = float(np.sqrt(sse[12, 1] / len(keep["y"])))
    check("fig9 Cycle 12, h=1 RMSE of the plotted forecast vs separate_block_check.txt", round(rm, 2), own, 0.005)
    # caption numbers come from the counterfactual runs (fixed p = 24, third ridge penalty): 247.1, 20.8, 7.8
    cf = chk.split("separate_block_counterfactual.py 1000 12")[1]
    none_l = [float(v) for v in re.search(r"h= 1 none: test RMSE by lambda((?:\s+[\d.]+)+)", cf).group(1).split()]
    amd = [[float(v) for v in m.split()] for m in re.findall(r"all_modes_direct\s+h= 1 test RMSE by lambda((?:\s+[\d.]+)+)", cf)]
    check("fig9 caption: as-run RMSE (counterfactual table, penalty 3)", amd[0][2], 247.1, 0)
    check("fig9 caption: no decomposition, same penalty", none_l[2], 20.8, 0)
    check("fig9 caption: test block extended by 456 months", amd[2][2], 7.8, 0)
    check("fig9 saved no-decomposition forecast (configuration chosen on validation) is one of the tabulated runs",
          min(abs(round(float(np.sqrt(sse0[12, 1] / len(keep["y"]))), 1) - v) for v in none_l), 0.0, 1e-9)
    print(f"fig9: Cycle 12 h=1: largest |forecast| = {big:.0f} (inside the axis); per-cycle ratios h=1: {np.round(M[:, 0], 2)}")
    return fs.save(fig, OUT, "fig08_instab")


# ================================================================ Fig. 10
def closing_checks():
    """closing_checks.txt parts 1 and 2 -> {label: [(ratio, mde80 %) for L = 1, 6, 12, 24]}."""
    txt = (RES / "closing_checks.txt").read_text()
    p1 = txt.split("1b.")[0]
    out = {"AR-B / AR-A": [(float(a), float(b)) for a, b in re.findall(r"L=\s*\d+:\s+([\d.]+) \[.*?\]\s+mde80\s+([\d.]+) %", p1)]}
    p2 = txt.split("2. Smallest")[1].split("3. Networks")[0]
    for line in p2.splitlines():
        m = re.match(r"\s*(\S+ / \S+)\s+(.*)", line)
        if m and "[" in line:
            out[m.group(1)] = [(float(a), float(b)) for a, b in re.findall(r"([\d.]+) \[[\d.]+,[\d.]+\]\s+([\d.]+)%", m.group(2))]
    assert all(len(v) == 4 for v in out.values()), out
    return out


def fig_resolve():
    r"""Caption draft (paste into LaTeX):

    \caption{Leakage through a global or separate-block decomposition is several times larger than the
    smallest change that 13 test cycles can detect; the differences between causal variants, between models, and
    between models and McNish--Lincoln are of the size of that change or smaller. For each comparison the grey bar
    spans, over the four horizons (or leads), the smallest detectable relative change of the pooled RMSE ratio
    (80\% power, two-sided 5\%); the points are the measured $|\mathrm{ratio}-1|$, with the horizon in months
    written above each point. The first four rows compare each decomposition regime with no decomposition.}
    % src: scripts/figures_v2.py fig_resolve; results/decomp_inference.csv (ssn, alpha 1000, mode_sum: ratio, mde80);
    %      results/closing_checks.txt parts 1 and 2 (ratios and mde80 between models and against mcnish_lincoln_1949)
    """
    rows = inference()
    cc = closing_checks()
    items = []
    for w in REGIMES:
        q = [inf_cell(rows, series="ssn", where=w, alpha=1000.0, use="mode_sum", lead=h) for h in HORIZONS]
        items.append((fs.REGIME_NAME[w], fs.REGIME[w], "D",
                      [abs(float(r["ratio"]) - 1) * 100 for r in q], [float(r["mde80"]) * 100 for r in q]))
    for label, key, col, mk in (("AR-B / McNish--Lincoln", "AR-B / mcnish_lincoln_1949", fs.MODEL["AR"], "o"),
                                ("LSTM-B / McNish--Lincoln", "LSTM-B / mcnish_lincoln_1949", fs.MODEL["LSTM"], "s"),
                                ("DLinear-B / McNish--Lincoln", "DLinear-B / mcnish_lincoln_1949", fs.MODEL["DLinear"], "^"),
                                ("AR-B / AR-A", "AR-B / AR-A", fs.MODEL["AR"], "o"),
                                ("LSTM-B / AR-B", "LSTM-B / AR-B", fs.MODEL["LSTM"], "s"),
                                ("DLinear-B / AR-B", "DLinear-B / AR-B", fs.MODEL["DLinear"], "^")):
        items.append((label, col, mk, [abs(r - 1) * 100 for r, _ in cc[key]], [m for _, m in cc[key]]))
    fig = fs.figure(7.4)
    ax = fs.axes_cm(fig, 4.25, 0.95, 7.45, 5.85)
    DEC_PT = 7.45 / 2.54 * 72 / np.log10(300 / 0.06)   # points per decade of the x axis
    ax.set_xscale("log")
    ax.set_xlim(0.06, 300)
    ax.grid(False)
    for v in (0.1, 1, 10, 100):
        ax.axvline(v, color=fs.GRID, lw=fs.LW_GRID, zorder=0)
    ypos = []
    for i, (label, col, mk, eff, mde) in enumerate(items):
        y = i + (0.5 if i >= 4 else 0) + (0.5 if i >= 7 else 0)
        ypos.append(y)
        ax.plot([min(mde), max(mde)], [y, y], color="#C8C8C8", lw=5.0, solid_capstyle="butt", zorder=2)
        ax.plot(eff, [y] * 4, ls="none", marker=mk, ms=4.0, mfc=col, mec="white", mew=0.4, zorder=4)
        # the horizon of every marker, written above it; labels of close markers are spread side by side
        order_ = np.argsort(eff)
        pos = [np.log10(eff[k]) * DEC_PT for k in order_]            # marker positions in points
        wid = [3.6 * len(str(HORIZONS[k])) + 3.2 for k in order_]     # label widths in points
        groups = [[0]]
        for q_ in range(1, 4):
            g_ = groups[-1]
            centre = np.mean([pos[i_] for i_ in g_])
            right = centre + sum(wid[i_] for i_ in g_) / 2
            if pos[q_] - wid[q_] / 2 < right:
                g_.append(q_)
            else:
                groups.append([q_])
        for g_ in groups:
            x_ = np.mean([pos[i_] for i_ in g_]) - sum(wid[i_] for i_ in g_) / 2
            for i_ in g_:
                ax.text(10 ** ((x_ + wid[i_] / 2) / DEC_PT), y - 0.27, f"{HORIZONS[order_[i_]]}", ha="center", va="bottom",
                        fontsize=fs.FS_CELL)
                x_ += wid[i_]
    ax.set_ylim(max(ypos) + 0.7, -0.7)
    ax.set_yticks(ypos)
    ax.set_yticklabels([it[0] for it in items])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(fs.FixedLocator([0.1, 1, 10, 100]))
    ax.xaxis.set_major_formatter(fs.FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.set_xlabel("Relative change of the RMSE ratio (\\%)")
    from matplotlib.patches import Patch
    ax.legend([Patch(fc="#C8C8C8", ec="none"), fs.handle(fs.GREY["dark"], marker="o", ls="none", ms=4.0, mec="white")],
              ["smallest detectable change", "measured $|$ratio $- 1|$, with its horizon"], loc="lower right",
              bbox_to_anchor=(1.0, 1.0), ncol=2, handlelength=1.3, handleheight=0.6, handletextpad=0.5, borderaxespad=0.1)

    # ---------------- checks against decomp_inference.txt (printed mde80) and the headline range
    txt = (RES / "decomp_inference.txt").read_text()
    worst = 0.0
    for i, w in enumerate(REGIMES):
        for h, m in zip(HORIZONS, items[i][4]):
            ref = float(re.search(rf"ssn\s+{w}\s+h=\s*{h}:\s+([\d.]+) %", txt).group(1))
            worst = max(worst, abs(m - ref))
    check("fig10 mde80 of the four regimes vs decomp_inference.txt (16 values, %), max abs diff", worst, 0.0, 0.0501)
    causal = items[2][4] + items[3][4]
    check("fig10 headline: smallest mde80 of the causal ratios (%)", round(min(causal), 1), 4.4, 0)
    check("fig10 headline: largest mde80 of the causal ratios (%)", round(max(causal), 1), 11.8, 0)
    check("fig10 AR-B / McNish-Lincoln at L=1 (closing_checks.txt part 2)", cc["AR-B / mcnish_lincoln_1949"][0][0], 0.874, 0)
    return fs.save(fig, OUT, "figR_resolve")


# ================================================================ strips of per-cycle ratios (appendix figures)
def strip(a, x, r, color, lo, hi, marker="o", ms=None, label_cycles=None):
    """Per-cycle points at x; values beyond the axis are drawn at the edge as arrows with the value written."""
    r = np.asarray(r)
    jit = fs.jitter(len(r), 0.15) if len(r) > 3 else (np.arange(len(r)) - (len(r) - 1) / 2) * 0.13
    ins = (r >= lo) & (r <= hi)
    a.plot(x + jit[ins], r[ins], ls="none", marker=marker, ms=ms or fs.MS_CYCLE, mfc=color, mec="white", mew=0.25,
           alpha=fs.A_POINT, zorder=3, clip_on=False)
    for k in np.flatnonzero(~ins):
        up = r[k] > hi
        a.plot([x + jit[k]], [hi * 0.94 if up else lo * 1.06], marker="^" if up else "v", ms=3.2, mfc=color, mec="white",
               mew=0.25, ls="none", zorder=3, clip_on=False)
        a.annotate(fs.cell_fmt(r[k]), xy=(x + jit[k], hi * 0.94 if up else lo * 1.06), xytext=(0, -4 if up else 4),
                   textcoords="offset points", ha="center", va="top" if up else "bottom", fontsize=fs.FS_CELL)


# ================================================================ Fig. C1
def fig_f107():
    r"""Caption draft (paste into LaTeX):

    \caption{Daily F10.7 repeats the pattern of the sunspot number: the global decomposition lowers the apparent
    error in all three test cycles at every horizon, and the causal decompositions do not. RMSE ratio to no
    decomposition in each test cycle (points) and pooled (diamond), for four regimes and four horizons $h$
    (per-mode sum, $\alpha=1000$). With three cycles no interval is shown.}
    % src: scripts/figures_v2.py fig_f107; results/decomp_pred/f107_{none_a0,global_a1000,separate_a1000,
    %      causal_fixed_a1000,causal_long_a1000}_c{22,23,24}.npz (h*|mode_sum|float32, h*|direct|float32),
    %      pooled ratios checked against results/decomp_inference.csv
    """
    regs, hs, cyc = ("global", "separate", "causal_fixed", "causal_long"), (1, 7, 18, 27), (22, 23, 24)
    names = {"global": "global", "separate": "separate blocks", "causal_fixed": "causal, fixed window",
             "causal_long": "causal, long window"}
    sse = {}
    for w in ("none",) + regs:
        for c in cyc:
            d = np.load(RES / "decomp_pred" / f"f107_{w}_{'a0' if w == 'none' else 'a1000'}_c{c}.npz")
            for h in hs:
                p = d[f"h{h}|{'direct' if w == 'none' else 'mode_sum'}|float32"].astype(float)
                sse[w, c, h] = float(np.sum((p - d["y"]) ** 2))
    rows = inference()
    fig = fs.figure(5.2)
    Lm, gap = 1.45, 0.22
    fw_ = (10.27 - 3 * gap) / 4
    lo, hi = 0.2, 6.0
    worst = 0.0
    for j, h in enumerate(hs):
        a = fs.axes_cm(fig, Lm + j * (fw_ + gap), 0.85, fw_, 3.65)
        fs.ratio_axis(a, lo, hi, labels=j == 0)
        for i, w in enumerate(regs):
            r = [np.sqrt(sse[w, c, h] / sse["none", c, h]) for c in cyc]
            strip(a, i - 0.12, r, fs.REGIME[w], lo, hi, ms=3.0)
            pooled_ = float(np.sqrt(sum(sse[w, c, h] for c in cyc) / sum(sse["none", c, h] for c in cyc)))
            worst = max(worst, abs(pooled_ - float(inf_cell(rows, series="f107", where=w, alpha=1000.0, use="mode_sum", lead=h)["ratio"])))
            a.plot([i + 0.27], [pooled_], ls="none", marker="D", ms=fs.MS_AGG, mfc=fs.REGIME[w], mec="white", mew=fs.MEW_AGG, zorder=5)
        a.set_xlim(-0.6, 3.6)
        a.set_xticks([])
        fs.facet_header(a, f"$h = {h}$ day" + ("s" if h > 1 else ""))
        if j == 0:
            a.set_ylabel("RMSE ratio to\nno decomposition", linespacing=1.1)
    fig.legend([fs.handle(fs.REGIME[w], marker="D", ls="none", ms=fs.MS_AGG - 0.5, mec="white") for w in regs],
               [names[w] for w in regs], loc="lower left", bbox_to_anchor=(0.95 / 12, 0.08 / 5.2), ncol=4,
               handletextpad=0.1, columnspacing=1.0, borderaxespad=0)
    check("figC1 pooled F10.7 ratios from per-cycle predictions vs decomp_inference.csv (16 cells), max abs diff", worst, 0.0, 0.001)
    return fs.save(fig, OUT, "figC1_f107")


# ================================================================ Fig. D1
def fig_swpc():
    r"""Caption draft (paste into LaTeX):

    \caption{Exploratory comparison with the re-implemented NOAA/SWPC prediction: the models have lower error
    than the SWPC curve only at the shortest lead, and from six months on none is better than it. RMSE ratio of
    McNish--Lincoln, AR-B, LSTM-B and DLinear-B to (a) the SWPC curve and (b) the composite SWPC form at four
    effective leads $L$ (months), on identical target months. Points: test cycles, origins at least 24 months into
    the cycle; filled symbol and bar: pooled ratio and 95\% interval from resampling cycles; open symbol: origins at
    least 36 months into the cycle. Below 1: lower error than SWPC.}
    % src: scripts/figures_v2.py fig_swpc; results/swpc_ref.csv (start, cycle, lead, model, sse); intervals
    %      recomputed as scripts/swpc_intervals.py (same seed) and checked against results/swpc_intervals.txt
    """
    d = defaultdict(dict)
    for r in read("swpc_ref.csv"):
        d[(int(r["start"]), r["model"], int(r["lead"]))][int(r["cycle"])] = (float(r["sse"]), int(r["n"]))
    models = (("McNish-Lincoln", fs.MODEL["ML"], "D"), ("AR-B", fs.MODEL["AR"], "o"), ("LSTM-B", fs.MODEL["LSTM"], "s"),
              ("DLinear-B", fs.MODEL["DLinear"], "^"))
    idx = np.random.default_rng(20261208).integers(0, 13, size=(4000, 13))
    arr = lambda s, m, L: np.array([d[(s, m, L)][c][0] for c in CYCLES])  # noqa: E731
    fig = fs.figure(8.0)
    Lm, gap = 1.45, 0.22
    fw_ = (10.27 - 3 * gap) / 4
    lo, hi = 0.35, 2.8
    got = {}
    for row, ref in enumerate(("SWPC", "SWPC-composite")):
        for j, L in enumerate(HORIZONS):
            a = fs.axes_cm(fig, Lm + j * (fw_ + gap), 4.55 - row * 3.6, fw_, 2.95)
            fs.ratio_axis(a, lo, hi, ticks=(0.5, 1, 2), labels=j == 0)
            for i, (m, col, mk) in enumerate(models):
                sa, sb = arr(24, m, L), arr(24, ref, L)
                strip(a, i - 0.2, np.sqrt(sa / sb), col, lo, hi, marker=mk)
                for start, dx, hollow in ((24, 0.16, False), (36, 0.36, True)):
                    sa, sb = arr(start, m, L), arr(start, ref, L)
                    r = float(np.sqrt(sa.sum() / sb.sum()))
                    l_, h_ = np.percentile(np.sqrt(sa[idx].sum(1) / sb[idx].sum(1)), [2.5, 97.5])
                    got[start, ref, m, L] = (r, l_, h_)
                    a.plot([i + dx, i + dx], [max(l_, lo), min(h_, hi)], color=col, lw=fs.LW_CI, solid_capstyle="butt", zorder=4)
                    a.plot([i + dx], [r], ls="none", marker=mk, ms=4.2, mfc="white" if hollow else col,
                           mec=col if hollow else "white", mew=0.8 if hollow else 0.5, zorder=5)
            a.set_xlim(-0.6, 3.75)
            a.set_xticks([])
            if row == 0:
                fs.facet_header(a, f"$L = {L}$")
            if j == 0:
                a.set_ylabel("RMSE ratio to\n" + ("SWPC curve" if row == 0 else "SWPC composite"), linespacing=1.1)
                fs.panel_label(a, "ab"[row], dx=-1.35)
    fig.legend([fs.handle(c, marker=mk, ls="none", ms=4.0, mec="white") for _, c, mk in models]
               + [fs.handle(fs.GREY["dark"], marker="o", ls="none", ms=4.0, mfc="white")],
               ["McNish--Lincoln", "AR-B", "LSTM-B", "DLinear-B", "origins $\\geq 36$ months"], loc="lower left",
               bbox_to_anchor=(0.95 / 12, 0.08 / 8.0), ncol=5, handletextpad=0.1, columnspacing=0.9, borderaxespad=0)

    # ---------------- checks against swpc_intervals.txt
    txt = (RES / "swpc_intervals.txt").read_text()
    worst, n = 0.0, 0
    for sec in txt.split("\nOrigins >= ")[1:]:
        head, *lines = sec.splitlines()
        start, ref = int(head.split()[0]), head.split("reference ")[1].strip()
        for line in lines[1:]:
            m = re.match(r"\s+(\S+)\s", line)
            cells = re.findall(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", line)
            if m and len(cells) == 4:
                for L, cell in zip(HORIZONS, cells):
                    worst = max(worst, max(abs(a_ - float(b_)) for a_, b_ in zip(got[start, ref, m.group(1), L], cell)))
                    n += 1
    assert n == 64, n
    check("figD1 pooled ratio and 95% interval vs swpc_intervals.txt (64 cells), max abs diff", worst, 0.0, 0.00501)
    return fs.save(fig, OUT, "figD1_swpc")


# ================================================================ Fig. 4 (TikZ)
def fig_regimes():
    r"""Caption draft (paste into LaTeX):

    \caption{Only the causal regimes keep the decomposition on the past side of the forecast origin
    (schematic, not to scale). Top: training, validation and test blocks of one test cycle, an origin $t$ and its
    target $t+h$. Each bar covers the samples that enter the decomposition whose modes are used at $t$; the hatched
    part lies after the origin. Right: largest change of a mode feature when every sample after $t$ is replaced by
    noise.}
    % src: figures/v2/fig02_regimes.tex (TikZ; compiled and checked by scripts/figures_v2.py fig_regimes);
    %      results/decomp_diag.txt lines 4-7
    """
    import shutil
    import subprocess
    import tempfile

    tex = OUT / "fig02_regimes.tex"
    src = tex.read_text()
    diag = {}
    for ln in (RES / "decomp_diag.txt").read_text().splitlines():
        m = re.match(r"\s*(global|separate \(test block\)|causal_fixed|causal_expand)\s+max \|change in features\| = (\S+)", ln)
        if m:
            diag[m.group(1)] = float(m.group(2))
    assert len(diag) == 4, diag
    shown = [float(v) for v in re.findall(r"\\change\{([\d.]+)\}", src)]
    want = [diag["global"], diag["separate (test block)"], diag["causal_fixed"], diag["causal_expand"]]
    assert len(shown) == 4, shown
    check("fig4 numbers written in the TikZ file vs decomp_diag.txt (4 values), max abs diff",
          max(abs(a - round(b, 2)) for a, b in zip(shown, want)), 0.0, 1e-9)
    missing = [c for c in (fs.REGIME["global"], fs.REGIME["separate"], fs.REGIME["causal_fixed"], fs.REGIME["causal_expand"])
               if c.lstrip("#") not in src]
    check("fig4 regime colours of the style module missing from the TikZ file", len(missing), 0, 0)
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={tmp}", str(tex)],
                           capture_output=True, text=True, cwd=tmp)
        assert r.returncode == 0, r.stdout[-1500:]
        shutil.copy(Path(tmp) / "fig02_regimes.pdf", OUT / "fig02_regimes.pdf")
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(OUT / "fig02_regimes.pdf"), str(OUT / "fig02_regimes")], check=True)
    return OUT / "fig02_regimes.pdf"


# ================================================================ Fig. 10
METHODS = (  # (label, inference file, alpha label, marker, line style, colour)
    ("VMD, $K=4$", "decomp_inference.csv", 1000.0, "o", "-", fs.INK),
    ("VMD, $K=8$", "decomp_k8_inference.csv", 1000.0, "o", "--", fs.GREY["mid"]),
    ("wavelet (MODWT)", "decomp_modwt_inference.csv", 0.0, "s", "-", "#882255"),   # wine and olive (Tol muted): no
    ("CEEMDAN", "decomp_ceemdan_inference.csv", 0.0, "^", "-", "#999933"),          # clash with regime or model colours
)


def fig_methods():
    r"""Caption draft (paste into LaTeX):

    \caption{The conclusions do not depend on the decomposition method; the size of the apparent gain does.
    RMSE ratio to no decomposition for the monthly sunspot number, ridge regression with modes and raw series as
    inputs, by regime and horizon $h$ in months, for VMD with four and eight modes ($\alpha=1000$), a wavelet
    multiresolution analysis (MODWT) and CEEMDAN; bars: 95\% block-bootstrap intervals. The global gain varies by a factor of about 60 across
    orders of magnitude across methods, the causal ratios stay at 1, and only VMD is unstable on separate blocks.}
    % src: scripts/figures_v2.py fig_methods; results/decomp_inference.csv, decomp_k8_inference.csv,
    %      decomp_modwt_inference.csv, decomp_ceemdan_inference.csv (series ssn, use modes_plus_raw)
    """
    PANELS = (("global", "global"), ("separate", "separate blocks"), ("causal_expand", "causal, expanding window"))
    fig = fs.figure(6.0)
    Lm, gap, fw = 1.45, 0.35, (12.0 - 1.45 - 0.15 - 0.35 - 0.95) / 3   # wider gap before the zoomed panel (c)
    lo, hi = 0.005, 20.0
    xs = np.arange(len(HORIZONS))
    off = np.linspace(-0.18, 0.18, len(METHODS))
    get = lambda f, a, w, h: inf_cell(inference(f), series="ssn", where=w, alpha=a, use=USE_MAIN, lead=h)  # noqa: E731
    for j, (w, title) in enumerate(PANELS):
        ax = fs.axes_cm(fig, Lm + j * (fw + gap) + (0.95 - gap if j == 2 else 0), 1.25, fw, 4.15)
        if j < 2:
            fs.ratio_axis(ax, lo, hi, ticks=(0.01, 0.03, 0.1, 0.3, 1, 3, 10), labels=j == 0)
        else:   # zoomed scale: every causal ratio and interval lies within 0.93-1.07
            fs.ratio_axis(ax, 0.92, 1.087, ticks=(0.95, 1, 1.05))
            ax.text(0.97, 0.04, "zoomed scale", transform=ax.transAxes, ha="right", va="bottom", fontsize=fs.FS_CELL, color=fs.GREY["dark"])
        ax.set_xlim(-0.5, len(HORIZONS) - 0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(h) for h in HORIZONS])
        ax.set_xlabel("horizon $h$ (months)")
        for k, (name, f, a, mk, ls, col) in enumerate(METHODS):
            r = [get(f, a, w, h) for h in HORIZONS]
            y = np.array([float(x["ratio"]) for x in r])
            l_ = np.array([float(x["ci132_lo"]) for x in r])
            u_ = np.array([float(x["ci132_hi"]) for x in r])
            assert (y.min() > lo and u_.max() < hi) if j < 2 else (l_.min() > 0.92 and u_.max() < 1.087), (name, w)
            ax.vlines(xs + off[k], l_, u_, color=col, lw=fs.LW_CI, zorder=3)
            ax.plot(xs + off[k], y, ls=ls, lw=fs.LW_DATA, color=col, marker=mk, ms=3.6, mfc=col if k != 1 else "white",
                    mec=col, mew=0.8, zorder=4)
        fs.facet_header(ax, title)
        fs.panel_label(ax, "abc"[j], dx=-1.2 if j == 0 else (-0.95 if j == 2 else -0.3))
        if j == 0:
            ax.set_ylabel("RMSE ratio to\nno decomposition", linespacing=1.1)
    fig.legend([fs.handle(col, marker=mk, ls=ls, ms=3.6, mfc=col if k != 1 else "white") for k, (_, _, _, mk, ls, col) in enumerate(METHODS)],
               [m[0] for m in METHODS], loc="lower left", bbox_to_anchor=((Lm - 0.1) / 12, 0.05 / 6.0), ncol=4,
               handlelength=2.2, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)
    v = lambda i, w, h: float(get(METHODS[i][1], METHODS[i][2], w, h)["ratio"])  # noqa: E731
    check("fig10 VMD K=4 global h=1", round(v(0, "global", 1), 3), 0.121, 0)
    check("fig10 VMD K=8 global h=1", round(v(1, "global", 1), 2), 0.05, 0)
    check("fig10 MODWT global h=1", round(v(2, "global", 1), 3), 0.009, 0)
    check("fig10 CEEMDAN global h=1", round(v(3, "global", 1), 2), 0.59, 0)
    causal = [v(i, w, h) for i in range(4) for w in ("causal_expand", "causal_fixed") for h in HORIZONS]
    check("fig10 causal ratios, all methods and horizons: max |ratio - 1|", round(max(abs(c - 1) for c in causal), 2), 0.02, 0.005)
    return fs.save(fig, OUT, "fig09_methods")


# ================================================================ ESM figure: Fig. 6 for the wavelet and CEEMDAN
def load_pred_alt(method, where, c):
    d = np.load(RES / f"decomp_{method}_pred" / f"ssn_{where}_a0_c{c}.npz")
    key = "direct" if where == "none" else USE_MAIN
    return d["tau"], d["y"], {h: d[f"h{h}|{key}|float32"].astype(float) for h in HORIZONS}


def fig_methods_cycles():
    r"""Caption draft (paste into LaTeX):

    \caption{Figure~6 of the article for the two other decompositions. (a) Solar Cycle 20, forecasts made six
    months ahead with the wavelet (MODWT): observed monthly sunspot number (black) and ridge forecasts without
    decomposition (grey), with the global decomposition (orange) and with the causal expanding-window decomposition
    (blue). (b) RMSE ratio to no decomposition for the four regimes and four horizons $h$, for the wavelet (top)
    and CEEMDAN (bottom): one point per test cycle, diamond = pooled ratio, bar = 95\% block-bootstrap interval.
    Modes and raw series as inputs; below 1 means lower apparent error than without decomposition.}
    % src: scripts/figures_v2.py fig_methods_cycles; results/decomp_modwt_pred/, results/decomp_ceemdan_pred/
    %      (ssn_*_a0_c{12..24}.npz); results/decomp_modwt_inference.csv, results/decomp_ceemdan_inference.csv
    """
    M2 = (("modwt", "wavelet (MODWT)"), ("ceemdan", "CEEMDAN"))
    pred = {(m, w, c): load_pred_alt(m, w, c) for m, _ in M2 for w in ("none",) + REGIMES for c in CYCLES}
    sse = {}
    for (m, w, c), (tau, y, pr) in pred.items():
        t0, y0, _ = pred[(m, "none", c)]
        assert np.array_equal(tau, t0) and np.array_equal(y, y0), (m, w, c)
        for h in HORIZONS:
            sse[m, w, c, h] = float(np.sum((pr[h] - y) ** 2))
    ratio = {(m, w, h): np.array([np.sqrt(sse[m, w, c, h] / sse[m, "none", c, h]) for c in CYCLES])
             for m, _ in M2 for w in REGIMES for h in HORIZONS}
    inf = {(m, r["where"], int(r["lead"])): r for m, _ in M2 for r in read(f"decomp_{m}_inference.csv")
           if r["series"] == "ssn" and r["use"] == USE_MAIN}

    fig = fs.figure(12.4)
    L, Wd = 1.45, 10.27
    # ------------------------------------------------ (a) Cycle 20, h = 6, wavelet
    c_a, h_a = 20, 6
    tau, y, _ = pred[("modwt", "none", c_a)]
    yr = 1749 + (tau + 0.5) / 12
    ax = fs.axes_cm(fig, L, 8.55, Wd, 3.0)
    col = {"none": fs.GREY["dark"], "global": fs.REGIME["global"], "causal_expand": fs.REGIME["causal_expand"]}
    lw = {"none": fs.LW_DATA, "global": fs.LW_MAIN, "causal_expand": 0.7}
    zo = {"none": 4, "causal_expand": 3, "global": 5}
    rm = {w: np.sqrt(sse["modwt", w, c_a, h_a] / len(y)) for w in ("none", "global", "causal_expand")}
    ax.plot(yr, y, color=fs.INK, lw=0.45, zorder=6)
    ax.plot(yr, y, "o", ms=2.0, mfc=fs.INK, mec="white", mew=0.25, zorder=7)
    for w in ("none", "causal_expand", "global"):
        ax.plot(yr, pred[("modwt", w, c_a)][2][h_a], color=col[w], lw=lw[w], zorder=zo[w], ls=(0, (3, 1.5)) if w == "none" else "-")
    top = max(float(y.max()), *(float(pred[("modwt", w, c_a)][2][h_a].max()) for w in col))
    ax.set_ylim(0, 1.22 * top)
    ax.set_xlim(yr[0] - 0.15, yr[-1] + 0.15)
    ax.set_ylabel("Monthly sunspot number")
    ax.xaxis.set_major_locator(fs.FixedLocator(np.arange(1700, 2030, 1)))
    ax.xaxis.set_major_formatter(fs.FuncFormatter(lambda v, _p: f"{v:.0f}"))
    ax.legend([fs.handle(lw=0.45, marker="o", ms=2.0), fs.handle(col["global"], lw=lw["global"]),
               fs.handle(col["none"], lw=lw["none"], ls=(0, (3, 1.5))), fs.handle(col["causal_expand"], lw=lw["causal_expand"])],
              ["observed", f"global wavelet (RMSE {rm['global']:.1f})", f"no decomposition (RMSE {rm['none']:.1f})",
               f"causal wavelet, expanding window (RMSE {rm['causal_expand']:.1f})"],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handlelength=1.8, borderaxespad=0.1)
    ax.text(0.012, 0.95, f"Cycle {c_a}, wavelet (MODWT), forecasts made $h = {h_a}$ months ahead",
            transform=ax.transAxes, ha="left", va="top", fontsize=fs.FS_TICK)
    fs.panel_label(ax, "a", dx=-1.35)

    # ------------------------------------------------ (b) per-cycle strips, one row per method
    gap = 0.22
    fw = (Wd - 3 * gap) / 4
    jit = fs.jitter(len(CYCLES), 0.17)
    lo, hi = 0.004, 4.0
    assert min(r_.min() for r_ in ratio.values()) > lo and max(r_.max() for r_ in ratio.values()) < hi
    for row, (m, mname) in enumerate(M2):
        for j, h in enumerate(HORIZONS):
            a = fs.axes_cm(fig, L + j * (fw + gap), 4.35 - row * 3.15, fw, 2.75)
            fs.ratio_axis(a, lo, hi, ticks=(0.01, 0.03, 0.1, 0.3, 1, 3), labels=j == 0)
            for i, w in enumerate(REGIMES):
                fs.cycle_points(a, i - 0.14 + jit, ratio[m, w, h], fs.REGIME[w])
                q = inf[m, w, h]
                fs.pooled_mark(a, i + 0.27, float(q["ratio"]), float(q["ci132_lo"]), float(q["ci132_hi"]), fs.REGIME[w])
            a.set_xlim(-0.6, 3.6)
            a.set_xticks([])
            if row == 0:
                fs.facet_header(a, f"$h = {h}$ month" + ("s" if h > 1 else ""))
            if j == 0:
                a.set_ylabel(f"{mname}\nRMSE ratio", linespacing=1.1)
                if row == 0:
                    fs.panel_label(a, "b", dx=-1.35, dy=0.12)
    x0 = 1.05 / 12.0
    fig.legend([fs.handle(fs.REGIME[w], marker="D", ls="none", ms=fs.MS_AGG - 0.5, mec="white") for w in REGIMES],
               [fs.REGIME_NAME[w] for w in REGIMES], loc="lower left", bbox_to_anchor=(x0 - 0.012, 0.42 / 12.4),
               ncol=4, handletextpad=0.1, columnspacing=1.0, borderaxespad=0)
    fig.legend([fs.handle(fs.GREY["dark"], marker="o", ls="none", ms=fs.MS_CYCLE, alpha=fs.A_POINT),
                fs.handle(fs.GREY["dark"], marker="D", ls="none", ms=fs.MS_AGG - 0.5, mec="white")],
               ["one test cycle", "pooled over the 13 cycles; bar: 95\\% block-bootstrap interval"],
               loc="lower left", bbox_to_anchor=(x0 - 0.012, 0.06 / 12.4), ncol=2, handletextpad=0.1,
               columnspacing=1.0, borderaxespad=0)

    # ------------------------------------------------ checks against the result files
    worst_r = worst_m = 0.0
    for m, _ in M2:
        for w in REGIMES:
            for h in HORIZONS:
                got = np.sqrt(sum(sse[m, w, c, h] for c in CYCLES) / sum(sse[m, "none", c, h] for c in CYCLES))
                worst_r = max(worst_r, abs(got - float(inf[m, w, h]["ratio"])))
                worst_m = max(worst_m, abs(np.median(ratio[m, w, h]) - float(inf[m, w, h]["median_cycle_ratio"])))
                assert int(np.sum(ratio[m, w, h] < 1)) == int(inf[m, w, h]["wins"]), (m, w, h)
    check("figS methods: pooled ratios from per-cycle predictions vs inference CSVs (32 cells), max abs diff", worst_r, 0.0, 0.001)
    check("figS methods: median per-cycle ratios vs inference CSVs (32 cells), max abs diff", worst_m, 0.0, 0.001)
    check("figS methods: wavelet global, cycles below 1 at every horizon", int(sum((ratio["modwt", "global", h] < 1).sum() for h in HORIZONS)), 52, 0)
    return fs.save(fig, OUT, "figE1_methods_cycles")


FIGS = {}


if __name__ == "__main__":
    FIGS.update({"data": fig_data, "lead": fig_lead, "refs": fig_refs, "regimes": fig_regimes, "modes": fig_modes,
                 "leak": fig_leak, "controls": fig_controls, "matrix": fig_matrix, "instab": fig_instab,
                 "resolve": fig_resolve, "f107": fig_f107, "swpc": fig_swpc, "methods": fig_methods, "methods_cycles": fig_methods_cycles})
    which = sys.argv[1:] or [k for k in FIGS if k != "resolve"]   # Fig. 10 left the paper: only on request
    for name in which:
        print("written:", FIGS[name]())
    print(f"\n{len(CHECKS)} checks against the result files:")
    for name, got, want, tol, ok in CHECKS:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}: {got:.6g} (file: {want:.6g}, tol {tol:g})")
