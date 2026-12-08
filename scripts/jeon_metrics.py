"""Exploratory post-processing after reading Jeon et al. (2026) and Simsek et al. (2026); deviation D16.
No model is refitted: everything is computed from the saved test predictions (results/decomp_pred) and, for (2),
from the global VMD of each series.

(1) Retained fraction in Jeon's metric: (CAUSAL - SPLIT) / (CAUSAL - LEAK) on MAE, where LEAK = global,
    SPLIT = separate, CAUSAL = causal_fixed or the expanding causal window (causal_expand monthly, causal_long daily).
    1 = the separate variant keeps the whole artefact, 0 = none of it. Pooled MAE over cycles, median of the
    per-cycle fractions, and the range when one cycle is left out.
(2) Reconstruction floor (Simsek et al., Sect. 3.2): RMSE of (sum of the global modes - series) over the test
    months, and the global one-step error of mode_sum and all_modes_direct relative to it.
(3) Clipping (Jeon et al., Sect. 4.4): every forecast clipped to the range of the series before the test cycle,
    for none, global and separate; RMSE ratio to none with and without clipping.

    python3 -I scripts/jeon_metrics.py > results/jeon_metrics.txt
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import vmd_core  # noqa: E402
from decomp_matrix import even_tail, series_set  # noqa: E402

PRED = ROOT / "results/decomp_pred"
PREC = "float32"                      # inference.py MAIN
ALPHAS = (200, 1000, 5000)
USES = ("mode_sum", "all_modes_direct", "modes_plus_raw")
SER = {"ssn": dict(cycles=range(12, 25), leads=(1, 6, 12, 24), expand="causal_expand"),
       "f107": dict(cycles=(22, 23, 24), leads=(1, 7, 18, 27), expand="causal_long")}


def load(series, where, alpha, c):
    p = PRED / f"{series}_{where}_a{alpha if where != 'none' else 0}_c{c}.npz"
    return np.load(p) if p.exists() else None


def pred(z, h, use):
    k = f"h{h}|{use}|{PREC}"
    return z[k] if z is not None and k in z else None


def per_cycle(series, where, alpha, use, h, metric, clip=None):
    """{cycle: (sum of |e| or e^2, n)}"""
    out = {}
    for c in SER[series]["cycles"]:
        z = load(series, where, alpha, c)
        p = pred(z, h, "direct" if where == "none" else use)
        if p is None:
            return None
        y = z["y"]
        if clip is not None:
            p = np.clip(p, *clip[c])
        e = p - y
        out[c] = (float(np.sum(np.abs(e)) if metric == "mae" else np.sum(e * e)), len(e))
    return out


def pooled(d, metric):
    s, n = sum(v[0] for v in d.values()), sum(v[1] for v in d.values())
    return s / n if metric == "mae" else np.sqrt(s / n)


def retained(series, alpha, use, h, causal):
    m = {w: per_cycle(series, w, alpha, use, h, "mae") for w in ("global", "separate", causal)}
    if any(v is None for v in m.values()):
        return None
    cyc = list(m["global"])

    def frac(keep):
        C = pooled({c: m[causal][c] for c in keep}, "mae")
        S = pooled({c: m["separate"][c] for c in keep}, "mae")
        L = pooled({c: m["global"][c] for c in keep}, "mae")
        return (C - S) / (C - L) if C != L else np.nan

    allf = frac(cyc)
    each = [frac([c]) for c in cyc]
    loo = [frac([d for d in cyc if d != c]) for c in cyc] if len(cyc) > 3 else [np.nan]
    return allf, float(np.nanmedian(each)), float(np.nanmin(loo)), float(np.nanmax(loo))


def part1(out):
    out.append("(1) Retained fraction of the global artefact in the separate variant, Jeon's metric on MAE")
    out.append("    pooled / median over cycles / [range leaving one cycle out]; 1 = keeps all of it, < 0 = worse than causal")
    for series, cfg in SER.items():
        for causal in ("causal_fixed", cfg["expand"]):
            out.append(f"  {series}, CAUSAL = {causal}")
            out.append(f"    {'alpha':>5} {'use':18s} " + "".join(f"{'h=' + str(h):>26}" for h in cfg["leads"]))
            for a in ALPHAS:
                for use in USES:
                    cells = []
                    for h in cfg["leads"]:
                        r = retained(series, a, use, h, causal)
                        if r is None:
                            cells.append(f"{'-':>26}")
                        else:
                            lo_hi = f"[{r[2]:5.2f},{r[3]:5.2f}]" if np.isfinite(r[2]) else " " * 13
                            cells.append(f"{r[0]:6.2f} {r[1]:5.2f} {lo_hi}")
                    out.append(f"    {a:5d} {use:18s} " + "".join(f"{c:>26}" for c in cells))


def part2(out):
    out.append("\n(2) Reconstruction floor of the global VMD over the test months, and the global one-step RMSE against it")
    sets, _ = series_set(False)
    for series, cfg in SER.items():
        freq, x, mins = sets[series]
        h1 = cfg["leads"][0]
        test = np.concatenate([np.arange(mins[c], mins[c + 1]) for c in cfg["cycles"]])
        out.append(f"  {series}: test months/days {len(test)}")
        for a in ALPHAS:
            seg = even_tail(x)
            u, n, conv = vmd_core.vmd(seg, a)
            rec = np.full(len(x), np.nan)
            rec[len(x) - len(seg):] = u.sum(0)
            floor = float(np.sqrt(np.nanmean((rec[test] - x[test]) ** 2)))
            r_ms = pooled(per_cycle(series, "global", a, "mode_sum", h1, "rmse"), "rmse")
            r_dir = pooled(per_cycle(series, "global", a, "all_modes_direct", h1, "rmse"), "rmse")
            r_none = pooled(per_cycle(series, "none", a, "direct", h1, "rmse"), "rmse")
            out.append(f"    alpha {a:5d}: floor {floor:7.2f} | global h={h1} mode_sum {r_ms:7.2f} ({r_ms / floor:4.2f} x floor)"
                       f" | all_modes_direct {r_dir:7.2f} ({r_dir / floor:4.2f} x floor) | none {r_none:7.2f}"
                       f"   [VMD iterations {n}, converged {bool(conv)}]")


def part3(out):
    out.append("\n(3) Forecasts clipped to the range of the series before the test cycle (as Jeon et al.): RMSE ratio to none")
    out.append("    unclipped -> clipped, pooled over cycles; in brackets the worst cycle's ratio, unclipped -> clipped")
    sets, _ = series_set(False)
    for series, cfg in SER.items():
        freq, x, mins = sets[series]
        clip = {c: (float(np.min(x[:mins[c]])), float(np.max(x[:mins[c]]))) for c in cfg["cycles"]}
        out.append(f"  {series}")
        for a in ALPHAS:
            for use in ("mode_sum", "all_modes_direct"):
                cells = []
                for h in cfg["leads"]:
                    r = {}
                    for cl in (None, clip):
                        n0 = per_cycle(series, "none", a, use, h, "rmse", cl)
                        s = per_cycle(series, "separate", a, use, h, "rmse", cl)
                        g = per_cycle(series, "global", a, use, h, "rmse", cl)
                        worst = max(np.sqrt(s[c][0] / n0[c][0]) for c in s)
                        r[cl is None] = (pooled(s, "rmse") / pooled(n0, "rmse"), worst, pooled(g, "rmse") / pooled(n0, "rmse"))
                    u, c_ = r[True], r[False]
                    cells.append(f"sep {u[0]:5.2f}->{c_[0]:5.2f} [{u[1]:5.2f}->{c_[1]:5.2f}] glob {u[2]:4.2f}->{c_[2]:4.2f}")
                out.append(f"    alpha {a:5d} {use:17s} " + " | ".join(f"h={h}: {c}" for h, c in zip(cfg["leads"], cells)))


def main():
    out = ["Exploratory (deviation D16): Jeon et al. (2026) and Simsek et al. (2026) comparisons on saved predictions.",
           f"Precision {PREC} (inference.py MAIN). SSN test cycles 12-24, F10.7 22-24 (3 cycles: no leave-one-out).", ""]
    part1(out)
    part3(out)
    part2(out)
    print("\n".join(out))


if __name__ == "__main__":
    main()
