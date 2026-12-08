"""McNish-Lincoln completed with the observed months of the target window (deviation D26).

At effective lead L <= 6 months the 13-month window of the target tau = t + L contains months already observed at the
information date t. The AR and the networks with raw inputs read those months; McNish-Lincoln, as used in
lead_refs.py, does not. Here McNish-Lincoln (NOAA per-phase form, baselines.References.mcnish_lincoln_phase) is
completed in the way of the SWPC "transition period" rule (swpc_ref.py, SWPC-composite):

    composite(tau) = SILSO 13-month smoothing of [raw monthly SSN for months <= t,
                                                  McNish-Lincoln forecast of the smoothed SSN for months g > t],

where the forecast for month g = t + k is McNish-Lincoln at lead k from the same information date t. For L > 6 no
month of the window is observed and the composite equals McNish-Lincoln. Same test cycles, target months and per-cycle
inference as lead_refs.py (pooled RMSE ratio with 95 % interval from 4000 resamples of the 13 test cycles, Wilcoxon on
the per-cycle RMSE).

    python3 -I scripts/ml_composite.py > results/ml_composite.txt      (also results/ml_composite.csv)
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from baselines import References  # noqa: E402
from lead_curve import MINS, RAW, SM, TEST_CYCLES  # noqa: E402

LEADS = (1, 6, 12, 24)
W13 = np.r_[0.5, np.ones(11), 0.5] / 12   # SILSO 13-month smoothing weights


def composite(R, tau, L):
    """Per target month: observed raw values for months <= t = tau - L, McNish-Lincoln (NOAA form) after t."""
    tau = np.asarray(tau)
    Z = np.empty((len(tau), 13))
    for j, off in enumerate(range(-6, 7)):
        g = tau + off
        k = off + L                               # months from the information date to month g
        if k <= 0:
            Z[:, j] = RAW[g]
        else:
            Z[:, j] = R.mcnish_lincoln_phase(g, k)
    return Z @ W13


def main():
    R = References(SM, MINS, 1, delay=6)
    rec = []
    for c in TEST_CYCLES:
        tau = np.arange(MINS[c], MINS[c + 1])
        tau = tau[np.isfinite(SM[tau])]
        y = SM[tau]
        for L in LEADS:
            ml = R.mcnish_lincoln_phase(tau, L)
            comp = composite(R, tau, L) if L <= 6 else ml
            if L > 6:
                assert np.array_equal(comp, ml)
            for name, pr in (("ml_noaa", ml), ("ml_noaa_composite", comp)):
                e = pr - y
                assert np.isfinite(e).all(), (c, L, name)
                rec.append(dict(cycle=c, lead=L, model=name, n=len(y), sse=float(e @ e)))
    with open(ROOT / "results/ml_composite.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec[0]))
        w.writeheader()
        w.writerows(rec)

    per = defaultdict(dict)
    for r in rec:
        per[(r["model"], r["lead"])][r["cycle"]] = (r["sse"], r["n"])
    for r in csv.DictReader(open(ROOT / "results/lead_refs.csv")):
        if r["model"] == "mcnish_lincoln_1949":       # the NOAA form as lead_refs.py computed it: must agree
            per[("ml_noaa (lead_refs)", int(r["lead"]))][int(r["cycle"])] = (float(r["sse"]), int(r["n"]))
    for r in csv.DictReader(open(ROOT / "results/lead_curve.csv")):
        if int(r["lead"]) in LEADS and r["model"] in ("AR-A", "AR-B"):
            per[(r["model"], int(r["lead"]))][int(r["cycle"])] = (float(r["sse"]), int(r["n"]))
    for r in csv.DictReader(open(ROOT / "results/lead_nets.csv")):
        if int(r["lead"]) in LEADS:
            per[(f"{r['model']}-{r['inputs']}", int(r["lead"]))][int(r["cycle"])] = (float(r["sse"]), int(r["n"]))

    def arr(m, L):
        d = per[(m, L)]
        return np.array([d[c][0] for c in TEST_CYCLES]), np.array([d[c][1] for c in TEST_CYCLES])

    for L in LEADS:
        a, _ = arr("ml_noaa", L)
        b, _ = arr("ml_noaa (lead_refs)", L)
        assert np.allclose(a, b), L

    models = ["ml_noaa", "ml_noaa_composite", "AR-A", "AR-B", "LSTM-A", "LSTM-B", "DLinear-A", "DLinear-B"]
    out = ["Smoothed SSN, effective lead L, test cycles 12-24: pooled RMSE",
           f"{'model':20s} " + " ".join(f"{'L=' + str(L):>8}" for L in LEADS)]
    for m in models:
        out.append(f"{m:20s} " + " ".join(f"{np.sqrt(arr(m, L)[0].sum() / arr(m, L)[1].sum()):8.2f}" for L in LEADS))
    rng = np.random.default_rng(20261208)
    for ref in ("ml_noaa_composite", "ml_noaa"):
        out.append(f"\nPer cycle against {ref}: cycles won / median RMSE ratio / Wilcoxon p / pooled RMSE ratio "
                   "[95 % interval, 4000 resamples of the 13 cycles]")
        for m in models:
            if m == ref:
                continue
            cells = []
            for L in LEADS:
                (sa, na), (sb, nb) = arr(m, L), arr(ref, L)
                a, b = np.sqrt(sa / na), np.sqrt(sb / nb)
                idx = rng.integers(0, len(sa), size=(4000, len(sa)))
                boot = np.sqrt(sa[idx].sum(1) / sb[idx].sum(1))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                p = wilcoxon(a, b).pvalue if np.any(a != b) else float("nan")
                cells.append(f"{int(np.sum(a < b)):2d}/13 {np.median(a / b):4.2f} p={p:.4f} "
                             f"{np.sqrt(sa.sum() / sb.sum()):4.2f}[{lo:4.2f},{hi:4.2f}]")
            out.append(f"{m:20s} " + "  ".join(cells))
    out.append("\nFor L > 6 the composite equals McNish-Lincoln (no month of the target window is observed).")
    out.append("Not significant is not equivalent (protocol 8): read the intervals.")
    print("\n".join(out))


if __name__ == "__main__":
    main()
