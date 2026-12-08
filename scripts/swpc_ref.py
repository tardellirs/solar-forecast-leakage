"""External operational reference: the NOAA/SWPC experimental solar-cycle prediction (Miesch 2024,
"Solar Cycle Progression Updated Prediction (Experimental): Validation Document", NOAA/SWPC),
re-implemented and applied on the rolling origin of lead_curve.py.

Method (as published): the cycle shape of Hathaway et al. (1994) with the 2019-panel coefficients,
    f(t) = A (t - t0)^3 / (exp((t - t0)^2 / b^2) - c),  b = 15.6 + 8.18 A^(-1/4),  c = 0.42  (t in months),
fitted for A and t0 to the observed MONTHLY sunspot numbers of the current cycle up to the origin;
the prediction is the mean of this fit and of the fit made 9 months earlier. SWPC applies it from
about two years into the cycle; here origins t >= (cycle minimum + 24 months) only.
Target: the 13-month smoothed SSN at tau = t + L (as lead_curve.py); information: raw monthly up to t.
Two forms are reported (docs/desvios.md, D12 and D14):
  SWPC            the curve value at tau (the published long-range prediction);
  SWPC-composite  for L <= 6 the SILSO 13-month smoothing of [observed monthly SSN up to t, the curve after t],
                  i.e. the document's "transition period" rule: months of the target's window already
                  observed are used. For L > 6 it equals SWPC.
Origin subsets: >= 24 months into the cycle (SWPC's practice) and >= 36 months.
Our choices, not in the document: fit window from the official minimum, 9 starting points, bounds on t0.
Note: b and c were calibrated by Hathaway on the whole record (2019), test cycles included, which
favours this reference slightly; A and t0 use only data up to the origin.

Compared on exactly the same target months with McNish-Lincoln (baselines.py, smoothed SSN known with
a 6-month delay), the AR with raw lags (lead_curve.py selection rule, recomputed here) and the
networks with raw lags (lead_nets.npz).

    python3 -I scripts/swpc_ref.py > results/swpc_ref.txt      (also results/swpc_ref.csv)
"""
import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from baselines import References  # noqa: E402
from lead_curve import LAG_GRID, MINS, RAW, SM, TEST_CYCLES, ols, predict, rows, segment  # noqa: E402

LEADS = (1, 6, 12, 24)
START = 24   # months after the cycle minimum before the first SWPC forecast
SECOND = 9   # months between the two averaged fits


def shape(t, A, t0):
    b = 15.6 + 8.18 * A ** -0.25
    u = np.clip(t - t0, 0, None)
    return A * u**3 / (np.exp(u**2 / b**2) - 0.42)


def fit(c, t):
    """(A, t0) fitted to raw monthly SSN of cycle c from its minimum to month t (inclusive)."""
    m = MINS[c]
    tt = np.arange(m, t + 1, dtype=float)
    y = RAW[m:t + 1]
    best = None
    for t0 in (m - 12.0, m - 4.0, m + 4.0):
        for A in (1e-3, 3e-3, 1e-2):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", (OptimizeWarning, RuntimeWarning))
                    p, _ = curve_fit(shape, tt, y, p0=(A, t0), bounds=([1e-6, m - 36.0], [1.0, m + 24.0]), maxfev=20000)
            except RuntimeError:
                continue
            sse = np.sum((shape(tt, *p) - y) ** 2)
            if best is None or sse < best[0]:
                best = (sse, p)
    return best[1]


_FITS = {}


def swpc(c, t, tau):
    for s in (t, t - SECOND):
        if (c, s) not in _FITS:
            _FITS[(c, s)] = fit(c, s)
    return 0.5 * (shape(tau, *_FITS[(c, t)]) + shape(tau, *_FITS[(c, t - SECOND)]))


W13 = np.r_[0.5, np.ones(11), 0.5] / 12   # SILSO 13-month smoothing weights


def swpc_composite(c, t, tau):
    g = np.arange(tau - 6, tau + 7)
    f = swpc(c, t, g.astype(float))
    z = np.where(g <= t, RAW[np.clip(g, 0, len(RAW) - 1)], f)
    return float(z @ W13)


def ar_b(c, L, tau):
    """AR with raw lags: lags chosen on validation, refit on train+validation (lead_curve.run)."""
    val_lo, test_lo = MINS[c - 2], MINS[c]
    best = None
    for p in LAG_GRID:
        Xtr, ytr, _ = rows(L, p, "B", segment(0, val_lo, L, val_lo))
        Xva, yva, _ = rows(L, p, "B", segment(val_lo, test_lo, L, test_lo))
        if len(ytr) <= p + 1 or not len(yva):
            continue
        v = np.sqrt(np.mean((predict(ols(Xtr, ytr), Xva) - yva) ** 2))
        if best is None or v < best[0]:
            best = (v, p)
    p = best[1]
    Xfit, yfit, _ = rows(L, p, "B", segment(0, test_lo, L, test_lo))
    Xte, _, tte = rows(L, p, "B", tau)
    assert np.array_equal(tte, tau)
    return predict(ols(Xfit, yfit), Xte)


def main():
    R = References(SM, MINS, 1, delay=6)
    nets = np.load(ROOT / "results/lead_nets.npz")
    rec = []
    for start in (START, 36):
      for c in TEST_CYCLES:
        for L in LEADS:
            tau = np.arange(MINS[c], MINS[c + 1])
            tau = tau[(tau - L >= MINS[c] + start) & np.isfinite(SM[tau])]
            if not len(tau):
                continue
            y = SM[tau]
            preds = {"SWPC": np.array([swpc(c, int(tt - L), tt) for tt in tau]),
                     "SWPC-composite": np.array([swpc_composite(c, int(tt - L), int(tt)) if L <= 6 else swpc(c, int(tt - L), tt)
                                                 for tt in tau]),
                     "McNish-Lincoln": R.mcnish_lincoln(tau, L, np.full(len(tau), c)),
                     "AR-B": ar_b(c, L, tau)}
            for m in ("LSTM", "DLinear"):
                key = f"{c}|{L}|B|{m}"
                d = dict(zip(nets[key + "|tau"].tolist(), nets[key + "|ens"]))
                preds[f"{m}-B"] = np.array([d[t] for t in tau.tolist()])
            for name, p in preds.items():
                e = p - y
                assert np.isfinite(e).all(), (c, L, name)
                rec.append(dict(start=start, cycle=c, lead=L, model=name, n=len(y), sse=float(e @ e), rmse=float(np.sqrt(np.mean(e**2)))))
    with open(ROOT / "results/swpc_ref.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec[0]))
        w.writeheader()
        w.writerows(rec)

    models = ["SWPC", "SWPC-composite", "McNish-Lincoln", "AR-B", "LSTM-B", "DLinear-B"]
    get = {(r["start"], r["model"], r["lead"], r["cycle"]): r for r in rec}
    out = []
    for start in (START, 36):
        def pooled(m, L):
            return np.sqrt(sum(get[(start, m, L, c)]["sse"] for c in TEST_CYCLES) / sum(get[(start, m, L, c)]["n"] for c in TEST_CYCLES))
        out += [f"\nSmoothed SSN, origins at least {start} months into the test cycle; test cycles 12-24;",
                "pooled RMSE on identical target months; n = months per lead",
                f"{'model':16s} " + " ".join(f"{'L=' + str(L):>8}" for L in LEADS)]
        for m in models:
            out.append(f"{m:16s} " + " ".join(f"{pooled(m, L):8.2f}" for L in LEADS))
        out.append(f"{'n':16s} " + " ".join(f"{sum(get[(start, 'SWPC', L, c)]['n'] for c in TEST_CYCLES):8d}" for L in LEADS))
        for ref in ("SWPC", "SWPC-composite"):
            out.append(f"Per cycle against {ref}: cycles where the model is better / median RMSE ratio / Wilcoxon p")
            for m in models[2:]:
                cells = []
                for L in LEADS:
                    a = np.array([get[(start, m, L, c)]["rmse"] for c in TEST_CYCLES])
                    b = np.array([get[(start, ref, L, c)]["rmse"] for c in TEST_CYCLES])
                    cells.append(f"{int(np.sum(a < b)):2d}/13 {np.median(a / b):5.2f} p={wilcoxon(a, b).pvalue:.4f}")
                out.append(f"  {m:14s} " + "   ".join(cells))
        out.append("Cycle 24 alone (RMSE):")
        for m in models:
            out.append(f"  {m:16s} " + " ".join(f"{get[(start, m, L, 24)]['rmse']:8.2f}" for L in LEADS))
    print("\n".join(out))


if __name__ == "__main__":
    main()
