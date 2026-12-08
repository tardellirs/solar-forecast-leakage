"""Protocol section 6.2 for F10.7: error versus effective lead time with the 81-day centred mean.

Target: the 81-day centred mean of daily F10.7 at day tau (the "F10.7A" used e.g. by thermosphere
models). Its value at day s needs daily data up to s + 40. Information: daily F10.7 up to day t.
Effective lead L = tau - t. A model fed with the smoothed series ending at its last available value
(t - 40) and asked for nominal horizon h works at effective lead L = h - 40.

Input sets (as lead_curve.py)
  A  smoothed lags ending at t - 40          B  raw daily lags ending at t
Models: persistence (last known smoothed value, SM[t - 40]), McNish-Lincoln on the smoothed series
(baselines.py, delay 40, minima recognised 12 months after they occur), linear AR (OLS) on A and B.
Rolling origin (protocol 3): test cycles 22-24, validation = the previous cycle, training before;
no row's footprint max(tau + 40, t) may reach the next segment; AR lags chosen on validation, refit
on train + validation. The reserve (2023-01 onwards) is cut on loading (decomp_matrix.load_f107).

    python3 -I scripts/lead_curve_f107.py > results/lead_curve_f107.txt   (also results/lead_curve_f107.csv)
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from baselines import References  # noqa: E402
from decomp_matrix import load_f107  # noqa: E402

HALF = 40                     # 81-day centred mean
LEADS = (-40, -30, -20, -10, -1, 0, 1, 7, 14, 27, 40, 54)
LAG_GRID = (27, 54, 81, 162)
TEST_CYCLES = (22, 23, 24)
STEP = 30.4375                # days per month, for the minimum-recognition rule

RAW, MINS = load_f107()
N = len(RAW)
SM = np.full(N, np.nan)
cs = np.r_[0, np.cumsum(RAW)]
SM[HALF:N - HALF] = (cs[2 * HALF + 1:] - cs[:N - 2 * HALF]) / (2 * HALF + 1)


def rows(L, p, inputs, tau):
    t = tau - L
    end = t - HALF if inputs == "A" else t
    src = SM if inputs == "A" else RAW
    idx = end[:, None] - np.arange(p)[None, :]
    ok = (idx.min(1) >= 0) & (end < N) & (tau < N)
    X = np.full((len(tau), p), np.nan)
    X[ok] = src[idx[ok]]
    y = np.where(tau < N, SM[np.minimum(tau, N - 1)], np.nan)
    good = np.isfinite(X).all(1) & np.isfinite(y)
    return X[good], y[good], tau[good]


def segment(lo, hi, L, limit):
    tau = np.arange(lo, hi)
    return tau[np.maximum(tau + HALF, tau - L) < limit]


def ols(X, y):
    return np.linalg.lstsq(np.c_[X, np.ones(len(X))], y, rcond=None)[0]


def predict(coef, X):
    return np.c_[X, np.ones(len(X))] @ coef


def ar(c, L, inputs, tau):
    val_lo, test_lo = MINS[c - 1], MINS[c]
    best = None
    for p in LAG_GRID:
        Xtr, ytr, _ = rows(L, p, inputs, segment(0, val_lo, L, val_lo))
        Xva, yva, _ = rows(L, p, inputs, segment(val_lo, test_lo, L, test_lo))
        if len(ytr) <= p + 1 or not len(yva):
            continue
        v = np.sqrt(np.mean((predict(ols(Xtr, ytr), Xva) - yva) ** 2))
        if best is None or v < best[0]:
            best = (v, p)
    p = best[1]
    Xfit, yfit, _ = rows(L, p, inputs, segment(0, test_lo, L, test_lo))
    Xte, _, tte = rows(L, p, inputs, tau)
    assert np.array_equal(tte, tau)
    return predict(ols(Xfit, yfit), Xte), p


def main():
    R = References(SM, MINS, STEP, delay=HALF)
    rec = []
    for c in TEST_CYCLES:
        for L in LEADS:
            tau = np.arange(MINS[c], MINS[c + 1])
            tau = tau[np.isfinite(SM[tau]) & (tau - L - HALF >= 0)]
            y = SM[tau]
            pa, la = ar(c, L, "A", tau)
            pb, lb = ar(c, L, "B", tau)
            preds = {"persistence": SM[tau - L - HALF], "McNish-Lincoln": R.mcnish_lincoln(tau, L, np.full(len(tau), c)),
                     "AR-A": pa, "AR-B": pb}
            for name, pr in preds.items():
                e = pr - y
                assert np.isfinite(e).all(), (c, L, name)
                rec.append(dict(cycle=c, lead=L, model=name, n=len(y), sse=float(e @ e), rmse=float(np.sqrt(np.mean(e**2))),
                                lags=la if name == "AR-A" else lb if name == "AR-B" else 0))
    with open(ROOT / ("results/lead_curve_f107_adj.csv" if os.environ.get("SOLAR_SENS") == "f107adj" else "results/lead_curve_f107.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec[0]))
        w.writeheader()
        w.writerows(rec)
    get = {(r["model"], r["lead"], r["cycle"]): r for r in rec}
    models = ("persistence", "McNish-Lincoln", "AR-A", "AR-B")

    def pooled(m, L):
        return np.sqrt(sum(get[(m, L, c)]["sse"] for c in TEST_CYCLES) / sum(get[(m, L, c)]["n"] for c in TEST_CYCLES))

    out = ["81-day centred F10.7, test cycles 22-24: pooled RMSE (sfu) by effective lead L (days).",
           f"Input set A works at nominal horizon h = L + {HALF}.",
           f"{'L':>4} {'h (A)':>6} " + " ".join(f"{m:>15}" for m in models)]
    for L in LEADS:
        out.append(f"{L:4d} {L + HALF:6d} " + " ".join(f"{pooled(m, L):15.2f}" for m in models))
    out.append("\nThe shift: AR-A at nominal horizon h equals AR-B at effective lead L = h - 40 (pooled RMSE)")
    for h in (1, 7, 27, 54):
        L = h - HALF
        if L in LEADS and h in LEADS:
            out.append(f"  h={h:3d}: AR-A reported as 'h={h}' {pooled('AR-A', L):6.2f}   AR-B at L={L:4d} {pooled('AR-B', L):6.2f}"
                       f"   AR-B at a true h={h}: {pooled('AR-B', h):6.2f}")
    out.append("\nPer cycle RMSE (22 / 23 / 24), AR-B and McNish-Lincoln (3 cycles: descriptive only)")
    for L in (1, 7, 27, 54):
        out.append(f"  L={L:3d}: AR-B " + " / ".join(f"{get[('AR-B', L, c)]['rmse']:.2f}" for c in TEST_CYCLES)
                   + "   ML " + " / ".join(f"{get[('McNish-Lincoln', L, c)]['rmse']:.2f}" for c in TEST_CYCLES))
    print("\n".join(out))


if __name__ == "__main__":
    main()
