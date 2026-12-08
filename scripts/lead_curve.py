"""Protocol section 6.2, stage 1: error versus effective lead time (rolling origin by cycle).

Target: 13-month smoothed SSN at month tau. Information: raw monthly SSN up to month t.
Effective lead L = tau - t. The smoothed value at month s needs raw data up to s+6.

Input sets
  A  smoothed lags ending at t-6 (the common practice; its nominal horizon is h = L + 6)
  B  raw monthly lags ending at t
Models: persistence (last known smoothed value), causal climatology, linear AR (OLS).

Rolling origin (protocol 3): test cycle c = 12..24 (official SILSO minima), validation = cycles
c-2 and c-1, training before that. No row's raw-data footprint, max(tau+6, t), may reach the
next segment. AR lags chosen on validation, then refit on train+validation (protocol 6).
The reserve (raw data from 2023-01) is cut off on loading and never read.

Run from the project root:  python3 -I scripts/lead_curve.py
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
LEADS = range(-6, 25)
LAG_GRID = (24, 48, 72, 132, 264)
SENS = os.environ.get("SOLAR_SENS", "")  # protocol section 3: "ssn1849" = record from 1849, test cycles 14-24
TEST_CYCLES = range(14 if SENS == "ssn1849" else 12, 25)
SUFFIX = "_ssn1849" if SENS == "ssn1849" else ""
# Official SILSO minima, https://www.sidc.be/SILSO/cyclesminmax (checked 2026-12-07)
MINIMA = {1: (1755, 2), 2: (1766, 6), 3: (1775, 6), 4: (1784, 9), 5: (1798, 4), 6: (1810, 7),
          7: (1823, 5), 8: (1833, 11), 9: (1843, 7), 10: (1855, 12), 11: (1867, 3), 12: (1878, 12),
          13: (1890, 3), 14: (1902, 1), 15: (1913, 7), 16: (1923, 8), 17: (1933, 9), 18: (1944, 2),
          19: (1954, 4), 20: (1964, 10), 21: (1976, 3), 22: (1986, 9), 23: (1996, 8), 24: (2008, 12),
          25: (2019, 12)}
M0 = 1749 * 12  # month index 0 = January 1749
RESERVE = 2023 * 12 - M0  # first month of the untouched reserve


def month(y, m):
    return y * 12 + m - 1 - M0


def load():
    raw = np.full(RESERVE, np.nan)
    sm = np.full(RESERVE, np.nan)
    for name, arr in (("SN_m_tot_V2.0.txt", raw), ("SN_ms_tot_V2.0.txt", sm)):
        for line in (ROOT / "data" / name).read_text().splitlines():
            p = line.split()
            i, v = month(int(p[0]), int(p[1])), float(p[3])
            if 0 <= i < RESERVE and v >= 0:
                arr[i] = v
    sm[RESERVE - 6:] = np.nan  # these smoothed values use raw data from the reserve
    if SENS == "ssn1849":  # nothing before 1849 is read; the first six smoothed values use raw data from 1848
        raw[:month(1849, 1)] = np.nan
        sm[:month(1849, 7)] = np.nan
    return raw, sm


RAW, SM = load()
N = len(RAW)
MINS = {c: month(*ym) for c, ym in MINIMA.items()}


def rows(L, p, inputs, tau):
    """Feature matrix and targets for target months tau at effective lead L, dropping incomplete rows."""
    t = tau - L
    end = t - 6 if inputs == "A" else t
    src = SM if inputs == "A" else RAW
    idx = end[:, None] - np.arange(p)[None, :]
    ok = (idx.min(1) >= 0) & (end < N) & (tau < N)
    X = np.full((len(tau), p), np.nan)
    X[ok] = src[idx[ok]]
    y = np.where(tau < N, SM[np.minimum(tau, N - 1)], np.nan)
    good = np.isfinite(X).all(1) & np.isfinite(y)
    return X[good], y[good], tau[good]


def segment(lo, hi, L, limit):
    """Target months in [lo, hi) whose footprint max(tau+6, tau-L) stays below `limit`."""
    tau = np.arange(lo, hi)
    return tau[np.maximum(tau + 6, tau - L) < limit]


def ols(X, y):
    A = np.c_[X, np.ones(len(X))]
    return np.linalg.lstsq(A, y, rcond=None)[0]


def predict(coef, X):
    return np.c_[X, np.ones(len(X))] @ coef


def climatology(c, L, tau):
    """Mean training-cycle profile, aligned on the last minimum recognised (12 months later) at t."""
    t = tau - L
    out = np.full(len(tau), np.nan)
    for k, (tk, ttk) in enumerate(zip(t, tau)):
        known = [m for m in MINS.values() if m + 12 <= tk]
        if not known:
            continue
        phase = ttk - max(known)
        vals = [SM[m + phase] for j, m in MINS.items()
                if m + phase >= 0 and m + phase + 6 < MINS[c] and np.isfinite(SM[m + phase])]
        out[k] = np.mean(vals) if vals else np.nan
    return out


def run():
    rec = []
    for c in TEST_CYCLES:
        val_lo, test_lo, test_hi = MINS[c - 2], MINS[c], MINS[c + 1]
        for L in LEADS:
            test_tau = np.arange(test_lo, test_hi)
            preds, ys = {}, None
            for inputs in ("A", "B"):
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
                Xte, yte, tte = rows(L, p, inputs, test_tau)
                preds[f"AR-{inputs}"] = dict(zip(tte, predict(ols(Xfit, yfit), Xte)))
                preds[f"AR-{inputs}"]["lags"] = p
                ys = dict(zip(tte, yte)) if ys is None else {k: v for k, v in ys.items() if k in tte}
            tau = np.array(sorted(ys))
            y = np.array([ys[k] for k in tau])
            per = {"persistence": SM[tau - L - 6],
                   "climatology": climatology(c, L, tau),
                   "AR-A": np.array([preds["AR-A"][k] for k in tau]),
                   "AR-B": np.array([preds["AR-B"][k] for k in tau])}
            for model, pr in per.items():
                e = pr - y
                assert np.isfinite(e).all(), (c, L, model)
                rec.append(dict(cycle=c, lead=L, model=model, n=len(e), sse=float(np.sum(e**2)),
                                rmse=float(np.sqrt(np.mean(e**2))),
                                lags=preds[model]["lags"] if model.startswith("AR") else 0))
    return rec


def report(rec):
    get = lambda m, L: [r for r in rec if r["model"] == m and r["lead"] == L]
    pooled = lambda m, L: np.sqrt(sum(r["sse"] for r in get(m, L)) / sum(r["n"] for r in get(m, L)))
    models = ("persistence", "climatology", "AR-A", "AR-B")
    out = [f"Pooled test RMSE of the smoothed SSN, cycles {TEST_CYCLES[0]}-{TEST_CYCLES[-1]} (rolling origin)" + (", record from 1849." if SENS else "."),
           "AR-A = smoothed lags; its nominal 'h steps ahead' is h = L + 6.  AR-B = raw monthly lags.", "",
           f"{'L':>4} {'nominal h (A)':>13} " + " ".join(f"{m:>12}" for m in models)]
    for L in LEADS:
        out.append(f"{L:>4} {L + 6:>13} " + " ".join(f"{pooled(m, L):12.2f}" for m in models))
    out += ["", f"Per-cycle paired comparison ({len(TEST_CYCLES)} cycles, two-sided Wilcoxon on per-cycle RMSE)"]
    for L in (1, 6, 12, 24):
        for a, b in (("AR-B", "persistence"), ("AR-B", "climatology"), ("AR-B", "AR-A")):
            ra = np.array([r["rmse"] for r in sorted(get(a, L), key=lambda r: r["cycle"])])
            rb = np.array([r["rmse"] for r in sorted(get(b, L), key=lambda r: r["cycle"])])
            out.append(f"  L={L:>2} {a} vs {b:12s}: {a} better in {np.sum(ra < rb):2d}/{len(TEST_CYCLES)} cycles, "
                       f"median ratio {np.median(ra / rb):.3f}, p = {wilcoxon(ra, rb).pvalue:.4f}")
    lags = {m: sorted({r['lags'] for r in rec if r['model'] == m}) for m in ("AR-A", "AR-B")}
    out += ["", f"AR lags chosen on validation: {lags}"]
    return "\n".join(out)


if __name__ == "__main__":
    rec = run()
    with open(ROOT / f"results/lead_curve{SUFFIX}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec[0]))
        w.writeheader()
        w.writerows(rec)
    text = report(rec)
    (ROOT / f"results/lead_curve{SUFFIX}.txt").write_text(text + "\n")
    print(text)
