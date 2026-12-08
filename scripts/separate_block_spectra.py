"""Check of the separate-block regime (docs/desvios.md, D9 and D18): is the 'separate' explosion a bug?
A. alignment of every block on the global time axis (sum of modes vs the series, shift scan)
B. independent re-implementation of one task (own indexing) vs the saved predictions
C. centre frequency and amplitude of mode k per block (fit block vs evaluation block)
    python3 -I scripts/separate_block_spectra.py
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import decomp_matrix as dm
from vmd_core import vmd

freq, x, mins = dm.series_set(False)[0]["ssn"]
K, LOOK = 4, 156
ALPHA = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0


def cfreq(u):
    """Power-weighted mean frequency of each mode, in cycles per sample."""
    out = []
    for m in u:
        m = m[np.isfinite(m)]
        P = np.abs(np.fft.rfft(m)) ** 2
        f = np.fft.rfftfreq(len(m))
        out.append(float(f @ P / P.sum()))
    return out


print(f"alpha {ALPHA:g}")
print("A/C. blocks: iterations, converged, best shift of sum(modes) against x (must be 0), centre periods (months), mode sd")
for c in (12, 13, 14, 16, 20, 24):
    val_lo, test_lo, test_hi = mins[c - 2], mins[c], mins[c + 1]
    for label, lo, hi in (("train", 0, val_lo), ("val", val_lo - LOOK, test_lo), ("train+val", 0, test_lo),
                          ("test", test_lo - LOOK, test_hi)):
        m, n, conv = dm.decompose_block(x, lo, hi, ALPHA)
        ok = np.isfinite(m[0])
        idx = np.flatnonzero(ok)
        s = m[:, idx].sum(0)
        res = {sh: float(np.sqrt(np.mean((s[10:-10] - x[idx[10:-10] + sh]) ** 2))) for sh in range(-3, 4)}
        best = min(res, key=res.get)
        per = [1 / f if f > 0 else np.inf for f in cfreq(m)]
        print(f"  c{c} {label:9s} [{lo:4d},{hi:4d}) it={n:3d} conv={int(conv)} shift={best:+d} resid0={res[0]:5.1f} "
              f"periods " + " ".join(f"{p:7.1f}" for p in per) + "   sd " + " ".join(f"{np.nanstd(k):5.1f}" for k in m))

print("\nB. independent re-implementation (own indexing, numpy lstsq form of ridge) vs saved predictions")
LAMS = (1e-6, 1e-4, 1e-2, 1.0, 100.0)


def feats(modes_block, lo_block, t, p):
    """modes_block: K x L array for series samples lo_block .. lo_block + L - 1."""
    cols = []
    for k in range(K):
        for j in range(p):
            cols.append(modes_block[k, t - j - lo_block])
    return np.array(cols).T  # (rows, K*p), same column order as dm (mode-major, lag 0 first)


def ridge(X, y, Xe, lam):
    mu, sd = X.mean(0), X.std(0)
    A, B = (X - mu) / sd, (Xe - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (y - y.mean()))
    return B @ w + y.mean()


def own_vmd(lo, hi):
    seg = x[lo:hi]
    if len(seg) % 2:
        seg, lo = seg[1:], lo + 1
    return vmd(seg, ALPHA)[0], lo


for c, h in ((12, 12), (12, 1), (20, 12)):
    val_lo, test_lo, test_hi = mins[c - 2], mins[c], mins[c + 1]
    tr, va, fa, te = (np.arange(420, val_lo), np.arange(val_lo, test_lo), np.arange(420, test_lo),
                      np.arange(test_lo, test_hi))
    b_tr, b_va, b_tv, b_te = own_vmd(0, val_lo), own_vmd(val_lo - LOOK, test_lo), own_vmd(0, test_lo), own_vmd(test_lo - LOOK, test_hi)
    best = None
    for p in (24, 132):
        for lam in LAMS:
            pv = ridge(feats(*b_tr, tr - h, p), x[tr], feats(*b_va, va - h, p), lam)
            v = np.sqrt(np.mean((pv - x[va]) ** 2))
            if best is None or v < best[0]:
                best = (v, p, lam)
    _, p, lam = best
    pt = ridge(feats(*b_tv, fa - h, p), x[fa], feats(*b_te, te - h, p), lam)
    saved = np.load(ROOT / f"results/decomp_pred/ssn_separate_a{int(ALPHA)}_c{c}.npz")
    sp = saved[f"h{h}|all_modes_direct|float64"]
    print(f"  cycle {c} h={h}: chosen p={p} lam={lam:g}; own test RMSE {np.sqrt(np.mean((pt - x[te]) ** 2)):.2f}, "
          f"saved {np.sqrt(np.mean((sp - x[te]) ** 2)):.2f}, max |own - saved| / sd(saved) = {np.max(np.abs(pt - sp)) / sp.std():.2e}")
