"""F10.7, 'separate': centre period and amplitude of mode k in each block (alpha from argv, default 1000).
    python3 -I scripts/separate_block_f107.py [alpha]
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

ALPHA = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0
freq, x, mins = dm.series_set(False)[0]["f107"]
LOOK = 96 + 27
print(f"F10.7 alpha {ALPHA:g}: block, iterations, converged, best shift, centre periods (days), mode sd")
for c in (22, 23, 24):
    val_lo, test_lo, test_hi = mins[c - 1], mins[c], mins[c + 1]
    for label, lo, hi in (("train", 0, val_lo), ("val", val_lo - LOOK, test_lo), ("train+val", 0, test_lo),
                          ("test", test_lo - LOOK, test_hi)):
        m, n, conv = dm.decompose_block(x, lo, hi, ALPHA)
        idx = np.flatnonzero(np.isfinite(m[0]))
        s = m[:, idx].sum(0)
        res = {sh: float(np.sqrt(np.mean((s[10:-10] - x[idx[10:-10] + sh]) ** 2))) for sh in range(-3, 4)}
        per = []
        for k in m:
            k = k[idx]
            P = np.abs(np.fft.rfft(k)) ** 2
            per.append(1 / (np.fft.rfftfreq(len(k)) @ P / P.sum()))
        print(f"  c{c} {label:9s} [{lo:5d},{hi:5d}) it={n:3d} conv={int(conv)} shift={min(res, key=res.get):+d} periods "
              + " ".join(f"{p:8.1f}" for p in per) + "   sd " + " ".join(f"{np.nanstd(k):5.1f}" for k in m), flush=True)
