"""Counterfactuals for the 'separate' explosion (SSN, cycle 12 by default): same fitted model, same
indexing code (decomp_matrix.evaluate), only the evaluation block changes.
    python3 -I scripts/separate_block_counterfactual.py [alpha] [cycle]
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
import vmd_core

ALPHA = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0
C = int(sys.argv[2]) if len(sys.argv) > 2 else 12
freq, x, mins = dm.series_set(False)[0]["ssn"]
LOOK, P = 156, 24
val_lo, test_lo, test_hi = mins[C - 2], mins[C], mins[C + 1]
fit_all, te = np.arange(420, test_lo), np.arange(test_lo, test_hi)


def periods(m):
    out = []
    for k in m:
        k = k[np.isfinite(k)]
        Pw = np.abs(np.fft.rfft(k)) ** 2 if len(k) else np.zeros(1)
        f = np.fft.rfftfreq(len(k)) @ Pw / Pw.sum() if Pw.sum() > 0 else 0.0
        out.append(1 / f if f > 0 else float("nan"))
    return " ".join(f"{p:6.0f}" if p > 99 else f"{p:6.1f}" for p in out)


tv = dm.decompose_block(x, 0, test_lo, ALPHA)[0]
variants = {}
variants["test block [test_lo-156, test_hi) (as run)"] = dm.decompose_block(x, test_lo - LOOK, test_hi, ALPHA)
vmd_core.N_ITER = 20000
variants["same block, VMD run to convergence"] = dm.decompose_block(x, test_lo - LOOK, test_hi, ALPHA)
vmd_core.N_ITER = 500
variants["block [test_lo-456, test_hi)"] = dm.decompose_block(x, test_lo - LOOK - 300, test_hi, ALPHA)
variants["block [test_lo-1056, test_hi)"] = dm.decompose_block(x, test_lo - LOOK - 900, test_hi, ALPHA)
variants["block [0, test_hi) (fit block + test)"] = dm.decompose_block(x, 0, test_hi, ALPHA)
g = dm.decompose_block(x, 0, len(x), ALPHA)
variants["global modes at the test rows"] = g
# relabel: put the test-block modes in the order that best matches the fit block's band of each mode
asrun = variants["test block [test_lo-156, test_hi) (as run)"][0]
merged = asrun.copy()
merged[0], merged[1] = asrun[0] + asrun[1], np.where(np.isfinite(asrun[0]), 0.0, np.nan)
variants["as run, modes 0+1 merged into mode 0, mode 1 := 0"] = (merged, 0, True)

print(f"SSN alpha {ALPHA:g} cycle {C}; fit block [0,{test_lo}) periods {periods(tv)}; p = {P}")
none = {h: dm.evaluate("direct", x, None, "fit", fit_all, "eval", te, h, P, np.float64) for h in (1, 12)}
for h in (1, 12):
    print(f"  h={h:2d} none: test RMSE by lambda " + " ".join(f"{np.sqrt(np.mean((q - x[te]) ** 2)):8.1f}" for q in none[h]))
for label, (m, n, conv) in variants.items():
    print(f"{label}: iterations {n}, converged {int(conv)}, periods {periods(m)}, sd " + " ".join(f"{np.nanstd(k):5.1f}" for k in m))
    src = dm.Source("separate", x, {"fit": tv, "eval": m})
    for use in ("all_modes_direct", "mode_sum"):
        for h in (1, 12):
            pt = dm.evaluate(use, x, src, "fit", fit_all, "eval", te, h, P, np.float64)
            print(f"    {use:17s} h={h:2d} test RMSE by lambda " + " ".join(f"{np.sqrt(np.mean((q - x[te]) ** 2)):8.1f}" for q in pt))
