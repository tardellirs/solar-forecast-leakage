"""Intervals for the SWPC comparison (results/swpc_ref.csv): pooled RMSE ratio model / SWPC with a 95 % interval
from resampling the 13 test cycles (4000 resamples, as lead_refs.py), for both SWPC forms and both origin subsets.
Caveat carried to the text: b and c of the SWPC curve were calibrated on the whole record (Miesch 2024); a rough
causal recalibration did not worsen SWPC (internal check, docs/desvios.md D18).

    python3 -I scripts/swpc_intervals.py > results/swpc_intervals.txt
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CYC = list(range(12, 25))
LEADS = (1, 6, 12, 24)
MODELS = ("McNish-Lincoln", "AR-B", "LSTM-B", "DLinear-B")


def main():
    d = defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "results/swpc_ref.csv")):
        d[(int(r["start"]), r["model"], int(r["lead"]))][int(r["cycle"])] = float(r["sse"])
    rng = np.random.default_rng(20261208)
    idx = rng.integers(0, len(CYC), size=(4000, len(CYC)))
    out = ["Pooled RMSE ratio model / SWPC on identical target months, 95 % interval from resampling the 13 test",
           "cycles (4000 resamples). Below 1: the model is better. '*' = the interval excludes 1."]
    for start in (24, 36):
        for ref in ("SWPC", "SWPC-composite"):
            out.append(f"\nOrigins >= {start} months into the cycle; reference {ref}")
            out.append(f"  {'model':16s} " + "".join(f"{'L=' + str(L):>24}" for L in LEADS))
            for m in MODELS:
                cells = []
                for L in LEADS:
                    a = np.array([d[(start, m, L)][c] for c in CYC])
                    b = np.array([d[(start, ref, L)][c] for c in CYC])
                    r = np.sqrt(a.sum() / b.sum())
                    lo, hi = np.percentile(np.sqrt(a[idx].sum(1) / b[idx].sum(1)), [2.5, 97.5])
                    star = "*" if hi < 1 or lo > 1 else " "
                    cells.append(f"{r:5.2f} [{lo:4.2f}, {hi:4.2f}]{star}")
                out.append(f"  {m:16s} " + "".join(f"{c:>24}" for c in cells))
    print("\n".join(out))


if __name__ == "__main__":
    main()
