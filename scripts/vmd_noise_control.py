"""Control: white noise is unpredictable (ideal RMSE = 1), so any 'skill' on it is leakage.

Also varies how many mode lags the linear model sees.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "deps")]
from vmd_leak import modes  # noqa: E402

swv = np.lib.stride_tricks.sliding_window_view
N, SPLIT = 3288, 2630
print("White noise, VMD (K=4, alpha=1000) on the whole series; test RMSE (ideal honest value: 1.00)")
print(f"  {'lags':>5} {'lead 1':>8} {'lead 6':>8} {'lead 12':>8}")
res = {}
for seed in range(5):
    z = np.random.default_rng(seed).standard_normal(N)
    u = modes(z)
    for lags in (1, 6, 12, 24, 132):
        F = np.concatenate([swv(m, lags) for m in u], 1)
        ends = np.arange(lags - 1, N)
        for h in (1, 6, 12):
            ok = ends + h < N
            t = ends[ok] + h
            A = np.c_[F[ok], np.ones(ok.sum())]
            coef = np.linalg.lstsq(A[t < SPLIT], z[t[t < SPLIT]], rcond=None)[0]
            res.setdefault((lags, h), []).append(np.sqrt(np.mean((A[t >= SPLIT] @ coef - z[t[t >= SPLIT]]) ** 2)))
for lags in (1, 6, 12, 24, 132):
    print(f"  {lags:>5} " + " ".join(f"{np.mean(res[lags, h]):8.3f}" for h in (1, 6, 12)))
