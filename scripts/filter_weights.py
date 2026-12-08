"""Global VMD as a two-sided linear filter: impulse-response weights of each mode (decomp_matrix.future_weight, with
the coefficients kept). White noise of the SSN record length (3288), offsets -60..+60, K = 4, alpha in 200/1000/5000.

    python3 -I scripts/filter_weights.py      -> results/filter_weights.npz and .txt
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from decomp_matrix import K, decompose_block  # noqa: E402

N, M = 3288, 60


def main():
    z = np.random.default_rng(2).standard_normal(N)           # same seed as decomp_matrix.future_weight
    idx = np.arange(M + 200, N - M - 200)
    X = np.stack([z[idx + j] for j in range(-M, M + 1)], 1)
    out, lines = {"offsets": np.arange(-M, M + 1)}, []
    for a in (200, 1000, 5000):
        u = decompose_block(z, 0, N, a)[0]
        C = np.zeros((K, 2 * M + 1))
        for k in range(K):
            c, *_ = np.linalg.lstsq(X, u[k, idx], rcond=None)
            C[k] = c
            r2 = 1 - np.var(u[k, idx] - X @ c) / np.var(u[k, idx])
            fut = np.sum(c[M + 1:] ** 2) / np.sum(c ** 2)
            lines.append(f"alpha {a:5d} mode {k}: future share {fut:.3f}  zero-lag share {c[M] ** 2 / np.sum(c ** 2):.3f}  R2 {r2:.4f}")
        out[f"a{a}"] = C
    np.savez(ROOT / "results/filter_weights.npz", **out)
    (ROOT / "results/filter_weights.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
