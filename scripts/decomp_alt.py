"""Alternative decompositions for the sensitivity of the decomposition matrix to the method (deviation D23).

Both return four additive components, like VMD with K = 4, ordered from the slowest to the fastest, so that the
matrix code is unchanged:

  modwt     maximal-overlap discrete wavelet transform, multiresolution analysis with the LA(8) (symlet 4)
            filter and J = 3 levels: smooth S3 and details D3, D2, D1 (Percival and Walden 2000, Sect. 5.5).
            Circular boundary; the components sum to the input exactly. Deterministic, no parameters fitted.
  ceemdan   complete ensemble empirical mode decomposition with adaptive noise (Torres et al. 2011), PyEMD
            implementation (package EMD-signal), 50 trials, noise amplitude 0.005, fixed seed. The three
            fastest IMFs and the remainder (input minus their sum), so the components sum to the input.

Used by decomp_matrix.py through SOLAR_METHOD=modwt or SOLAR_METHOD=ceemdan.
"""
import numpy as np

# LA(8) scaling filter (Daubechies least asymmetric, 8 taps; pywt "sym4" dec_lo), orthonormal DWT normalisation
LA8 = np.array([-0.07576571478927333, -0.02963552764599851, 0.49761866763201545, 0.8037387518059161,
                0.29785779560527736, -0.09921954357684722, -0.012603967262037833, 0.0322231006040427])
J_LEVELS = 3
CEEMDAN_TRIALS, CEEMDAN_EPS, CEEMDAN_SEED = 50, 0.005, 20261208


def _filters():
    g = LA8
    h = np.array([(-1) ** l * g[len(g) - 1 - l] for l in range(len(g))])   # quadrature mirror
    assert abs(g.sum() - np.sqrt(2)) < 1e-12 and abs((g ** 2).sum() - 1) < 1e-12
    for k in range(1, len(g) // 2):  # orthogonal to its even shifts
        assert abs(np.dot(g[2 * k:], g[:-2 * k])) < 1e-12
    return g / np.sqrt(2), h / np.sqrt(2)   # MODWT filters


G, H = _filters()


def _modwt_step(v, f, j):
    return sum(c * np.roll(v, (2 ** (j - 1)) * l) for l, c in enumerate(f))


def _imodwt_step(w, v, j):
    return sum(H[l] * np.roll(w, -(2 ** (j - 1)) * l) + G[l] * np.roll(v, -(2 ** (j - 1)) * l)
               for l in range(len(G)))


def modwt_mra(x, J=J_LEVELS):
    """Rows: S_J, D_J, ..., D_1 (slow to fast). Sum over rows equals x."""
    x = np.asarray(x, float)
    v, W = x, []
    for j in range(1, J + 1):
        W.append(_modwt_step(v, H, j))
        v = _modwt_step(v, G, j)
    zero = np.zeros_like(x)

    def back(level, w, vJ):
        cur = vJ
        for j in range(J, 0, -1):
            cur = _imodwt_step(w if j == level else zero, cur, j)
        return cur

    smooth = back(None, zero, v)
    details = [back(j, W[j - 1], zero) for j in range(J, 0, -1)]
    out = np.vstack([smooth, *details])
    assert np.allclose(out.sum(0), x, atol=1e-8 * (1 + np.abs(x).max()))
    return out


_CEEMDAN = None


def ceemdan4(x):
    """Rows: remainder, IMF3, IMF2, IMF1 (slow to fast). Sum over rows equals x."""
    global _CEEMDAN
    if _CEEMDAN is None:
        from PyEMD import CEEMDAN  # EMD-signal
        _CEEMDAN = CEEMDAN(trials=CEEMDAN_TRIALS, epsilon=CEEMDAN_EPS, parallel=False)  # the matrix parallelises
    _CEEMDAN.noise_seed(CEEMDAN_SEED)   # same noise for every call: the result depends on the input only
    x = np.asarray(x, float)
    imfs = _CEEMDAN.ceemdan(x, max_imf=3)
    fast = np.zeros((3, len(x)))
    k = min(3, len(imfs))
    fast[:k] = imfs[:k]
    rest = x - fast.sum(0)
    return np.vstack([rest, fast[2], fast[1], fast[0]])


def decompose(x, method):
    if method == "modwt":
        return modwt_mra(x)
    if method == "ceemdan":
        return ceemdan4(x)
    raise ValueError(method)
