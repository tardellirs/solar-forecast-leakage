"""Memory-light port of vmdpy 0.2 VMD (Carvalho 2019, after Dragomiretskiy & Zosso 2014).

Same arithmetic as vmdpy.VMD(f, alpha, tau, K, DC=0, init=1, tol), but it keeps only the last
iterates instead of all 500 (vmdpy stores Niter x T x K complex values: 1.5 GB for T = 23,800).
Like vmdpy, it returns the second-to-last iterate.

Two deliberate differences, both explicit arguments of the caller's contract:
  * the input length must be even: vmdpy silently drops the NEWEST sample of an odd-length
    input, which in a causal window would discard the forecast origin itself; callers drop the
    OLDEST sample instead;
  * modes are returned sorted by centre frequency, so mode k means the same band in every window.

Self-test against vmdpy (needs deps/vmdpy):  python3 -I scripts/vmd_core.py
"""
import numpy as np

K_DEFAULT = 4
N_ITER = 500


def vmd(f, alpha, K=K_DEFAULT, tau=0.0, tol=1e-7, sort=True):
    """Returns (modes K x len(f), number of iterations run, converged flag)."""
    f = np.asarray(f, dtype=float)
    if len(f) % 2:
        raise ValueError("length must be even: drop the oldest sample before calling")
    half = len(f) // 2
    f_mirr = np.concatenate([f[:half][::-1], f, f[-half:][::-1]])
    T = len(f_mirr)
    freqs = np.arange(1, T + 1) / T - 0.5 - 1 / T
    f_hat_plus = np.fft.fftshift(np.fft.fft(f_mirr))
    f_hat_plus[: T // 2] = 0
    pos = slice(T // 2, T)

    u_prev = np.zeros((T, K), complex)          # iterate n
    omega_prev = (0.5 / K) * np.arange(K)        # init = 1
    lam_prev = np.zeros(T, complex)
    u_ret, omega_ret = u_prev, omega_prev        # iterate n - 1, what vmdpy returns
    sum_uk = 0
    u_diff, n = tol + np.spacing(1), 0
    while u_diff > tol and n < N_ITER - 1:
        u_cur, omega_cur = np.zeros((T, K), complex), np.zeros(K)
        for k in range(K):
            sum_uk = (u_prev[:, K - 1] if k == 0 else u_cur[:, k - 1]) + sum_uk - u_prev[:, k]
            u_cur[:, k] = (f_hat_plus - sum_uk - lam_prev / 2) / (1.0 + alpha * (freqs - omega_prev[k]) ** 2)
            power = np.abs(u_cur[pos, k]) ** 2
            omega_cur[k] = freqs[pos] @ power / power.sum()
        lam_prev = lam_prev + tau * (u_cur.sum(1) - f_hat_plus)
        n += 1
        d = u_cur - u_prev
        u_diff = np.abs(np.spacing(1) + np.sum(d * np.conj(d)) / T)
        u_ret, omega_ret = u_prev, omega_prev
        u_prev, omega_prev = u_cur, omega_cur

    u_hat = np.zeros((T, K), complex)
    u_hat[pos] = u_ret[pos]
    u_hat[np.arange(1, T // 2 + 1)[::-1]] = np.conj(u_ret[pos])
    u_hat[0] = np.conj(u_hat[-1])
    u = np.real(np.fft.ifft(np.fft.ifftshift(u_hat, axes=0), axis=0)).T[:, T // 4: 3 * T // 4]
    if sort:
        u = u[np.argsort(omega_ret)]
    return u, n, u_diff <= tol


def _selftest():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "deps"))
    from vmdpy import VMD
    rng = np.random.default_rng(0)
    worst = 0.0
    for length, alpha in ((96, 1000.0), (132, 200.0), (264, 5000.0), (1000, 1000.0)):
        for kind in ("noise", "signal"):
            x = np.arange(length)
            f = rng.standard_normal(length) if kind == "noise" else (
                np.sin(2 * np.pi * x / 130) * 80 + 60 + 10 * np.sin(2 * np.pi * x / 27) + rng.standard_normal(length))
            ref = VMD(f, alpha, 0.0, 4, 0, 1, 1e-7)[0]
            ours = vmd(f, alpha, sort=False)[0]
            worst = max(worst, np.max(np.abs(ref - ours)))
    print(f"max |port - vmdpy| over 8 cases: {worst:.2e}")
    assert worst < 1e-9


if __name__ == "__main__":
    _selftest()
