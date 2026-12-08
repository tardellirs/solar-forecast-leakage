"""Centre periods of the VMD modes of the whole monthly SSN record (global regime), for the text of Section 2.5.

Power-weighted mean frequency of each mode (as in separate_block_spectra.cfreq), for K = 4 and K = 8 and the three
values of alpha. Also the share of the variance of the 11-year band (8-15 years) that each mode carries, to say
whether the solar cycle has a mode of its own.

    python3 -I scripts/vmd_periods.py > results/vmd_periods.txt
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import decomp_matrix as dm  # noqa: E402  (loads the series without the reserve)
from vmd_core import vmd  # noqa: E402


def cfreq(m):
    P = np.abs(np.fft.rfft(m)) ** 2
    f = np.fft.rfftfreq(len(m))
    return float(f @ P / P.sum())


def band_share(u, lo_months=96, hi_months=180):
    """Share of the power between periods lo..hi months that each mode carries."""
    f = np.fft.rfftfreq(u.shape[1])
    sel = (f >= 1 / hi_months) & (f <= 1 / lo_months)
    P = np.abs(np.fft.rfft(u, axis=1))[:, sel] ** 2
    return P.sum(1) / P.sum()


freq, x, mins = dm.series_set(False)[0]["ssn"]
seg = dm.even_tail(x)
print(f"monthly SSN, {len(seg)} months (whole record before 2023), global VMD, tau = 0, at most 500 iterations")
for K in (4, 8):
    for alpha in dm.ALPHAS if dm.METHOD == "vmd" else (1000.0,):
        u, n, conv = vmd(seg, alpha, K=K)
        per = [1 / cfreq(m) for m in u]
        share = band_share(u)
        print(f"K={K} alpha={alpha:6g} it={n:3d} conv={int(conv)}  centre periods (months): "
              + " ".join(f"{p:7.1f}" for p in per)
              + "   share of 8-15 yr power: " + " ".join(f"{s:4.2f}" for s in share))
