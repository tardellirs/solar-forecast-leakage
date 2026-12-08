"""The SILSO 13-month smoothing of the raw monthly series reproduces the published smoothed series, so the smoothed
value at month s depends on raw data up to s + 6 (the effective-lead shift of the paper)."""
import numpy as np

from conftest import needs_data


@needs_data
def test_silso_smoothing_formula():
    from lead_curve import RAW, SM
    w = np.r_[0.5, np.ones(11), 0.5] / 12
    idx = [s for s in range(6, len(RAW) - 6) if np.isfinite(SM[s]) and np.isfinite(RAW[s - 6:s + 7]).all()]
    ours = np.array([RAW[s - 6:s + 7] @ w for s in idx])
    assert len(idx) > 3000
    assert np.max(np.abs(ours - SM[idx])) < 0.051          # published values have one decimal


@needs_data
def test_reserve_is_cut():
    from decomp_matrix import load_f107, load_ssn
    z, _ = load_ssn()
    f, _ = load_f107()
    assert len(z) == (2023 - 1749) * 12                     # monthly SSN ends in 2022-12
    assert len(f) < (2023 - 1957) * 366                     # daily F10.7 ends before 2023
