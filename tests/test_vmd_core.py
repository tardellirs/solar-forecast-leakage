"""The VMD port reproduces vmdpy 0.2 (reference outputs stored in tests/data, generated with vmdpy)."""
from pathlib import Path

import numpy as np

from vmd_core import vmd

REF = np.load(Path(__file__).parent / "data" / "vmd_reference.npz")


def test_matches_vmdpy():
    for i in range(8):
        u = vmd(REF[f"f{i}"], float(REF[f"alpha{i}"]), sort=False)[0]
        assert np.max(np.abs(u - REF[f"u{i}"])) < 1e-9


def test_modes_sorted_and_sum_close_to_signal():
    f = REF["f7"]
    u = vmd(f, 1000.0)[0]
    freqs = [np.argmax(np.abs(np.fft.rfft(m))) for m in u]
    assert freqs == sorted(freqs)
    assert np.sqrt(np.mean((u.sum(0) - f) ** 2)) < np.std(f)
