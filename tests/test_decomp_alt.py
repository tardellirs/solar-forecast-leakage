"""MODWT multiresolution analysis used in the method-sensitivity run (D23)."""
import numpy as np

from decomp_alt import modwt_mra


def test_modwt_components_sum_to_series():
    x = np.cumsum(np.random.default_rng(0).standard_normal(500))
    parts = modwt_mra(x)
    assert parts.shape == (4, 500)
    assert np.allclose(parts.sum(0), x, atol=1e-9)


def test_modwt_is_shift_equivariant():
    # a circular shift of the input shifts every component by the same amount (no decimation)
    x = np.random.default_rng(1).standard_normal(256)
    assert np.allclose(np.roll(modwt_mra(x), 5, axis=1), modwt_mra(np.roll(x, 5)), atol=1e-10)
