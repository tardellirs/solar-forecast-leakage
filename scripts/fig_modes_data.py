"""Data of Fig. 5a (fig:modes): three decompositions around the origin of the future-replacement test.

The same series, origin, seed and functions as decomp_matrix.future_sensitivity (SSN, alpha 1000, cycle 20,
origin = minimum + 24 months, feature window p = 132): the global decomposition, the global decomposition after
everything later than the origin is replaced by noise, and the causal expanding decomposition that ends at the
origin. No model is fitted. The largest change of a mode feature within the 132-month feature window must reproduce
results/decomp_diag.txt ("global  max |change in features| = 3.653e+01").

    python3 -I scripts/fig_modes_data.py      -> results/fig_modes.npz (the only file written)
"""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from decomp_matrix import decompose_block, even_tail, load_ssn  # noqa: E402  (load_ssn cuts the reserve)
from vmd_core import vmd  # noqa: E402

ALPHA, CYCLE, P = 1000.0, 20, 132


def main():
    x, mins = load_ssn()
    t = mins[CYCLE] + 24
    rng = np.random.default_rng(1)
    x2 = x.copy()
    x2[t + 1:] = x.mean() + x.std() * rng.standard_normal(len(x) - t - 1)
    g = decompose_block(x, 0, len(x), ALPHA)[0]
    g2 = decompose_block(x2, 0, len(x2), ALPHA)[0]
    seg = even_tail(x[:t + 1])
    c, _, _ = vmd(seg, ALPHA)
    causal = np.full((g.shape[0], t + 1), np.nan)
    causal[:, t + 1 - len(seg):] = c
    c2, _, _ = vmd(even_tail(x2[:t + 1]), ALPHA)
    d = np.abs(g[:, t - P + 1:t + 1] - g2[:, t - P + 1:t + 1])
    mode, lag = np.unravel_index(np.argmax(d), d.shape)
    change = float(d.max())
    line = next(ln for ln in (ROOT / "results/decomp_diag.txt").read_text().splitlines() if re.match(r"\s*global\s+max", ln))
    ref = float(line.split("=")[1])
    assert abs(change - ref) < 5e-3 * max(1.0, ref / 36.53), (change, ref)
    assert np.array_equal(c, c2), "the causal decomposition must not change when the future is replaced"
    np.savez(ROOT / "results/fig_modes.npz", x=x, x_noise=x2, t=t, alpha=ALPHA, cycle=CYCLE, p=P,
             global_modes=g, global_noise_modes=g2, causal_modes=causal, max_change=change,
             max_mode=mode, max_time=t - P + 1 + lag, change_at_t=np.abs(g[:, t] - g2[:, t]))
    print(f"origin t = {t} (month index from 1749-01); max |change| over the {P}-month feature window = {change:.2f} "
          f"(decomp_diag.txt: {ref:.2f}), in mode {mode + 1} at t{t - P + 1 + lag - t:+d}")
    print("change at t by mode:", np.round(np.abs(g[:, t] - g2[:, t]), 2))


if __name__ == "__main__":
    main()
