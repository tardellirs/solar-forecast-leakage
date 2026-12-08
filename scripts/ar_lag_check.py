"""Linear AR with longer memory; the number of lags is chosen on validation, never on test."""
import datetime as dt
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_baselines_lib import ar_fit_predict, clip, lagged, silso  # noqa: E402

_, sm = clip(*silso("SN_ms_tot_V2.0.txt"), dt.date(1749, 7, 1), dt.date(2022, 12, 31))
_, raw = clip(*silso("SN_m_tot_V2.0.txt"), dt.date(1749, 7, 1), dt.date(2022, 12, 31))
split = int(0.8 * len(sm))
fit_end = split - 6
val_start = int(fit_end * 0.9)
known = np.r_[np.full(6, np.nan), sm[:-6]]
rmse = lambda e: float(np.sqrt(np.mean(e**2)))

for h in (1, 6, 12):
    for name, x in (("causal_smoothed_t-6", known), ("causal_raw_t", raw)):
        found = []
        for lags in (24, 48, 72, 132, 264, 396):
            X, Y, idx = lagged(x, sm, lags, h)
            va = (idx >= val_start) & (idx < fit_end)
            val = rmse(ar_fit_predict(X, Y, idx, val_start - 6)[va] - Y[va])
            te = idx >= split
            test = rmse(ar_fit_predict(X, Y, idx, fit_end)[te] - Y[te])
            found.append((val, lags, test, int(te.sum())))
        _, lags, test, n = min(found)
        print(f"h={h:2d} {name:20s} chosen lags={lags:3d} test RMSE={test:6.2f} (n={n})  all: "
              + " ".join(f"{l}:{t:.1f}" for _, l, t, _ in found))
