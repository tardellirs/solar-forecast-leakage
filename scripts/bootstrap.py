"""Is the causal deep model really better than the causal linear AR?

Deep model: architecture and input type chosen by mean VALIDATION RMSE over seeds.
Linear AR:  number of lags and input type chosen on validation.
Uncertainty: circular moving-block bootstrap over test months (paired).

Run after deep_leak.py:  python3 -I scripts/bootstrap.py
"""
import csv
import datetime as dt
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from pilot_baselines_lib import ar_fit_predict, clip, lagged, silso  # noqa: E402

CAUSAL = ("causal_smoothed_t-6", "causal_raw_t")
_, sm = clip(*silso("SN_ms_tot_V2.0.txt"), dt.date(1749, 7, 1), dt.date(2022, 12, 31))
_, raw = clip(*silso("SN_m_tot_V2.0.txt"), dt.date(1749, 7, 1), dt.date(2022, 12, 31))
split = int(0.8 * len(sm))
fit_end, = (split - 6,)
val_start = int(fit_end * 0.9)
inputs = {"causal_smoothed_t-6": np.r_[np.full(6, np.nan), sm[:-6]], "causal_raw_t": raw}


def best_ar(h):
    found = []
    for name, x in inputs.items():
        for lags in (24, 48, 72, 132, 264, 396):
            X, Y, idx = lagged(x, sm, lags, h)
            va, te = (idx >= val_start) & (idx < fit_end), idx >= split
            val = np.mean((ar_fit_predict(X, Y, idx, val_start - 6)[va] - Y[va]) ** 2)
            err = ar_fit_predict(X, Y, idx, fit_end)[te] - Y[te]
            found.append((val, name, lags, err))
    return min(found, key=lambda f: f[0])[1:]


def block_bootstrap(a, b, block, reps=10000, seed=0):
    """95% interval of RMSE(a) / RMSE(b) from paired squared errors a, b."""
    rng, n = np.random.default_rng(seed), len(a)
    starts = rng.integers(0, n, (reps, int(np.ceil(n / block))))
    idx = (starts[..., None] + np.arange(block)).reshape(reps, -1)[:, :n] % n
    return np.percentile(np.sqrt(a[idx].mean(1) / b[idx].mean(1)), (2.5, 97.5))


runs = list(csv.DictReader(open(ROOT / "results/deep_leak.csv")))
errors = np.load(ROOT / "results/deep_leak.npz")
print("RMSE ratio deep / linear AR on the test months (< 1 favours the deep model), 95% intervals")
for h in (1, 6, 12):
    cand = {}
    for r in runs:
        if int(r["horizon"]) == h and r["inputs"] in CAUSAL and r["model"] != "linear AR":
            cand.setdefault((r["model"], r["inputs"]), []).append(float(r["val_rmse"]))
    model, inp = min(cand, key=lambda k: np.mean(cand[k]))
    deep = np.mean([errors[f"{model}|{inp}|{h}|{s}"] ** 2 for s in range(len(cand[model, inp]))], axis=0)
    ar_input, lags, ar_err = best_ar(h)
    ar = ar_err**2
    assert len(ar) == len(deep)
    print(f"\nhorizon {h}: {model} on {inp} (RMSE {np.sqrt(deep.mean()):.2f}) vs "
          f"AR({lags}) on {ar_input} (RMSE {np.sqrt(ar.mean()):.2f}); ratio {np.sqrt(deep.mean()/ar.mean()):.3f}")
    for block in (24, 66, 132):
        lo, hi = block_bootstrap(deep, ar, block)
        print(f"   block {block:3d} months: [{lo:.3f}, {hi:.3f}]")
