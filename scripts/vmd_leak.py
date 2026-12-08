"""Effect of applying VMD to the whole series versus only to the past window.

Same linear model, same targets, same chronological split in all three variants:
  none    lags of the raw series
  global  lags of VMD modes computed once on the WHOLE series (leaks the future)
  causal  VMD recomputed on each past window only

Run from the project root:  python3 -I scripts/vmd_leak.py
VMD settings follow the F10.7 paper: K=4, alpha=1000.
"""
import csv
import datetime as dt
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "deps")]  # -I drops the script directory
from pilot_baselines_lib import DATA, clip, silso  # noqa: E402
from vmdpy import VMD  # noqa: E402

K, ALPHA = 4, 1000.0


def modes(signal):
    u = VMD(signal, ALPHA, 0.0, K, 0, 1, 1e-7)[0]
    assert u.shape == (K, len(signal))  # vmdpy silently drops a sample if the length is odd
    return u


def f107():
    with open(DATA / "SW-All.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["F10.7_DATA_TYPE"] in ("OBS", "INT")]
    d = np.array([dt.date.fromisoformat(r["DATE"]) for r in rows])
    v = np.array([float(r["F10.7_OBS"]) for r in rows])
    d, v = clip(d, v, dt.date(1965, 1, 1), dt.date(2022, 12, 31))
    return d, v


def run(name, d, v, window, horizons, train_end, test_start, pool):
    if len(v) % 2:
        d, v = d[1:], v[1:]
        train_end, test_start = train_end - 1, test_start - 1
    assert np.isfinite(v).all()
    z = (v - v[:train_end].mean()) / v[:train_end].std()
    W = np.lib.stride_tricks.sliding_window_view(z, window)  # row j covers z[j : j+window]
    ends = np.arange(window - 1, len(z))  # forecast origin of each row
    whole = modes(z)
    features = {
        "none": W,
        "global": np.concatenate([np.lib.stride_tricks.sliding_window_view(m, window) for m in whole], 1),
        "causal": np.stack(pool.map(modes, list(W), chunksize=50)).reshape(len(W), -1),
    }
    print(f"\n{name}: window {window}, test from {d[test_start]} to {d[-1]}; RMSE in training std units")
    print(f"  {'lead':>5} {'n':>6} " + " ".join(f"{k:>9}" for k in features) + "   persistence")
    for h in horizons:
        ok = ends + h < len(z)
        t = ends[ok] + h
        tr, te = t < train_end, t >= test_start
        out = []
        for F in features.values():
            A = np.c_[F[ok], np.ones(ok.sum())]
            coef = np.linalg.lstsq(A[tr], z[t[tr]], rcond=None)[0]
            out.append(np.sqrt(np.mean((A[te] @ coef - z[t[te]]) ** 2)))
        persist = np.sqrt(np.mean((z[t[te] - h] - z[t[te]]) ** 2))
        print(f"  {h:>5} {te.sum():>6} " + " ".join(f"{x:9.3f}" for x in out) + f"   {persist:9.3f}", flush=True)


if __name__ == "__main__":
    with Pool(3) as pool:
        d, v = f107()
        n = int(np.sum(d <= dt.date(2021, 12, 31)))
        run("F10.7 daily", d, v, 96, (1, 7, 18, 27), int(0.7 * n), int(0.9 * n), pool)
        d, v = clip(*silso("SN_m_tot_V2.0.txt"), dt.date(1749, 1, 1), dt.date(2022, 12, 31))
        split = int(0.8 * len(v))
        run("Monthly mean SSN", d, v, 132, (1, 6, 12), split, split, pool)
