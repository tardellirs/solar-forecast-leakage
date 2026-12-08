"""Shared data loading, lagging and scoring helpers."""
import csv
import datetime as dt
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def silso(name, yearly=False):
    """Return (dates, values) with missing values as NaN."""
    dates, vals = [], []
    for line in (DATA / name).read_text().splitlines():
        p = line.split()
        if yearly:
            d, v = dt.date(int(float(p[0])), 7, 1), float(p[1])
        elif name.startswith("SN_d"):
            d, v = dt.date(int(p[0]), int(p[1]), int(p[2])), float(p[4])
        else:
            d, v = dt.date(int(p[0]), int(p[1]), 1), float(p[3])
        dates.append(d)
        vals.append(np.nan if v < 0 else v)
    return np.array(dates), np.array(vals)


def clip(d, v, start, end):
    m = (d >= start) & (d <= end)
    return d[m], v[m]


def lagged(x_in, y, lags, h):
    """Inputs x_in[t-lags+1..t] -> target y[t+h]. Returns X, Y, target index."""
    W = np.lib.stride_tricks.sliding_window_view(x_in, lags)
    t = np.arange(lags - 1, len(y) - h)
    X, Y = W[t - lags + 1], y[t + h]
    ok = np.isfinite(X).all(1) & np.isfinite(Y)
    return X[ok], Y[ok], (t + h)[ok]


def ar_fit_predict(X, Y, idx, split):
    A = np.c_[X, np.ones(len(X))]
    tr = idx < split
    coef = np.linalg.lstsq(A[tr], Y[tr], rcond=None)[0]
    return A @ coef


def scores(y, p):
    e = p - y
    r2 = 1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2)
    return np.sqrt(np.mean(e**2)), np.mean(np.abs(e)), r2


def row(label, y, p):
    rmse, mae, r2 = scores(y, p)
    print(f"  {label:44s} RMSE {rmse:7.3f}  MAE {mae:7.3f}  R2 {r2:7.4f}")
