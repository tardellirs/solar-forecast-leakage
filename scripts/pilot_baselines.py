"""Pilot: simple baselines vs. published errors, and the effect of centred smoothing.

Run from the project root:  python3 -I scripts/pilot_baselines.py
Assumptions not stated in the papers are marked ASSUMPTION.
"""
import csv
import datetime as dt
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script directory
from pilot_baselines_lib import DATA, ar_fit_predict, clip, lagged, row, silso  # noqa: E402


def sunspots():
    print("=" * 90)
    print("1) SUNSPOT NUMBER: chronological 80/20 split, ONE step ahead (ASSUMPTION: horizon not stated)")
    sets = [
        ("Yearly", silso("SN_y_tot_V2.0.txt", True), dt.date(1700, 1, 1), dt.date(2022, 12, 31), 11,
         "Ensemble paper: RMSE 19.32 MAE 15.41 R2 0.906"),
        ("13-month smoothed", silso("SN_ms_tot_V2.0.txt"), dt.date(1749, 7, 1), dt.date(2022, 12, 31), 24,
         "Ensemble paper: RMSE  6.37 MAE  2.58 R2 0.990"),
        ("Monthly mean", silso("SN_m_tot_V2.0.txt"), dt.date(1749, 1, 1), dt.date(2023, 1, 31), 24,
         "Ensemble paper: RMSE 22.77 MAE 16.67 R2 0.890"),
        ("Daily", silso("SN_d_tot_V2.0.txt"), dt.date(1818, 1, 8), dt.date(2023, 6, 30), 27,
         "Ensemble paper: RMSE 15.07 MAE 10.99 R2 0.955"),
    ]
    for name, (d, v), a, b, lags, published in sets:
        d, v = clip(d, v, a, b)
        split = int(0.8 * len(v))
        X, Y, idx = lagged(v, v, lags, 1)
        te = idx >= split
        print(f"\n{name}  (n={len(v)}, test from {d[split]})\n  {published}")
        row("persistence", Y[te], X[te, -1])
        row(f"linear AR({lags})", Y[te], ar_fit_predict(X, Y, idx, split)[te])


def smoothing_leak():
    print("\n" + "=" * 90)
    print("2) CENTRED SMOOTHING: same target (13-month smoothed SSN), same linear model, 24 lags")
    d, sm = clip(*silso("SN_ms_tot_V2.0.txt"), dt.date(1749, 7, 1), dt.date(2022, 12, 31))
    dm, raw = clip(*silso("SN_m_tot_V2.0.txt"), dt.date(1749, 7, 1), dt.date(2022, 12, 31))
    assert (d == dm).all()
    split = int(0.8 * len(sm))
    # A smoothed value at month t needs raw data up to t+6, so at time t only t-6 is known.
    sm_known = np.r_[np.full(6, np.nan), sm[:-6]]
    for h in (1, 6, 12):
        runs = {
            "LEAKY: smoothed inputs up to t": lagged(sm, sm, 24, h),
            "causal: smoothed inputs up to t-6": lagged(sm_known, sm, 24, h),
            "causal: raw monthly inputs up to t": lagged(raw, sm, 24, h),
        }
        common = set.intersection(*(set(r[2][r[2] >= split]) for r in runs.values()))
        print(f"\n  horizon {h} month(s), {len(common)} common test months")
        for label, (X, Y, idx) in runs.items():
            te = np.array([i in common for i in idx])
            # No training target may be built from raw data that reaches into the test period.
            row(label, Y[te], ar_fit_predict(X, Y, idx, split - 6)[te])


def f107():
    print("\n" + "=" * 90)
    print("3) F10.7: 1965-2021, 70/20/10; errors in units of the training std (ASSUMPTION)")
    with open(DATA / "SW-All.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["F10.7_DATA_TYPE"] in ("OBS", "INT")]
    d = np.array([dt.date.fromisoformat(r["DATE"]) for r in rows])
    for column in ("F10.7_OBS", "F10.7_ADJ"):
        v = np.array([float(r[column]) if r[column] else np.nan for r in rows])
        d1, v1 = clip(d, v, dt.date(1965, 1, 1), dt.date(2022, 12, 31))
        n = int(np.sum(d1 <= dt.date(2021, 12, 31)))
        split_va, split_te = int(0.7 * n), int(0.9 * n)
        mu, sd = np.nanmean(v1[:split_va]), np.nanstd(v1[:split_va])
        z = (v1 - mu) / sd
        for tag, lo, hi in ((f"test {d1[split_te]} to 2021-12-31", split_te, n), ("year 2022", n, len(z))):
            print(f"\n{column}, {tag}   (train std = {sd:.1f} sfu)")
            for h, pub in ((1, (0.489, 0.275)), (7, (0.541, 0.323)), (18, (0.524, 0.339)), (27, (0.541, 0.375))):
                print(f"  lead {h:2d} d   published VMD-SOBI-DLinear: RMSE {pub[0]:.3f} MAE {pub[1]:.3f}")
                preds = {}
                X, Y, idx = lagged(z, z, 96, h)
                te = (idx >= lo) & (idx < hi)
                preds["persistence"] = X[te, -1]
                preds["linear AR(96)"] = ar_fit_predict(X, Y, idx, split_va)[te]
                for label, p in preds.items():
                    row(f"{label}, at lead {h}", Y[te], p)
            # Informer-style benchmarks often average over every lead 1..h.
            for h in (7, 18, 27):
                sq, ab = [], []
                for k in range(1, h + 1):
                    X, Y, idx = lagged(z, z, 96, k)
                    te = (idx >= lo) & (idx < hi)
                    e = ar_fit_predict(X, Y, idx, split_va)[te] - Y[te]
                    sq.append(np.mean(e**2))
                    ab.append(np.mean(np.abs(e)))
                print(f"  AR(96) averaged over leads 1..{h:<2d}: RMSE {np.sqrt(np.mean(sq)):.3f}  MAE {np.mean(ab):.3f}")


if __name__ == "__main__":
    sunspots()
    smoothing_leak()
    f107()


def conv1d_lstm_check():
    print("\n" + "=" * 90)
    print("4) Conv1D-LSTM paper: monthly mean, one step ahead; ASSUMPTION: cycle limits Dec 2008 / Dec 2019")
    d, v = clip(*silso("SN_m_tot_V2.0.txt"), dt.date(1749, 1, 1), dt.date(2026, 2, 28))
    split = int(np.sum(d < dt.date(2008, 12, 1)))
    for lags in (1, 12, 24, 132):
        X, Y, idx = lagged(v, v, lags, 1)
        pred = X[:, -1] if lags == 1 else ar_fit_predict(X, Y, idx, split)
        for name, a, b, pub in (("SC24", dt.date(2008, 12, 1), dt.date(2019, 11, 30), 10.17),
                                ("SC25", dt.date(2019, 12, 1), dt.date(2026, 2, 28), 13.92)):
            te = (d[idx] >= a) & (d[idx] <= b)
            label = "persistence" if lags == 1 else f"linear AR({lags})"
            row(f"{name} {label} (paper MAE {pub})", Y[te], pred[te])


conv1d_lstm_check()
