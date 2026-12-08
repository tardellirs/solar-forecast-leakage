"""Effect of the centred 13-month smoothing on deep models (CPU).

Same target (smoothed SSN), same chronological split, same test months; only the
information given to the model changes.

Run from the project root:
    python3 -I scripts/deep_leak.py --seeds 5 --out results/deep_leak.csv
"""
import argparse
import csv
import datetime as dt
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script directory
from pilot_baselines_lib import ar_fit_predict, clip, lagged, silso  # noqa: E402

LAGS, TEST_FRAC, VAL_FRAC, GAP = 24, 0.2, 0.1, 6
INPUTS = ("leaky_smoothed_t", "causal_smoothed_t-6", "causal_raw_t")
MODELS = ("LSTM", "GRU", "CNN", "CNN-GRU")
HORIZONS = (1, 6, 12)


def build(inputs, h):
    _, sm = clip(*silso("SN_ms_tot_V2.0.txt"), dt.date(1749, 7, 1), dt.date(2022, 12, 31))
    _, raw = clip(*silso("SN_m_tot_V2.0.txt"), dt.date(1749, 7, 1), dt.date(2022, 12, 31))
    split = int((1 - TEST_FRAC) * len(sm))
    known = np.r_[np.full(6, np.nan), sm[:-6]]  # smoothed value t needs raw data up to t+6
    x = {"leaky_smoothed_t": sm, "causal_smoothed_t-6": known, "causal_raw_t": raw}[inputs]
    return (*lagged(x, sm, LAGS, h), split)


def common_test(h):
    sets = []
    for name in INPUTS:
        _, _, idx, split = build(name, h)
        sets.append(set(idx[idx >= split].tolist()))
    return np.array(sorted(set.intersection(*sets)))


class Net(nn.Module):
    def __init__(self, kind, width=32):
        super().__init__()
        self.kind = kind
        if kind in ("CNN", "CNN-GRU"):
            self.conv = nn.Sequential(nn.Conv1d(1, width, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(width, width, 3, padding=1), nn.ReLU())
        if kind == "CNN":
            self.head = nn.Linear(width * LAGS, 1)
            return
        cell = nn.LSTM if kind == "LSTM" else nn.GRU
        self.rnn = cell(width if kind == "CNN-GRU" else 1, width, batch_first=True)
        self.head = nn.Linear(width, 1)

    def forward(self, x):  # x: (batch, LAGS)
        if self.kind == "CNN":
            return self.head(self.conv(x[:, None]).flatten(1))[:, 0]
        seq = self.conv(x[:, None]).transpose(1, 2) if self.kind == "CNN-GRU" else x[..., None]
        return self.head(self.rnn(seq)[0][:, -1])[:, 0]


def train_one(job):
    model, inputs, h, seed, max_epochs = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    start = time.time()
    X, Y, idx, split = build(inputs, h)
    # No training or validation target may use raw data reaching into the test period.
    fit_end = split - GAP
    val_start = int(fit_end * (1 - VAL_FRAC))
    tr, va = idx < val_start - GAP, (idx >= val_start) & (idx < fit_end)
    te = np.isin(idx, common_test(h))
    mu, sd = X[tr].mean(), X[tr].std()  # scaling from training data only
    Xs = torch.tensor((X - mu) / sd, dtype=torch.float32)
    Ys = torch.tensor((Y - mu) / sd, dtype=torch.float32)
    Xtr, Ytr = Xs[tr], Ys[tr]
    net = Net(model)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
    best, best_state, wait = np.inf, None, 0
    for epoch in range(max_epochs):
        net.train()
        for batch in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad()
            nn.functional.mse_loss(net(Xtr[batch]), Ytr[batch]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = nn.functional.mse_loss(net(Xs[va]), Ys[va]).item()
        sched.step(val)
        if val < best - 1e-6:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 25:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        err = net(Xs[te]).numpy() * sd + mu - Y[te]
    val_rmse = float(np.sqrt(best) * sd)
    return dict(model=model, inputs=inputs, horizon=h, seed=seed, epochs=epoch + 1,
                rmse=float(np.sqrt(np.mean(err**2))), mae=float(np.mean(np.abs(err))),
                n_test=int(te.sum()), seconds=round(time.time() - start, 1),
                val_rmse=val_rmse, err=err)


def linear_reference():
    rows = []
    for h in HORIZONS:
        for inputs in INPUTS:
            X, Y, idx, split = build(inputs, h)
            te = np.isin(idx, common_test(h))
            err = ar_fit_predict(X, Y, idx, split - GAP)[te] - Y[te]
            rows.append(dict(model="linear AR", inputs=inputs, horizon=h, seed=0, epochs=0,
                             rmse=float(np.sqrt(np.mean(err**2))), mae=float(np.mean(np.abs(err))),
                             n_test=int(te.sum()), seconds=0.0, val_rmse=0.0, err=err))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results/deep_leak.csv")
    a = ap.parse_args()
    jobs = [(m, i, h, s, a.epochs) for m in MODELS for i in INPUTS for h in HORIZONS for s in range(a.seeds)]
    rows = linear_reference()
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(train_one, jobs), 1):
            rows.append(r)
            if k % 20 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} runs", flush=True)
    np.savez_compressed(Path(a.out).with_suffix(".npz"), **{
        f"{r['model']}|{r['inputs']}|{r['horizon']}|{r['seed']}": r["err"] for r in rows})
    for r in rows:
        del r["err"]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["horizon"], r["inputs"], r["model"], r["seed"])))
    print(f"\n{'horizon':>7} {'model':10} " + " ".join(f"{i:>22}" for i in INPUTS) + "   (test RMSE, mean±sd)")
    for h in HORIZONS:
        for m in ("linear AR", *MODELS):
            cells = []
            for i in INPUTS:
                v = [r["rmse"] for r in rows if (r["model"], r["inputs"], r["horizon"]) == (m, i, h)]
                cells.append(f"{np.mean(v):13.2f} ± {np.std(v):5.2f}")
            print(f"{h:>7} {m:10} " + " ".join(f"{c:>22}" for c in cells))
    n = {h: len(common_test(h)) for h in HORIZONS}
    capped = sum(r["epochs"] >= a.epochs for r in rows)
    print(f"\ntest months per horizon: {n}; runs that hit the epoch limit: {capped}")


if __name__ == "__main__":
    main()
