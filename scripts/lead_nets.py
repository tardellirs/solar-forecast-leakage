"""Protocol section 6.2, stage 2: LSTM and DLinear on the effective-lead curve.

Same rows, segments, gaps and rolling origin as lead_curve.py (imported from it).
Per (test cycle, lead, input set, model):
  1. every grid configuration is trained on the training segment with 3 seeds, early stopping on
     validation; the configuration with the lowest mean validation RMSE is chosen;
  2. the chosen configuration is refit on train+validation for the median best epoch count, with
     10 seeds, and evaluated on the test cycle as the mean of the 10 predictions (ensemble).
The test RMSE of every configuration's 3-seed train-only ensemble is also recorded, to report
"chosen on validation" next to "best on test" (protocol 6.4 / 8).

Run from the project root:
    python3 -I scripts/lead_nets.py --workers 64            # full run
    python3 -I scripts/lead_nets.py --cycles 24 --workers 8 # timing of one origin
"""
import argparse
import csv
import itertools
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))  # -I drops the script directory
from lead_curve import MINS, rows, segment  # noqa: E402

LEADS = (1, 6, 12, 24)
INPUT_SETS = ("A", "B")
GRID = {"LSTM": [dict(width=w, lr=lr, p=p) for w, lr, p in itertools.product((32, 64), (1e-3, 3e-3), (24, 132))],
        "DLinear": [dict(width=0, lr=lr, p=p) for lr, p in itertools.product((1e-3, 3e-3), (24, 132))]}
SELECT_SEEDS, FINAL_SEEDS = 3, 10
MAX_EPOCHS, PATIENCE, BATCH = 300, 25, 64


class LSTMNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.rnn = nn.LSTM(1, width, batch_first=True)
        self.head = nn.Linear(width, 1)

    def forward(self, x):  # x: (batch, p), oldest lag first
        return self.head(self.rnn(x[..., None])[0][:, -1])[:, 0]


class DLinear(nn.Module):
    """Zeng et al. (2022): moving-average trend + remainder, one linear map each (direct, one output)."""

    def __init__(self, p, kernel=25):
        super().__init__()
        self.pad = (kernel - 1) // 2
        self.avg = nn.AvgPool1d(kernel, stride=1)
        self.trend, self.season = nn.Linear(p, 1), nn.Linear(p, 1)

    def forward(self, x):
        padded = torch.cat([x[:, :1].repeat(1, self.pad), x, x[:, -1:].repeat(1, self.pad)], 1)
        trend = self.avg(padded[:, None])[:, 0]
        return (self.trend(trend) + self.season(x - trend))[:, 0]


def make(model, cfg):
    return LSTMNet(cfg["width"]) if model == "LSTM" else DLinear(cfg["p"])


def tensors(X, y, mu, sd):
    # rows() gives lag 0 (most recent) first; the networks read oldest first
    return (torch.tensor((X[:, ::-1] - mu) / sd, dtype=torch.float32),
            torch.tensor((y - mu) / sd, dtype=torch.float32))


def train(model, cfg, seed, Xtr, ytr, Xva=None, yva=None, epochs=None):
    """Early stopping on (Xva, yva) if given, else a fixed number of epochs. Returns (net, best_epoch)."""
    torch.manual_seed(seed)
    net = make(model, cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    best, best_state, best_epoch, wait = np.inf, None, 0, 0
    for epoch in range(1, (epochs or MAX_EPOCHS) + 1):
        net.train()
        for b in torch.randperm(len(Xtr)).split(BATCH):
            opt.zero_grad()
            nn.functional.mse_loss(net(Xtr[b]), ytr[b]).backward()
            opt.step()
        if Xva is None:
            continue
        net.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(net(Xva), yva).item()
        if v < best - 1e-7:
            best, best_epoch, wait = v, epoch, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, (best_epoch if Xva is not None else epochs)


def predict(net, X):
    net.eval()
    with torch.no_grad():
        return net(X).numpy()


def job(spec):
    cycle, lead, inputs, model = spec
    torch.set_num_threads(1)
    start = time.time()
    val_lo, test_lo, test_hi = MINS[cycle - 2], MINS[cycle], MINS[cycle + 1]
    base_seed = zlib.crc32(f"{cycle}|{lead}|{inputs}|{model}".encode()) % 10**6  # stable across runs
    configs = []
    for k, cfg in enumerate(GRID[model]):
        Xtr, ytr, _ = rows(lead, cfg["p"], inputs, segment(0, val_lo, lead, val_lo))
        Xva, yva, _ = rows(lead, cfg["p"], inputs, segment(val_lo, test_lo, lead, test_lo))
        Xte, yte, tte = rows(lead, cfg["p"], inputs, np.arange(test_lo, test_hi))
        mu, sd = Xtr.mean(), Xtr.std()  # training rows only
        tr, va, te = tensors(Xtr, ytr, mu, sd), tensors(Xva, yva, mu, sd), tensors(Xte, yte, mu, sd)
        vals, epochs, preds = [], [], []
        for s in range(SELECT_SEEDS):
            net, ep = train(model, cfg, base_seed + 100 * k + s, *tr, *va)
            vals.append(np.sqrt(np.mean((predict(net, va[0]) - va[1].numpy()) ** 2)) * sd)
            epochs.append(ep)
            preds.append(predict(net, te[0]) * sd + mu)
        test_rmse = np.sqrt(np.mean((np.mean(preds, 0) - yte) ** 2))
        configs.append(dict(cfg=cfg, val=float(np.mean(vals)), epochs=int(np.median(epochs)),
                            test_trainonly=float(test_rmse)))
    chosen = min(configs, key=lambda c: c["val"])
    cfg = chosen["cfg"]
    Xfit, yfit, _ = rows(lead, cfg["p"], inputs, segment(0, test_lo, lead, test_lo))
    Xte, yte, tte = rows(lead, cfg["p"], inputs, np.arange(test_lo, test_hi))
    mu, sd = Xfit.mean(), Xfit.std()
    fit, te = tensors(Xfit, yfit, mu, sd), tensors(Xte, yte, mu, sd)
    preds = [predict(train(model, cfg, base_seed + 10_000 + s, *fit, epochs=chosen["epochs"])[0], te[0]) * sd + mu
             for s in range(FINAL_SEEDS)]
    ens = np.mean(preds, 0)
    best_test = min(configs, key=lambda c: c["test_trainonly"])
    return dict(cycle=cycle, lead=lead, inputs=inputs, model=model, n=len(yte),
                sse=float(np.sum((ens - yte) ** 2)), rmse=float(np.sqrt(np.mean((ens - yte) ** 2))),
                cfg=f"w{cfg['width']}_lr{cfg['lr']}_p{cfg['p']}", epochs=chosen["epochs"],
                val_rmse=chosen["val"], chosen_trainonly_test=chosen["test_trainonly"],
                best_trainonly_test=best_test["test_trainonly"],
                seconds=round(time.time() - start, 1)), (spec, tte, ens, np.array(preds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--cycles", type=int, nargs="*", default=list(range(12, 25)))
    ap.add_argument("--out", default="results/lead_nets")
    a = ap.parse_args()
    specs = [(c, L, i, m) for m in ("LSTM", "DLinear") for c in a.cycles for L in LEADS for i in INPUT_SETS]
    rec, arrays, t0 = [], {}, time.time()
    with Pool(a.workers) as pool:  # LSTM jobs are listed first: the slow ones start early
        for k, (r, (spec, tau, ens, preds)) in enumerate(pool.imap_unordered(job, specs), 1):
            rec.append(r)
            key = "|".join(map(str, spec))
            arrays[key + "|tau"], arrays[key + "|ens"], arrays[key + "|seeds"] = tau, ens, preds
            print(f"{k}/{len(specs)} {key} {r['seconds']}s (elapsed {time.time() - t0:.0f}s)", flush=True)
    rec.sort(key=lambda r: (r["model"], r["inputs"], r["lead"], r["cycle"]))
    out = ROOT / a.out
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec[0]))
        w.writeheader()
        w.writerows(rec)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
