"""Protocol section 7, stage 2: the decomposition matrix with networks (LSTM, DLinear) on monthly SSN.

Revised 2026-12-07 after an internal code review (docs/desvios.md, D7-D9). Same experiment:
same series, target (original SSN at tau = t + h), rolling origin, common first fitting row, mode
sources (imported from decomp_matrix.py), alpha = 1000, grid, seeds, early stopping and refit rule.
The changes are marked "# N<n>" (numbers of the internal review):

  N1  The unit of work is no longer one cell (cycle, lead, where, use, model) but
        selection task = (cell, grid configuration, component)        3 seeds, early stopping
        refit task     = (cell, component, seed)                      fixed epochs
      so the longest task is 3 trainings instead of 136 (LSTM mode_sum: 8 x 4 x 3 + 4 x 10). The
      arithmetic of a cell is unchanged; only the scheduling is. Cells are fed to the pool through
      a sliding window, cheap and main cells first, so finished cells accumulate from the start.
  N2  Every finished cell is written at once to <out>_parts/ and the CSV is flushed; a rerun with
      the same --out resumes (finished cells are skipped). Nothing is lost if the run is stopped.
  N3  Selection follows lead_nets.py literally: mean over the 3 seeds of the validation RMSE (for
      mode_sum, seed s of every mode network is summed). The RMSE of the 3-seed mean, which the
      first version used, is recorded as val_rmse_ens.
  N4  Selection seeds differ between mode networks (base + 1000 * component + 100 * config + seed);
      the first version gave the K mode networks of a configuration the same initial weights.
      Cells with one component (none, modes_channels) keep exactly the seeds of the first version.
  N5  Use "modes_plus_raw" (raw lags as one more input channel, target the series): the level
      "modos como atributos extras" of the plan matrix (6.3), which the first version left out and
      which is the closest analogue of the published VMD-(SOBI)-DLinear design (mode-derived
      features concatenated with the original series). DLinear by default; LSTM with --uses-lstm.
  N6  Non-finite inputs, losses or predictions raise (the first version checked only the fit and
      validation inputs; a NaN test prediction would have gone into the mean silently).
  N7  <out>_blocks.csv: iterations, convergence, centre period and standard deviation of every
      mode of the global and separate blocks, and the largest ratio between the centre period of
      mode k in the evaluation block and in the fitting block ("switch"): in the linear run the
      explosions of "separate" are the cells where mode k is a different band in the two blocks.
  N8  A failing task is logged and its cell is dropped; the run continues (exit code 1).

Prediction layout (unchanged, read by inference.py):
    <out>_pred/<model>/ssn_<where>_a<1000|0>_c<cycle>.npz, keys tau, y, "h<h>|<use>|float32",
    "seeds|h<h>|<use>".

    python3 -I scripts/decomp_nets.py --workers 180                  # full
    python3 -I scripts/decomp_nets.py --smoke --workers 4 --out /tmp/x --wheres none global separate
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zlib  # noqa: E402
from collections import deque  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from functools import lru_cache  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import decomp_matrix as dm  # noqa: E402

SERIES, ALPHA, K = "ssn", 1000.0, dm.K
WHERES = ("none", "global", "separate", "causal_fixed", "causal_expand")
USES = {"LSTM": ("mode_sum", "modes_channels"), "DLinear": ("mode_sum", "modes_channels", "modes_plus_raw")}  # N5
MODELS = ("LSTM", "DLinear")
LEADS = (1, 6, 12, 24)
CYCLES = tuple(range(12, 25))
GRID = {"LSTM": [dict(width=w, lr=lr, p=p) for w, lr, p in itertools.product((32, 64), (1e-3, 3e-3), (24, 132))],
        "DLinear": [dict(width=0, lr=lr, p=p) for lr, p in itertools.product((1e-3, 3e-3), (24, 132))]}
SELECT_SEEDS, FINAL_SEEDS = 3, 10
MAX_EPOCHS, PATIENCE, BATCH = 300, 25, 64
SMOKE = dict(cycles=(24,), leads=(12,), select_seeds=2, final_seeds=2, max_epochs=2)


# ---------------------------------------------------------------- networks (as in the first version)
class LSTMNet(nn.Module):
    def __init__(self, width, cin):
        super().__init__()
        self.rnn = nn.LSTM(cin, width, batch_first=True)
        self.head = nn.Linear(width, 1)

    def forward(self, x):  # x: (batch, channels, p), oldest lag first
        return self.head(self.rnn(x.transpose(1, 2))[0][:, -1])[:, 0]


class DLinear(nn.Module):
    """Zeng et al. (2022) trend / remainder split, one linear map each, over all channels at once.
    With one output this is a linear autoregression fitted by Adam with early stopping; with several
    channels it is NOT the channel-independent DLinear of the original paper (docs/desvios.md, D7)."""

    def __init__(self, p, cin, kernel=25):
        super().__init__()
        self.pad = (kernel - 1) // 2
        self.avg = nn.AvgPool1d(kernel, stride=1)
        self.trend, self.season = nn.Linear(cin * p, 1), nn.Linear(cin * p, 1)

    def forward(self, x):  # (batch, channels, p)
        padded = torch.cat([x[..., :1].repeat(1, 1, self.pad), x, x[..., -1:].repeat(1, 1, self.pad)], 2)
        trend = self.avg(padded)
        return (self.trend(trend.flatten(1)) + self.season((x - trend).flatten(1)))[:, 0]


def make(model, cfg, cin):
    return LSTMNet(cfg["width"], cin) if model == "LSTM" else DLinear(cfg["p"], cin)


def train(model, cfg, cin, seed, Xtr, ytr, Xva=None, yva=None, epochs=None, max_epochs=MAX_EPOCHS):
    """Early stopping on (Xva, yva) if given, else a fixed number of epochs. Returns (net, best_epoch)."""
    torch.manual_seed(seed)
    net = make(model, cfg, cin)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    best, best_state, best_epoch, wait_ = np.inf, None, 0, 0
    for epoch in range(1, (epochs or max_epochs) + 1):
        net.train()
        for b in torch.randperm(len(Xtr)).split(BATCH):
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(Xtr[b]), ytr[b])
            if not torch.isfinite(loss):  # N6
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            opt.step()
        if Xva is None:
            continue
        net.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(net(Xva), yva).item()
        if v < best - 1e-7:
            best, best_epoch, wait_ = v, epoch, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            wait_ += 1
            if wait_ >= PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, (best_epoch if Xva is not None else epochs)


def predict(net, X):
    net.eval()
    with torch.no_grad():
        out = net(X).numpy().astype(float)
    if not np.isfinite(out).all():  # N6
        raise FloatingPointError("non-finite prediction")
    return out


# ---------------------------------------------------------------- data
def segments(cycle):
    freq, x, mins = dm.series_set(False)[0][SERIES]
    cfg = dm.CFG[freq]
    val_lo, test_lo, test_hi = mins[cycle - cfg["n_val"]], mins[cycle], mins[cycle + 1]
    first = dm.first_row(freq, "none", "common")  # 420: the same for every "where"
    return (x, np.arange(first, val_lo), np.arange(val_lo, test_lo), np.arange(first, test_lo),
            np.arange(test_lo, test_hi))


def block_bounds(cycle):
    freq, x, mins = dm.series_set(False)[0][SERIES]
    cfg = dm.CFG[freq]
    val_lo, test_lo, test_hi = mins[cycle - cfg["n_val"]], mins[cycle], mins[cycle + 1]
    look = max(cfg["lags"]) + max(cfg["leads"])
    return {"train": (0, val_lo), "val": (val_lo - look, test_lo), "train+val": (0, test_lo),
            "test": (test_lo - look, test_hi)}


@lru_cache(maxsize=4)
def sources(where, cycle, cache_dir):
    """Mode sources for selection (fit = train, eval = validation) and for the final fit, built
    exactly as in decomp_matrix._task. Cached per worker process (N1: many small tasks per cell)."""
    freq, x, mins = dm.series_set(False)[0][SERIES]
    if where == "none":
        return None, None
    if where == "global":
        g = dm.decompose_block(x, 0, len(x), ALPHA)[0]
        s = dm.Source(where, x, {"fit": g, "eval": g})
        return s, s
    if where == "separate":
        b = {k: dm.decompose_block(x, lo, hi, ALPHA)[0] for k, (lo, hi) in block_bounds(cycle).items()}
        return (dm.Source(where, x, {"fit": b["train"], "eval": b["val"]}),
                dm.Source(where, x, {"fit": b["train+val"], "eval": b["test"]}))
    feats = dm.load_cache(dm.cache_path(Path(cache_dir), SERIES, where, ALPHA), x, dm.CFG[freq]["causal"][where])[0]
    s = dm.Source(where, x, causal=feats)
    return s, s


def n_components(use):
    return K if use == "mode_sum" else 1


def components(use, x, src, role, t, tau, p):
    """List of (X (rows, channels, p) oldest lag first, y) whose predictions are summed."""
    raw = dm.raw_lags(x, t, p)[:, None, ::-1]
    if src is None:
        return [(raw, x[tau])]
    M = src.mode_lags(role, t, p)[:, :, ::-1]
    if use == "mode_sum":
        Y = src.mode_target(role, tau)
        return [(M[:, k:k + 1], Y[:, k]) for k in range(K)]
    if use == "modes_plus_raw":  # N5
        return [(np.concatenate([raw, M], 1), x[tau])]
    return [(M, x[tau])]  # modes_channels


def scaled(X, y, ref):
    """Standardise with the statistics of the fitting component ref = (Xref, yref): per channel, fit rows only."""
    Xr, yr = ref
    if not (np.isfinite(X).all() and np.isfinite(Xr).all() and np.isfinite(yr).all()):  # N6
        raise FloatingPointError("non-finite input or target")
    mu, sd = Xr.mean((0, 2), keepdims=True), Xr.std((0, 2), keepdims=True)
    sd[sd == 0] = 1
    ym, ys = yr.mean(), yr.std() or 1.0
    Xt = torch.tensor(np.ascontiguousarray((X - mu) / sd), dtype=torch.float32)
    yt = None if y is None else torch.tensor((y - ym) / ys, dtype=torch.float32)
    return Xt, yt, ym, ys


def base_seed(cell):
    return zlib.crc32("|".join(map(str, cell)).encode()) % 10**6  # the first version's rule


# ---------------------------------------------------------------- tasks
def _init_worker(n_iter):
    dm._init(n_iter)
    torch.set_num_threads(1)


def run_task(spec):
    try:
        return ("ok", (sel_task if spec[0] == "sel" else fin_task)(*spec[1:]))
    except Exception:  # N8
        return ("error", traceback.format_exc())


def sel_task(cell, k, j, opts):
    """One grid configuration, one component: opts['select_seeds'] early-stopped trainings on the training segment."""
    cycle, h, where, use, model = cell
    start = time.time()
    cfg = GRID[model][k]
    p = cfg["p"]
    x, tr, va, _, te = segments(cycle)
    src_sel, src_fin = sources(where, cycle, opts["cache"])
    Xa, ya = components(use, x, src_sel, "fit", tr - h, tr, p)[j]
    Xb, yb = components(use, x, src_sel, "eval", va - h, va, p)[j]
    Xc, _ = components(use, x, src_fin, "eval", te - h, te, p)[j]
    A, ay, ym, ys = scaled(Xa, ya, (Xa, ya))
    B, by, _, _ = scaled(Xb, yb, (Xa, ya))
    C, _, _, _ = scaled(Xc, None, (Xa, ya))
    vp, tp, ep = [], [], []
    for s in range(opts["select_seeds"]):
        seed = base_seed(cell) + 1000 * j + 100 * k + s  # N4
        net, e = train(model, cfg, Xa.shape[1], seed, A, ay, B, by, max_epochs=opts["max_epochs"])
        vp.append(predict(net, B) * ys + ym)
        tp.append(predict(net, C) * ys + ym)
        ep.append(e)
    return dict(val=np.array(vp), test=np.array(tp), epochs=ep, seconds=time.time() - start)


def fin_task(cell, k, j, s, epochs, opts):
    """One component, one seed: refit on train + validation for a fixed number of epochs."""
    cycle, h, where, use, model = cell
    start = time.time()
    cfg = GRID[model][k]
    p = cfg["p"]
    x, _, _, fit_all, te = segments(cycle)
    _, src_fin = sources(where, cycle, opts["cache"])
    Xa, ya = components(use, x, src_fin, "fit", fit_all - h, fit_all, p)[j]
    Xc, _ = components(use, x, src_fin, "eval", te - h, te, p)[j]
    A, ay, ym, ys = scaled(Xa, ya, (Xa, ya))
    C, _, _, _ = scaled(Xc, None, (Xa, ya))
    net, _ = train(model, cfg, Xa.shape[1], base_seed(cell) + 10_000 + 100 * j + s, A, ay, epochs=epochs)
    return dict(test=predict(net, C) * ys + ym, seconds=time.time() - start)


# ---------------------------------------------------------------- cell bookkeeping (main process)
def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def choose(cell, sel, opts):
    """N3: lead_nets.py rule. sel[(k, j)] -> task result. Returns (k, epochs per component, summary of every config)."""
    cycle, h, where, use, model = cell
    x, _, va, _, te = segments(cycle)
    configs = []
    for k in range(len(GRID[model])):
        parts = [sel[(k, j)] for j in range(n_components(use))]
        val = sum(q["val"] for q in parts)    # (seeds, n_val): seed s summed over components
        test = sum(q["test"] for q in parts)
        configs.append(dict(k=k, val=float(np.mean([rmse(v, x[va]) for v in val])), val_ens=rmse(val.mean(0), x[va]),
                            epochs=[max(1, int(np.median(q["epochs"]))) for q in parts],
                            test_trainonly=rmse(test.mean(0), x[te])))
    return min(configs, key=lambda c: c["val"]), configs


def finish(cell, chosen, configs, fin, cpu, opts):
    cycle, h, where, use, model = cell
    x, _, _, fit_all, te = segments(cycle)
    seeds = np.array([sum(fin[(j, s)]["test"] for j in range(n_components(use))) for s in range(opts["final_seeds"])])
    ens = seeds.mean(0)
    err = ens - x[te]
    cfg = GRID[model][chosen["k"]]
    rec = dict(cycle=cycle, lead=h, where=where, use=use, model=model, n=len(te), n_fit=len(fit_all),
               sse=float(err @ err), sae=float(np.abs(err).sum()), rmse=rmse(ens, x[te]),
               cfg=f"w{cfg['width']}_lr{cfg['lr']}_p{cfg['p']}", epochs="/".join(map(str, chosen["epochs"])),
               val_rmse=chosen["val"], val_rmse_ens=chosen["val_ens"], chosen_trainonly_test=chosen["test_trainonly"],
               best_trainonly_test=min(c["test_trainonly"] for c in configs),
               rmse_seed_min=float(min(rmse(s, x[te]) for s in seeds)), rmse_seed_max=float(max(rmse(s, x[te]) for s in seeds)),
               cpu_seconds=round(cpu, 1))
    return rec, dict(tau=te, y=x[te], ens=ens, seeds=seeds)


def cell_name(cell):
    return "c{}_h{}_{}_{}_{}".format(*cell)


def block_diagnostics(out, cycles):
    """N7: convergence, centre period and amplitude of every mode of the global and separate blocks."""
    freq, x, mins = dm.series_set(False)[0][SERIES]

    def describe(lo, hi):
        m, n, conv = dm.decompose_block(x, lo, hi, ALPHA)
        per, sd = [], []
        for k in m:
            k = k[np.isfinite(k)]
            pw = np.abs(np.fft.rfft(k)) ** 2
            per.append(1 / (np.fft.rfftfreq(len(k)) @ pw / pw.sum()))
            sd.append(k.std())
        return n, bool(conv), per, sd

    rows, ref = [], {}
    for c in ("all",) + tuple(cycles):
        bounds = {"all": (0, len(x))} if c == "all" else block_bounds(c)
        for label, (lo, hi) in bounds.items():
            n, conv, per, sd = describe(lo, hi)
            ref[(c, label)] = per
            row = dict(where="global" if c == "all" else "separate", cycle=c, block=label, lo=lo, hi=hi, iters=n, converged=conv)
            row.update({f"period{k}": round(per[k], 1) for k in range(K)})
            row.update({f"sd{k}": round(sd[k], 2) for k in range(K)})
            rows.append(row)
    for row in rows:  # evaluation block against the block its model is fitted on
        fit = {"val": "train", "test": "train+val"}.get(row["block"])
        row["switch"] = "" if fit is None else round(max(
            max(a / b, b / a) for a, b in zip(ref[(row["cycle"], row["block"])][1:], ref[(row["cycle"], fit)][1:])), 2)
    with open(f"{out}_blocks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true", help="plumbing test: cycle 24, lead 12, 2 epochs, 2 + 2 seeds")
    ap.add_argument("--out", default="results/decomp_nets")
    ap.add_argument("--cache", help="decomp_matrix causal cache directory (default cache_v2/)")
    ap.add_argument("--wheres", nargs="*", default=list(WHERES))
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--uses-lstm", nargs="*", default=list(USES["LSTM"]))
    ap.add_argument("--uses-dlinear", nargs="*", default=list(USES["DLinear"]))
    a = ap.parse_args()
    t0 = time.time()
    q = SMOKE if a.smoke else {}
    cache = Path(a.cache) if a.cache else ROOT / "cache_v2"
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    parts = Path(f"{out}_parts")
    parts.mkdir(parents=True, exist_ok=True)
    opts = dict(cache=str(cache), select_seeds=q.get("select_seeds", SELECT_SEEDS),
                final_seeds=q.get("final_seeds", FINAL_SEEDS), max_epochs=q.get("max_epochs", MAX_EPOCHS))
    cycles, leads = q.get("cycles", CYCLES), q.get("leads", LEADS)
    uses = {"LSTM": a.uses_lstm, "DLinear": a.uses_dlinear}
    log = open(f"{out}.log", "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    cells = [(c, h, w, u, m) for m in a.models for w in a.wheres for u in (("direct",) if w == "none" else uses[m])
             for c in cycles for h in leads]
    # N1: cheap and main cells first: DLinear, LSTM none, LSTM mode_sum, the other LSTM uses; late (long) cycles first
    rank = {"direct": 0, "mode_sum": 1}
    cells.sort(key=lambda s: (s[4] != "DLinear", rank.get(s[3], 2), -s[0], s[1]))
    say(f"options: {vars(a)}; {opts}; {len(cells)} cells")
    freq, x, mins = dm.series_set(False)[0][SERIES]
    for row in block_diagnostics(out, cycles):  # N7
        if row["switch"] != "" and row["switch"] > 2:
            say(f"  mode switch: cycle {row['cycle']} block {row['block']}: centre periods "
                + " ".join(str(row[f'period{k}']) for k in range(K)) + f" (ratio to the fitting block up to {row['switch']})")
    kinds = [w for w in a.wheres if w.startswith("causal")]
    if kinds:
        with Pool(a.workers, initializer=dm._init, initargs=(dm.vmd_core.N_ITER,)) as pool:
            for kind in kinds:
                _, iters = dm.causal_cache(pool, SERIES, freq, x, ALPHA, kind, cache)
                say(f"[{time.time() - t0:6.0f}s] cache {kind}: {int(np.sum(iters > 0))} decompositions, "
                    f"{int(np.sum(iters[iters > 0] >= dm.vmd_core.N_ITER - 1))} hit the iteration limit")

    done, failed, state, pending = {}, [], {}, {}
    queue = deque()
    for cell in cells:  # N2: resume
        f = parts / f"{cell_name(cell)}.npz"
        if f.exists():
            d = np.load(f)
            done[cell] = (json.loads(str(d["rec"])), {k: d[k] for k in ("tau", "y", "ens", "seeds")})
        else:
            queue.append(cell)
    say(f"{len(done)} cells already in {parts.name}/, {len(queue)} to run")
    csv_path = Path(f"{out}.csv")

    def write_csv():
        recs = sorted(done.values(), key=lambda v: (v[0]["model"], v[0]["where"], v[0]["use"], v[0]["lead"], v[0]["cycle"]))
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(recs[0][0]))
            w.writeheader()
            w.writerows(r for r, _ in recs)

    with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(dm.vmd_core.N_ITER,)) as ex:
        def submit(kind, cell, *args):
            pending[ex.submit(run_task, (kind, cell, *args, opts))] = (kind, cell, args)

        def fill():
            while queue and len(pending) < 3 * a.workers:
                cell = queue.popleft()
                state[cell] = dict(sel={}, fin={}, cpu=0.0)
                # long configurations first (p = 132, width 64)
                order = sorted(range(len(GRID[cell[4]])), key=lambda k: -GRID[cell[4]][k]["p"] * (GRID[cell[4]][k]["width"] + 32))
                for k in order:
                    for j in range(n_components(cell[3])):
                        submit("sel", cell, k, j)

        fill()
        n_cpu = 0.0
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                kind, cell, args = pending.pop(fut)
                status, res = fut.result()
                st = state.get(cell)
                if st is None:
                    continue  # its cell already failed
                if status == "error":
                    failed.append(cell)
                    del state[cell]
                    say(f"TASK FAILED {kind} {cell} {args}\n{res}")
                    continue
                st["cpu"] += res["seconds"]
                n_cpu += res["seconds"]
                if kind == "sel":
                    st["sel"][args] = res
                    if len(st["sel"]) == len(GRID[cell[4]]) * n_components(cell[3]):
                        st["chosen"], st["configs"] = choose(cell, st["sel"], opts)
                        st["sel"] = None  # free the arrays
                        for j in range(n_components(cell[3])):
                            for s in range(opts["final_seeds"]):
                                submit("fin", cell, st["chosen"]["k"], j, s, st["chosen"]["epochs"][j])
                else:
                    st["fin"][(args[1], args[2])] = res
                    if len(st["fin"]) == n_components(cell[3]) * opts["final_seeds"]:
                        rec, arrays = finish(cell, st["chosen"], st["configs"], st["fin"], st["cpu"], opts)
                        np.savez_compressed(parts / f"{cell_name(cell)}.npz", rec=json.dumps(rec), **arrays)  # N2
                        done[cell] = (rec, arrays)
                        del state[cell]
                        write_csv()
                        el = time.time() - t0
                        say(f"[{el:6.0f}s] {len(done)}/{len(cells)} {cell_name(cell)} cfg {rec['cfg']} epochs {rec['epochs']} "
                            f"rmse {rec['rmse']:.2f} cpu {rec['cpu_seconds']:.0f}s (total cpu {n_cpu / 3600:.1f} h, "
                            f"{n_cpu / max(el, 1):.0f} busy workers)")
            fill()

    groups = {}
    for cell, (rec, arr) in done.items():
        cycle, lead, where, use, model = cell
        d = groups.setdefault((model, where, cycle), {})
        d["tau"], d["y"] = arr["tau"], arr["y"]
        d[f"h{lead}|{use}|float32"] = arr["ens"].astype(np.float32)
        d[f"seeds|h{lead}|{use}"] = arr["seeds"].astype(np.float32)
    for (model, where, cycle), d in groups.items():
        folder = Path(f"{out}_pred") / model
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / f"{SERIES}_{where}_a{0 if where == 'none' else int(ALPHA)}_c{cycle}.npz", **d)
    say(f"done in {time.time() - t0:.0f}s, {len(done)}/{len(cells)} cells, {len(failed)} failed cells")
    sys.exit(1 if failed or len(done) < len(cells) else 0)


if __name__ == "__main__":
    main()
