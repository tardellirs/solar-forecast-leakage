"""Protocol section 7, stage 1 (linear models): where and how a VMD decomposition is applied.

Revised 2026-12-07 after an internal code review, before the final run (docs/desvios.md).

Same experiment and same arithmetic as the original; the changes are listed here and marked "# R<n>"
in the code (numbers of the internal review):

  R1  BLAS/OpenMP threads pinned to 1 per process BEFORE numpy is imported (180 workers x N threads
      otherwise oversubscribe the machine during the SVDs).
  R2  One common first training row per frequency for every "where" (monthly 420, daily 2171), so
      that none / global / separate / causal are fitted on the same target months. `--first own`
      restores the original behaviour (156 / 288 / 420).
  R3  Convergence of the global and separate block decompositions is recorded
      (<out>_blocks.csv); the original discarded it (protocol 7: "registrar convergencia de cada
      decomposicao").
  R4  Causal caches carry a checksum of the series, the window and the iteration limit, verified
      on every load; a few cached origins are recomputed after caching. Caches go to cache_v2/.
  R5  Test predictions of the configuration chosen on validation are saved per task
      (<out>_pred/*.npz) and the absolute error is recorded, so MAE, skill, Diebold-Mariano and
      the block bootstrap of protocol 8 do not need a second run.
  R6  Two optional uses (`--extras`), both controls for reading mode_sum:
        raw_to_sum      raw lags predict the SUM of the mode targets (isolates the effect of the
                        smoothed training target from the effect of mode features)
        mode_sum_resid  mode_sum plus one more ridge for the reconstruction residual x - sum(modes)
      They are additions to the frozen matrix: log them in protocol section 10 if used.
  R7  `--niter` sets the VMD iteration limit (default 500 = vmdpy). Use e.g. `--niter 5000
      --only ar1` for the sensitivity of the AR(1) control. `--only` restricts the series.
  R8  A failing task is logged with its spec and traceback and the run continues (exit code 1 at
      the end) instead of losing the whole run on one assertion.
  R9  The diagnostics add the theoretical h-step RMSE of the AR(1) control.

Run from the project root:
    python3 -I scripts/decomp_matrix.py --workers 180 --extras          # full
    python3 -I scripts/decomp_matrix.py --quick --workers 6 --extras    # small local check
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):  # R1: before numpy
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import gzip  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zlib  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))  # -I drops the script directory
import vmd_core  # noqa: E402
from lead_curve import MINIMA  # noqa: E402  official SILSO minima (imports scipy, reads the SSN files)
from vmd_core import vmd  # noqa: E402
import decomp_alt  # noqa: E402  (MODWT, CEEMDAN; D23)

K = int(os.environ.get("SOLAR_K", "4"))  # number of VMD modes; SOLAR_K=8 is the sensitivity run (D22)
# decomposition method (D23): vmd (default), or modwt / ceemdan from decomp_alt.py, both with four components;
# they have no bandwidth penalty, so a single placeholder alpha 0 labels their cells
METHOD = os.environ.get("SOLAR_METHOD", "vmd")
assert METHOD in ("vmd", "modwt", "ceemdan", "modwt_bc") and (METHOD == "vmd" or K == 4)
ALPHAS = (200.0, 1000.0, 5000.0) if METHOD == "vmd" else (0.0,)
CONTROL_ALPHA = 1000.0 if METHOD == "vmd" else 0.0
LAMBDAS = (1e-6, 1e-4, 1e-2, 1.0, 100.0)  # multiplied by the number of training rows
PRECISIONS = ("float64", "float32")
USES = ("mode_sum", "modes_plus_raw", "all_modes_direct")
if METHOD == "modwt_bc":  # D25: coefficients that do not sum to the series; only the uses that read them as features
    USES = ("modes_plus_raw", "all_modes_direct")
EXTRA_USES = ("raw_to_sum", "mode_sum_resid")  # R6
N_SURROGATES = 20
RESERVE = dt.date(2023, 1, 1)
# Protocol sensitivity analyses (sections 1 and 3), chosen by the environment so that inference.py sees the same
# series: SOLAR_SENS=ssn1849 (sunspot record from 1849; test cycles 15-24, see below) or f107adj (adjusted F10.7).
SENS = os.environ.get("SOLAR_SENS", "")
assert SENS in ("", "ssn1849", "f107adj"), SENS
SSN_START = 1849 if SENS == "ssn1849" else 1749

CFG = {
    "monthly": dict(leads=(1, 6, 12, 24), lags=(24, 132), tests=range(15 if SENS == "ssn1849" else 12, 25), n_val=2,
                    causal={"causal_fixed": 132, "causal_expand": None}, min_expand=264),
    "daily": dict(leads=(1, 7, 18, 27), lags=(27, 96), tests=range(22, 25), n_val=1,
                  causal={"causal_fixed": 96, "causal_long": 2048}),
}


if METHOD == "modwt_bc":
    # D25: the fixed window keeps 132 usable coefficients after the BC_LEN boundary values (and an even length);
    # with one-sided filters the expanding window equals one transform of the whole record, so global and
    # separate add nothing and are not run
    CFG["monthly"]["causal"] = {"causal_fixed": 132 + decomp_alt.BC_LEN + 1, "causal_expand": None}
WHERES = ("none", "global", "separate") if METHOD != "modwt_bc" else ("none",)


def first_row(freq, where, mode):
    """First target index used for fitting. R2: 'common' = the largest requirement of any 'where'."""
    cfg = CFG[freq]
    base = max(cfg["lags"]) + max(cfg["leads"])
    need = {w: (v or cfg.get("min_expand", 0)) for w, v in cfg["causal"].items()}
    if mode == "common":
        return base + max(need.values())
    return base + need.get(where, 0)


# ---------------------------------------------------------------- data
def load_ssn():
    vals = []
    for line in (ROOT / "data/SN_m_tot_V2.0.txt").read_text().splitlines():
        p = line.split()
        if dt.date(SSN_START, 1, 1) <= dt.date(int(p[0]), int(p[1]), 1) < RESERVE:
            vals.append(float(p[3]))
    z = np.array(vals)
    assert np.all(z >= 0) and len(z) == (2023 - SSN_START) * 12
    minima = {c: (y - SSN_START) * 12 + m - 1 for c, (y, m) in MINIMA.items() if y >= SSN_START}
    return z, minima


def load_f107():
    d, v = [], []
    with open(ROOT / "data/SW-All.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            day = dt.date.fromisoformat(r["DATE"])
            if r["F10.7_DATA_TYPE"] in ("OBS", "INT") and day < RESERVE:
                d.append(day)
                v.append(float(r["F10.7_ADJ" if SENS == "f107adj" else "F10.7_OBS"]))
    assert all((b - a).days == 1 for a, b in zip(d, d[1:])), "F10.7 days are not consecutive"
    minima = {c: (dt.date(y, m, 1) - d[0]).days for c, (y, m) in MINIMA.items() if dt.date(y, m, 1) > d[0]}
    return np.array(v), minima


def controls(z, n_surr):
    """White noise and AR(1) with the SSN mean, variance and lag-1 autocorrelation; phase surrogates."""
    rng = np.random.default_rng(20261207)
    mu, sd = z.mean(), z.std()
    phi = np.corrcoef(z[:-1], z[1:])[0, 1]
    out = {"wn": mu + sd * rng.standard_normal(len(z))}
    e = rng.standard_normal(len(z) + 500) * sd * np.sqrt(1 - phi**2)
    a = np.zeros(len(e))
    for i in range(1, len(e)):
        a[i] = phi * a[i - 1] + e[i]
    out["ar1"] = mu + a[500:]
    spec = np.fft.rfft(z - mu)
    for s in range(n_surr):
        ph = np.exp(2j * np.pi * rng.random(len(spec)))
        ph[0] = 1
        if len(z) % 2 == 0:
            ph[-1] = 1
        out[f"surr{s:02d}"] = mu + np.fft.irfft(spec * ph, n=len(z))
    return out, phi


_SETS = {}


def series_set(quick):
    if quick in _SETS:
        return _SETS[quick]
    z, mins_m = load_ssn()
    f, mins_d = load_f107()
    ctl, phi = controls(z, 1 if quick else N_SURROGATES)
    sets = {"ssn": ("monthly", z, mins_m)}
    if not quick:
        sets["f107"] = ("daily", f, mins_d)
    for name, x in ctl.items():
        sets[name] = ("monthly", x, mins_m)
    _SETS[quick] = (sets, phi)
    return sets, phi


def crc(x):
    return zlib.crc32(np.ascontiguousarray(x, dtype=float).tobytes())


def cache_path(cache_dir, name, kind, alpha):
    tag = "" if vmd_core.N_ITER == 500 else f"_n{vmd_core.N_ITER}"  # R7
    tag += "" if METHOD == "vmd" else f"_{METHOD}"
    return cache_dir / f"{name}_{kind}_a{int(alpha)}{tag}.npz"


def load_cache(path, x, window):
    """R4: refuse a cache built from another series, window or iteration limit."""
    d = np.load(path)
    meta = (int(d["crc"]), int(d["window"]), int(d["n_iter"])) if "crc" in d.files else None
    want = (crc(x), -1 if window is None else window, vmd_core.N_ITER)
    if meta != want:
        raise RuntimeError(f"stale cache {path}: has {meta}, need {want}; delete it and rerun")
    return d["feats"], d["iters"]


def _init(n_iter):
    vmd_core.N_ITER = n_iter


# ---------------------------------------------------------------- decompositions
def even_tail(x):
    """Drop the oldest sample if needed so the length is even (never the newest)."""
    return x[1:] if len(x) % 2 else x


def decomp(seg, alpha):
    """(modes, iterations, converged); the alternatives are not iterative: reported as 1 iteration, converged."""
    if METHOD == "vmd":
        return vmd(seg, alpha, K=K)
    return decomp_alt.decompose(seg, METHOD), 1, True


def decompose_block(x, lo, hi, alpha):
    """Modes of x[lo:hi] placed on the global time axis; NaN where not computed."""
    seg = even_tail(x[lo:hi])
    u, n, conv = decomp(seg, alpha)
    out = np.full((K, len(x)), np.nan)
    out[:, hi - len(seg):hi] = u
    return out, n, conv


def causal_chunk(args):
    x, alpha, window, pmax, min_len, ts = args
    feats = np.full((len(ts), K, pmax), np.nan)
    iters = np.zeros(len(ts), int)
    for i, t in enumerate(ts):
        lo = 0 if window is None else t - window + 1
        if lo < 0 or (window is None and t + 1 < min_len):
            continue
        u, n, _ = decomp(even_tail(x[lo:t + 1]), alpha)
        feats[i], iters[i] = u[:, -pmax:], n
    return ts, feats, iters


def causal_cache(pool, name, freq, x, alpha, kind, cache_dir):
    path = cache_path(cache_dir, name, kind, alpha)
    cfg = CFG[freq]
    window, pmax = cfg["causal"][kind], max(cfg["lags"])
    if path.exists():
        return load_cache(path, x, window)
    ts = np.arange(len(x))
    args = (x, alpha, window, pmax, cfg.get("min_expand", 0))
    feats = np.full((len(x), K, pmax), np.nan)
    iters = np.zeros(len(x), int)
    for t, f_, n_ in pool.imap_unordered(causal_chunk, [(*args, c) for c in np.array_split(ts, 720)]):
        feats[t], iters[t] = f_, n_
    # R4: recompute a few origins from x[:t + 1] alone and compare with what was stored
    done = np.flatnonzero(iters > 0)
    probe = done[np.linspace(0, len(done) - 1, 5).astype(int)]
    _, f_, n_ = causal_chunk((*args, probe))
    assert np.array_equal(f_, feats[probe]) and np.array_equal(n_, iters[probe]), f"cache check failed: {path}"
    np.savez_compressed(path, feats=feats, iters=iters, crc=crc(x),
                        window=-1 if window is None else window, n_iter=vmd_core.N_ITER)
    return feats, iters


# ---------------------------------------------------------------- features
class Source:
    """Mode values for features (at times t - j) and mode targets (at tau), for one 'where'."""

    def __init__(self, where, x, blocks=None, causal=None):
        self.where, self.x, self.blocks, self.causal = where, x, blocks, causal

    def mode_lags(self, role, t, p):
        if self.where.startswith("causal"):
            return self.causal[t][:, :, -p:][:, :, ::-1]  # (rows, K, p), lag 0 first
        modes = self.blocks[role]
        idx = t[:, None] - np.arange(p)[None, :]
        assert idx.min() >= 0  # negative indices would silently wrap to the end of the series
        return np.stack([modes[k][idx] for k in range(K)], 1)

    def mode_target(self, role, tau):
        if self.where.startswith("causal"):
            return self.causal[tau][:, :, -1]
        return self.blocks[role][:, tau].T


def raw_lags(x, t, p):
    idx = t[:, None] - np.arange(p)[None, :]
    assert idx.min() >= 0
    return x[idx]


def ridge_fit(X, y, dtype):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    A = ((X - mu) / sd).astype(dtype)
    ym = y.mean()
    try:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:  # R10: gesdd can fail on exactly collinear features (MODWT parts sum to the
        import scipy.linalg        # series, so modes + raw lags are collinear); the slower gesvd driver does not
        U, s, Vt = scipy.linalg.svd(A, full_matrices=False, lapack_driver="gesvd")
    utb = U.T @ (y - ym).astype(dtype)
    coefs = [Vt.T @ (s / (s**2 + lam * len(A)) * utb) for lam in LAMBDAS]
    return mu, sd, ym, coefs


def ridge_predict(model, X, dtype):
    mu, sd, ym, coefs = model
    A = ((X - mu) / sd).astype(dtype)
    return [np.asarray(A @ c, dtype=float) + ym for c in coefs]


def design(use, x, src, role, t, tau, p):
    """Returns a list of (X, y) pairs; their predictions are summed."""
    if src is None:
        return [(raw_lags(x, t, p), x[tau])]
    M = src.mode_lags(role, t, p)
    if use in ("mode_sum", "raw_to_sum", "mode_sum_resid"):
        Y = src.mode_target(role, tau)
        if use == "raw_to_sum":  # R6
            return [(raw_lags(x, t, p), Y.sum(1))]
        parts = [(M[:, k], Y[:, k]) for k in range(K)]
        if use == "mode_sum_resid":  # R6: the residual as a fifth component
            parts.append((raw_lags(x, t, p) - M.sum(1), x[tau] - Y.sum(1)))
        return parts
    allm = M.reshape(len(t), -1)
    if use == "modes_plus_raw":
        return [(np.c_[raw_lags(x, t, p), allm], x[tau])]
    return [(allm, x[tau])]


def evaluate(use, x, src, fit_role, fit_tau, eval_role, eval_tau, h, p, dtype):
    """Per-penalty predictions of x at eval_tau, from a model fitted on fit_tau."""
    fit = design(use, x, src, fit_role, fit_tau - h, fit_tau, p)
    ev = design(use, x, src, eval_role, eval_tau - h, eval_tau, p)
    total = np.zeros((len(LAMBDAS), len(eval_tau)))
    for (Xf, yf), (Xe, _) in zip(fit, ev):
        ok = np.isfinite(Xf).all(1) & np.isfinite(yf)
        assert ok.all(), "a fitting row is incomplete: the training sets would differ between variants"
        total += np.array(ridge_predict(ridge_fit(Xf[ok], yf[ok], dtype), Xe, dtype))
    return total


# ---------------------------------------------------------------- one task
def task(spec):
    try:
        return ("ok", spec[:4], *_task(spec))
    except Exception:  # R8
        return ("error", spec[:4], traceback.format_exc(), None, None)


def _task(spec):
    name, where, alpha, cycle, quick, cache_dir, opts = spec
    freq, x, mins = series_set(quick)[0][name]
    cfg = CFG[freq]
    causal = (load_cache(cache_path(cache_dir, name, where, alpha), x, cfg["causal"][where])[0]
              if where.startswith("causal") else None)
    lags, leads = cfg["lags"], cfg["leads"]
    pmax, hmax = max(lags), max(leads)
    val_lo, test_lo, test_hi = mins[cycle - cfg["n_val"]], mins[cycle], mins[cycle + 1]
    look = pmax + hmax
    blocks = []  # R3

    def block(label, lo, hi):
        m, n, conv = decompose_block(x, lo, hi, alpha)
        blocks.append(dict(series=name, where=where, alpha=alpha, cycle=cycle, block=label, lo=lo, hi=hi,
                           iters=n, converged=bool(conv)))
        return m

    if where == "none":
        sources = {"sel": None, "fin": None}
    elif where == "global":
        g = block("all", 0, len(x))
        sources = {"sel": Source(where, x, {"fit": g, "eval": g}),
                   "fin": Source(where, x, {"fit": g, "eval": g})}
    elif where == "separate":
        sources = {"sel": Source(where, x, {"fit": block("train", 0, val_lo),
                                            "eval": block("val", val_lo - look, test_lo)}),
                   "fin": Source(where, x, {"fit": block("train+val", 0, test_lo),
                                            "eval": block("test", test_lo - look, test_hi)})}
    else:
        sources = {"sel": Source(where, x, causal=causal), "fin": Source(where, x, causal=causal)}

    first = first_row(freq, where, opts["first"])  # R2
    tr = np.arange(first, val_lo)
    va = np.arange(val_lo, test_lo)
    fit_all = np.arange(first, test_lo)
    te = np.arange(test_lo, test_hi)
    uses = ("direct",) if where == "none" else USES + (EXTRA_USES if opts["extras"] else ())
    recs, preds = [], {"tau": te, "y": x[te]}
    for h in leads:
        for use in uses:
            for prec in PRECISIONS:
                dtype = np.float32 if prec == "float32" else np.float64
                best = None
                for p in lags:
                    pv = evaluate(use, x, sources["sel"], "fit", tr, "eval", va, h, p, dtype)
                    pt = evaluate(use, x, sources["fin"], "fit", fit_all, "eval", te, h, p, dtype)
                    assert np.isfinite(pv).all() and np.isfinite(pt).all(), (name, where, cycle, h, use, p)
                    for li, lam in enumerate(LAMBDAS):
                        v = float(np.sqrt(np.mean((pv[li] - x[va]) ** 2)))
                        recs.append(dict(series=name, where=where, alpha=alpha, cycle=cycle, lead=h, use=use,
                                         p=p, precision=prec, lam=lam, n_fit=len(fit_all), n_val=len(va),
                                         val_rmse=v, n_test=len(te),
                                         test_sse=float(np.sum((pt[li] - x[te]) ** 2)),
                                         test_sae=float(np.sum(np.abs(pt[li] - x[te])))))  # R5
                        if best is None or v < best[0]:  # same rule as the summary: first minimum
                            best = (v, pt[li])
                preds[f"h{h}|{use}|{prec}"] = best[1].astype(np.float32)  # R5
    return recs, blocks, preds


# ---------------------------------------------------------------- diagnostics
def future_sensitivity(x, mins, alpha):
    """Replace everything after the forecast origin by noise; do the features at the origin change?"""
    cycle, p = 20, 132
    test_lo, test_hi = mins[cycle], mins[cycle + 1]
    t = test_lo + 24
    rng = np.random.default_rng(1)
    x2 = x.copy()
    x2[t + 1:] = x.mean() + x.std() * rng.standard_normal(len(x) - t - 1)
    look = p + 24
    out = {}
    for where in ("global", "separate (test block)", "causal_fixed", "causal_expand"):
        feats = []
        for series in (x, x2):
            if where == "global":
                m = decompose_block(series, 0, len(series), alpha)[0][:, t - p + 1:t + 1]
            elif where.startswith("separate"):
                m = decompose_block(series, test_lo - look, test_hi, alpha)[0][:, t - p + 1:t + 1]
            else:  # the same function that fills the cache
                window = p if where == "causal_fixed" else None
                m = causal_chunk((series, alpha, window, p, 264, np.array([t])))[1][0]
            feats.append(m)
        out[where] = float(np.nanmax(np.abs(feats[0] - feats[1])))  # nanmax: modwt_bc boundary values are NaN
    return out


def future_weight(alpha, n=3288, m=60):
    """Each global mode as a two-sided linear filter of white noise: share of squared weight on the future."""
    z = np.random.default_rng(2).standard_normal(n)
    u = decompose_block(z, 0, n, alpha)[0]
    idx = np.arange(m + 200, n - m - 200)
    X = np.stack([z[idx + j] for j in range(-m, m + 1)], 1)
    res = []
    for k in range(K):
        c, *_ = np.linalg.lstsq(X, u[k, idx], rcond=None)
        r2 = 1 - np.var(u[k, idx] - X @ c) / np.var(u[k, idx])
        res.append((float(np.sum(c[m + 1:] ** 2) / np.sum(c**2)), float(r2)))
    return res


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--quick", action="store_true", help="SSN + 3 controls, alpha 1000, 2 cycles")
    ap.add_argument("--out", default="results/decomp")
    ap.add_argument("--first", choices=("common", "own"), default="common")
    ap.add_argument("--extras", action="store_true", help="also raw_to_sum and mode_sum_resid")
    ap.add_argument("--niter", type=int, default=500, help="VMD iteration limit (vmdpy: 500)")
    ap.add_argument("--only", nargs="*", help="restrict to these series names")
    ap.add_argument("--cache", help="cache directory (default cache_v2/ or cache_quick_v2/ in the project root)")
    a = ap.parse_args()
    t0 = time.time()
    _init(a.niter)
    cache = Path(a.cache) if a.cache else ROOT / ("cache_quick_v2" if a.quick else "cache_v2")
    cache.mkdir(parents=True, exist_ok=True)
    pred_dir = ROOT / f"{a.out}_pred"
    pred_dir.mkdir(parents=True, exist_ok=True)
    sets, phi = series_set(a.quick)
    names = [n for n in sets if not a.only or n in a.only]
    names.sort(key=lambda n: n != "f107")  # the long daily caches first
    alphas = {n: (ALPHAS if n in ("ssn", "f107") and not a.quick else (CONTROL_ALPHA,)) for n in names}
    opts = dict(first=a.first, extras=a.extras)
    log = open(ROOT / f"{a.out}.log", "w")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"options: {vars(a)}")
    specs, conv, failed = [], [], 0
    with Pool(a.workers, initializer=_init, initargs=(a.niter,)) as pool:
        for name in names:
            freq, x, mins = sets[name]
            cycles = (20, 24) if a.quick else CFG[freq]["tests"]
            for alpha in alphas[name]:
                for where in (*WHERES, *CFG[freq]["causal"]):
                    if where == "none" and alpha != alphas[name][0]:
                        continue
                    if where.startswith("causal"):
                        _, iters = causal_cache(pool, name, freq, x, alpha, where, cache)
                        done = iters[iters > 0]
                        conv.append((name, where, alpha, len(done), int(np.sum(done >= a.niter - 1))))
                        say(f"[{time.time() - t0:6.0f}s] cache {name} {where} a={alpha:g}: "
                            f"{len(done)} decompositions, {conv[-1][-1]} hit the iteration limit")
                    specs += [(name, where, alpha if where != "none" else 0.0, c, a.quick, cache, opts)
                              for c in cycles]
        say(f"[{time.time() - t0:6.0f}s] {len(specs)} fitting tasks")
        specs.sort(key=lambda s: (s[0] != "f107", s[1] == "none"))  # slow daily tasks first
        with gzip.open(ROOT / f"{a.out}_records.csv.gz", "wt", newline="") as fh, \
                open(ROOT / f"{a.out}_blocks.csv", "w", newline="") as bh:
            w = wb = None
            for k, (status, key, recs, blocks, preds) in enumerate(pool.imap_unordered(task, specs), 1):
                if status == "error":
                    failed += 1
                    say(f"TASK FAILED {key}\n{recs}")
                else:
                    if w is None:
                        w = csv.DictWriter(fh, fieldnames=list(recs[0]))
                        w.writeheader()
                    w.writerows(recs)
                    if blocks:
                        if wb is None:
                            wb = csv.DictWriter(bh, fieldnames=list(blocks[0]))
                            wb.writeheader()
                        wb.writerows(blocks)
                    np.savez_compressed(pred_dir / f"{key[0]}_{key[1]}_a{int(key[2])}_c{key[3]}.npz", **preds)
                if k % 50 == 0 or k == len(specs):
                    say(f"[{time.time() - t0:6.0f}s] {k}/{len(specs)} tasks ({failed} failed)")
    z, mins = sets["ssn"][1], sets["ssn"][2]
    sd = z.std()
    lines = [f"AR(1) control phi = {phi:.4f}; theoretical h-step RMSE sd*sqrt(1 - phi^2h): "
             + ", ".join(f"h={h}: {sd * np.sqrt(1 - phi ** (2 * h)):.2f}" for h in CFG["monthly"]["leads"]),  # R9
             "", "Future sensitivity (SSN, alpha 1000, cycle 20, origin + 24 months):"]
    lines += [f"  {k:24s} max |change in features| = {v:.3e}" for k, v in future_sensitivity(z, mins, 1000.0).items()]
    lines += ["", "Global VMD as a two-sided filter (white noise, n = 3288, offsets -60..+60):"]
    for alpha in ALPHAS:
        lines.append(f"  alpha {alpha:6g}: " + "  ".join(f"mode{k}: future {fw:.2f} (R2 {r2:.4f})"
                                                       for k, (fw, r2) in enumerate(future_weight(alpha))))
    lines += ["", "Convergence of causal decompositions (series, where, alpha, count, hit limit):"]
    lines += [f"  {c}" for c in conv]
    (ROOT / f"{a.out}_diag.txt").write_text("\n".join(lines) + "\n")
    say("\n".join(lines))
    say(f"done in {time.time() - t0:.0f}s, {failed} failed tasks")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
