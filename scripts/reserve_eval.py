"""Single evaluation of the reserve (January 2023 onwards), deviation D24 of docs/desvios.md.

One test block: the target months (days for F10.7) of the reserve, up to the end of the copy retrieved on
2026-12-07. Validation on the two cycles before it (SSN: cycles 23 and 24; F10.7: cycle 24), training before
them, refit on everything before 2023-01 with no training target using raw data from the reserve. Grids,
selection rules and seeds are those of the rolling origin; the code below reuses or mirrors
lead_curve.py, lead_refs.py, lead_curve_f107.py and decomp_matrix.py.

    python3 -I scripts/reserve_eval.py --dry-run     # cycle 24 plays the reserve, data cut at 2023-01; must
                                                     # reproduce the published cycle-24 results
    python3 -I scripts/reserve_eval.py --final       # reads the reserve; runs once (results/reserve/LOCK)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import decomp_matrix as dm  # noqa: E402
from baselines import References  # noqa: E402
from inference import block_bootstrap_ratio  # noqa: E402
from lead_curve import LAG_GRID, LEADS, M0, MINIMA, month  # noqa: E402

RESERVE_M = 2023 * 12 - M0            # first reserve month (index from January 1749)
RESERVE_DAY = dt.date(2023, 1, 1)
F_HALF, F_LEADS, F_LAGS, F_STEP = 40, (-40, -30, -20, -10, -1, 0, 1, 7, 14, 27, 40, 54), (27, 54, 81, 162), 30.4375
ALPHA = 1000.0
SEED = 20261208


# ---------------------------------------------------------------- data
def load_ssn_pair(final):
    """Raw monthly and 13-month smoothed SSN from January 1749. Dry run: cut at 2023-01 exactly as lead_curve.load."""
    files = {}
    for name in ("SN_m_tot_V2.0.txt", "SN_ms_tot_V2.0.txt"):
        d = {}
        for line in (ROOT / "data" / name).read_text().splitlines():
            p = line.split()
            i, v = month(int(p[0]), int(p[1])), float(p[3])
            if i >= 0 and (final or i < RESERVE_M):
                d[i] = v
        files[name] = d
    rawd, smd = files["SN_m_tot_V2.0.txt"], files["SN_ms_tot_V2.0.txt"]
    n = max(i for i, v in rawd.items() if v >= 0) + 1
    assert final or n == RESERVE_M
    raw, sm = np.full(n, np.nan), np.full(n, np.nan)
    for arr, d in ((raw, rawd), (sm, smd)):
        for i, v in d.items():
            if i < n and v >= 0:
                arr[i] = v
    if not final:
        sm[RESERVE_M - 6:] = np.nan          # as lead_curve.load: these use raw data from the reserve
    assert np.isfinite(raw).all()
    return raw, sm


def load_f107(final):
    """Daily observed F10.7 (OBS/INT) from 1957-10-01; consecutive days only. Dry run: cut at 2023-01-01."""
    d, v = [], []
    with open(ROOT / "data/SW-All.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            day = dt.date.fromisoformat(r["DATE"])
            if r["F10.7_DATA_TYPE"] in ("OBS", "INT") and (final or day < RESERVE_DAY):
                if d and (day - d[-1]).days != 1:
                    assert day > RESERVE_DAY, f"gap before the reserve at {day}"
                    break                    # stop at the first gap inside the reserve
                d.append(day)
                v.append(float(r["F10.7_OBS"]))
    mins = {c: (dt.date(y, m, 1) - d[0]).days for c, (y, m) in MINIMA.items() if dt.date(y, m, 1) > d[0]}
    return np.array(v), mins, d


# ---------------------------------------------------------------- effective lead (mirrors lead_curve.py)
class Lead:
    def __init__(self, raw, sm, half):
        self.raw, self.sm, self.half, self.n = raw, sm, half, len(raw)

    def rows(self, L, p, inputs, tau):
        t = tau - L
        end = t - self.half if inputs == "A" else t
        src = self.sm if inputs == "A" else self.raw
        idx = end[:, None] - np.arange(p)[None, :]
        ok = (idx.min(1) >= 0) & (end < self.n) & (tau < self.n)
        X = np.full((len(tau), p), np.nan)
        X[ok] = src[idx[ok]]
        y = np.where(tau < self.n, self.sm[np.minimum(tau, self.n - 1)], np.nan)
        good = np.isfinite(X).all(1) & np.isfinite(y)
        return X[good], y[good], tau[good]

    def segment(self, lo, hi, L, limit):
        tau = np.arange(lo, hi)
        return tau[np.maximum(tau + self.half, tau - L) < limit]

    @staticmethod
    def ols(X, y):
        return np.linalg.lstsq(np.c_[X, np.ones(len(X))], y, rcond=None)[0]

    @staticmethod
    def predict(coef, X):
        return np.c_[X, np.ones(len(X))] @ coef

    def ar(self, L, inputs, grid, val_lo, val_hi, test_lo, test_tau):
        best = None
        for p in grid:
            Xtr, ytr, _ = self.rows(L, p, inputs, self.segment(0, val_lo, L, val_lo))
            Xva, yva, _ = self.rows(L, p, inputs, self.segment(val_lo, val_hi, L, val_hi))
            if len(ytr) <= p + 1 or not len(yva):
                continue
            v = np.sqrt(np.mean((self.predict(self.ols(Xtr, ytr), Xva) - yva) ** 2))
            if best is None or v < best[0]:
                best = (v, p)
        p = best[1]
        Xfit, yfit, _ = self.rows(L, p, inputs, self.segment(0, test_lo, L, test_lo))
        Xte, yte, tte = self.rows(L, p, inputs, test_tau)
        return dict(zip(tte.tolist(), self.predict(self.ols(Xfit, yfit), Xte))), dict(zip(tte.tolist(), yte)), p


def climatology(sm, mins, cutoff, L, tau):
    """lead_curve.climatology with the test start `cutoff` in place of MINS[c]."""
    out = np.full(len(tau), np.nan)
    for k, (tk, ttk) in enumerate(zip(tau - L, tau)):
        known = [m for m in mins.values() if m + 12 <= tk]
        if not known:
            continue
        phase = ttk - max(known)
        vals = [sm[m + phase] for m in mins.values()
                if m + phase >= 0 and m + phase + 6 < cutoff and np.isfinite(sm[m + phase])]
        out[k] = np.mean(vals) if vals else np.nan
    return out


class BlockRefs(References):
    """References with the test block and the analog validation window given explicitly."""

    def set_block(self, key, test_lo, val_lo, val_hi):
        self.mins = {**self.mins, key: test_lo}
        self._va = (val_lo, val_hi)

    def analog(self, tau, h, cyc, n_val=2):
        tau = np.asarray(tau)
        out = np.full(len(tau), np.nan)
        g = h + self.delay
        for c in np.unique(cyc):
            key = (int(c), h)
            if key not in self._analog:
                va = np.arange(self._va[0], self._va[1] - h - self.delay + 1)   # as References.analog (B3)
                best = None
                for W in (12, 24, 48):
                    for k in (3, 5, 10):
                        p = self._analog_predict(va - g, g, W, k)
                        r = np.sqrt(np.nanmean((p - self.x[va]) ** 2))
                        if best is None or r < best[0]:
                            best = (r, W, k)
                self._analog[key] = best[1:]
            W, k = self._analog[key]
            sel = cyc == c
            out[sel] = self._analog_predict(tau[sel] - g, g, W, k)
        return out


def ssn_lead(raw, sm, mins, blk):
    """Analyses 1 and 2 of D24. Returns per-month records (model, lead, tau, y, pred)."""
    lead = Lead(raw, sm, 6)
    val_lo, val_hi, test_lo, test_hi = blk["val_lo"], blk["val_hi"], blk["test_lo"], blk["test_hi"]
    rec, lags = [], {}
    for L in LEADS:
        test_tau = np.arange(test_lo, test_hi)
        preds, ys = {}, None
        for inputs in ("A", "B"):
            pr, yy, p = lead.ar(L, inputs, LAG_GRID, val_lo, val_hi, test_lo, test_tau)
            preds[f"AR-{inputs}"] = pr
            lags[(f"AR-{inputs}", L)] = p
            ys = yy if ys is None else {k: v for k, v in ys.items() if k in yy}
        tau = np.array(sorted(ys))
        y = np.array([ys[k] for k in tau])
        per = {"persistence": sm[tau - L - 6], "climatology": climatology(sm, mins, test_lo, L, tau),
               "AR-A": np.array([preds["AR-A"][k] for k in tau]), "AR-B": np.array([preds["AR-B"][k] for k in tau])}
        for m, pr in per.items():
            assert np.isfinite(pr).all(), (m, L)
            rec += [dict(part="ssn_lead", model=m, lead=L, tau=int(a), y=float(b), pred=float(c))
                    for a, b, c in zip(tau, y, pr)]
    R = BlockRefs(sm, mins, 1, delay=6)
    R.set_block(blk["key"], test_lo, val_lo, val_hi)
    tau = np.arange(test_lo, test_hi)
    tau = tau[np.isfinite(sm[tau])]
    cyc = np.full(len(tau), blk["key"])
    for L in (1, 6, 12, 24):
        refs = {"climatology_lc": climatology(sm, mins, test_lo, L, tau),
                "mcnish_lincoln": R.mcnish_lincoln(tau, L, cyc),
                "mcnish_lincoln_1949": R.mcnish_lincoln_phase(tau, L), "analog": R.analog(tau, L, cyc)}
        for m, pr in refs.items():
            assert np.isfinite(pr).all(), (m, L)
            rec += [dict(part="ssn_refs", model=m, lead=L, tau=int(a), y=float(b), pred=float(c))
                    for a, b, c in zip(tau, sm[tau], pr)]
    return rec, {f"{m}|{L}": p for (m, L), p in lags.items()}, {f"C|{L}": R._C[(blk["key"], L)] for L in (1, 6, 12, 24)}


def f107_lead(raw, mins, blk):
    """Analysis 3 of D24 (mirrors lead_curve_f107.py)."""
    n = len(raw)
    sm = np.full(n, np.nan)
    cs = np.r_[0, np.cumsum(raw)]
    sm[F_HALF:n - F_HALF] = (cs[2 * F_HALF + 1:] - cs[:n - 2 * F_HALF]) / (2 * F_HALF + 1)
    lead = Lead(raw, sm, F_HALF)
    R = BlockRefs(sm, mins, F_STEP, delay=F_HALF)
    R.set_block(blk["key"], blk["test_lo"], blk["val_lo"], blk["val_hi"])
    rec, lags = [], {}
    for L in F_LEADS:
        tau = np.arange(blk["test_lo"], blk["test_hi"])
        tau = tau[np.isfinite(sm[np.minimum(tau, n - 1)]) & (tau < n) & (tau - L - F_HALF >= 0)]
        preds = {"persistence": sm[tau - L - F_HALF],
                 "McNish-Lincoln": R.mcnish_lincoln(tau, L, np.full(len(tau), blk["key"]))}
        for inputs in ("A", "B"):
            pr, _, p = lead.ar(L, inputs, F_LAGS, blk["val_lo"], blk["val_hi"], blk["test_lo"], tau)
            assert sorted(pr) == tau.tolist()
            preds[f"AR-{inputs}"] = np.array([pr[k] for k in tau.tolist()])
            lags[(f"AR-{inputs}", L)] = p
        for m, pr in preds.items():
            assert np.isfinite(pr).all(), (m, L)
            rec += [dict(part="f107_lead", model=m, lead=L, tau=int(a), y=float(b), pred=float(c))
                    for a, b, c in zip(tau, sm[tau], pr)]
    return rec, {f"{m}|{L}": p for (m, L), p in lags.items()}


# ---------------------------------------------------------------- decomposition (mirrors decomp_matrix._task)
def causal_features(pool, x, kind):
    cfg = dm.CFG["monthly"]
    window, pmax = cfg["causal"][kind], max(cfg["lags"])
    args = (x, ALPHA, window, pmax, cfg.get("min_expand", 0))
    feats = np.full((len(x), dm.K, pmax), np.nan)
    iters = np.zeros(len(x), int)
    for t, f_, n_ in pool.imap_unordered(dm.causal_chunk, [(*args, c) for c in np.array_split(np.arange(len(x)), 96)]):
        feats[t], iters[t] = f_, n_
    return feats, iters


def decomp_where(x, where, causal, blk):
    cfg = dm.CFG["monthly"]
    lags, leads = cfg["lags"], cfg["leads"]
    look = max(lags) + max(leads)
    val_lo, val_hi, test_lo, test_hi = blk["val_lo"], blk["val_hi"], blk["test_lo"], blk["test_hi"]
    conv = []

    def block(label, lo, hi):
        m, n, c = dm.decompose_block(x, lo, hi, ALPHA)
        conv.append((label, lo, hi, int(n), bool(c)))
        return m

    if where == "none":
        sources = {"sel": None, "fin": None}
    elif where == "global":
        g = block("all", 0, len(x))
        sources = {"sel": dm.Source(where, x, {"fit": g, "eval": g}), "fin": dm.Source(where, x, {"fit": g, "eval": g})}
    elif where == "separate":
        sources = {"sel": dm.Source(where, x, {"fit": block("train", 0, val_lo), "eval": block("val", val_lo - look, val_hi)}),
                   "fin": dm.Source(where, x, {"fit": block("train+val", 0, test_lo),
                                               "eval": block("test", test_lo - look, test_hi)})}
    else:
        sources = {"sel": dm.Source(where, x, causal=causal), "fin": dm.Source(where, x, causal=causal)}
    first = dm.first_row("monthly", where, "common")
    tr, va, fit_all, te = (np.arange(first, val_lo), np.arange(val_lo, val_hi), np.arange(first, test_lo),
                           np.arange(test_lo, test_hi))
    uses = ("direct",) if where == "none" else dm.USES
    preds, chosen = {"tau": te, "y": x[te]}, {}
    for h in leads:
        for use in uses:
            dtype = np.float32
            best = None
            for p in lags:
                pv = dm.evaluate(use, x, sources["sel"], "fit", tr, "eval", va, h, p, dtype)
                pt = dm.evaluate(use, x, sources["fin"], "fit", fit_all, "eval", te, h, p, dtype)
                assert np.isfinite(pv).all() and np.isfinite(pt).all(), (where, h, use, p)
                for li, lam in enumerate(dm.LAMBDAS):
                    v = float(np.sqrt(np.mean((pv[li] - x[va]) ** 2)))
                    if best is None or v < best[0]:
                        best = (v, pt[li], p, lam)
            preds[f"h{h}|{use}|float32"] = best[1].astype(np.float32)
            chosen[f"h{h}|{use}"] = (best[2], best[3])
    return preds, chosen, conv


# ---------------------------------------------------------------- summaries
def ratio_ci(se1, se0, block, rng):
    b = block_bootstrap_ratio(se1, se0, block, rng)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(np.sqrt(se1.sum() / se0.sum())), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--final", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = ROOT / ("results/reserve" if a.final else "results/reserve_dryrun")
    out.mkdir(parents=True, exist_ok=True)
    if a.final:
        lock = out / "LOCK"
        if lock.exists():
            sys.exit(f"{lock} exists: the reserve has already been evaluated once (D24). Refusing to run again.")
        lock.write_text(f"reserve evaluation started {dt.datetime.now().isoformat(timespec='seconds')}\n")
    t0 = time.time()
    raw, sm = load_ssn_pair(a.final)
    mins = {c: month(*ym) for c, ym in MINIMA.items()}
    if a.final:
        blk = dict(key=26, val_lo=mins[23], val_hi=mins[25], test_lo=RESERVE_M, test_hi=len(raw))
    else:
        blk = dict(key=24, val_lo=mins[22], val_hi=mins[24], test_lo=mins[24], test_hi=mins[25])
    meta = dict(mode="final" if a.final else "dry-run", ssn_months=len(raw),
                ssn_last_raw=f"{(len(raw) - 1 + M0) // 12}-{(len(raw) - 1 + M0) % 12 + 1:02d}",
                ssn_last_smoothed_index=int(np.flatnonzero(np.isfinite(sm))[-1]), block=blk)
    rec, lags, mlC = ssn_lead(raw, sm, mins, blk)
    meta.update(ar_lags=lags, mcnish_lincoln_C=mlC)
    print(f"[{time.time() - t0:5.0f}s] SSN lead and references done", flush=True)

    f, fmins, fdays = load_f107(a.final)
    rdays = (RESERVE_DAY - fdays[0]).days
    fblk = (dict(key=26, val_lo=fmins[24], val_hi=fmins[25], test_lo=rdays, test_hi=len(f)) if a.final else
            dict(key=24, val_lo=fmins[23], val_hi=fmins[24], test_lo=fmins[24], test_hi=fmins[25]))
    frec, flags = f107_lead(f, fmins, fblk)
    rec += frec
    meta.update(f107_last_day=str(fdays[-1]), f107_block=fblk, f107_ar_lags=flags)
    print(f"[{time.time() - t0:5.0f}s] F10.7 lead done", flush=True)

    x = raw
    decomp = {}
    with Pool(a.workers, initializer=dm._init, initargs=(500,)) as pool:
        causal = {}
        for kind in ("causal_fixed", "causal_expand"):
            causal[kind], iters = causal_features(pool, x, kind)
            meta[f"{kind}_decompositions"] = int((iters > 0).sum())
            meta[f"{kind}_hit_limit"] = int((iters >= 499).sum())
            np.savez_compressed(out / f"causal_{kind}.npz", feats=causal[kind].astype(np.float32), iters=iters)
            print(f"[{time.time() - t0:5.0f}s] causal features {kind}", flush=True)
    for where in ("none", "global", "separate", "causal_fixed", "causal_expand"):
        preds, chosen, conv = decomp_where(x, where, causal.get(where), blk)
        decomp[where] = preds
        np.savez_compressed(out / f"decomp_{where}.npz", **preds)
        meta[f"decomp_{where}_chosen"] = {k: list(v) for k, v in chosen.items()}
        meta[f"decomp_{where}_blocks"] = conv
        print(f"[{time.time() - t0:5.0f}s] decomposition {where}", flush=True)

    with open(out / "lead_records.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec[0]))
        w.writeheader()
        w.writerows(rec)

    # ---------------- report
    rng = np.random.default_rng(SEED)
    lines = [f"Reserve evaluation (D24), mode: {meta['mode']}",
             f"SSN: raw monthly to {meta['ssn_last_raw']}; test block months {blk['test_lo']}..{blk['test_hi'] - 1} "
             f"(index from 1749-01); F10.7 to {meta['f107_last_day']}", ""]

    def se(part, model, L):
        r = [q for q in rec if q["part"] == part and q["model"] == model and q["lead"] == L]
        r.sort(key=lambda q: q["tau"])
        return np.array([q["tau"] for q in r]), np.array([(q["pred"] - q["y"]) ** 2 for q in r])

    lines.append("1. Effective lead, smoothed SSN: RMSE by effective lead L (AR-A works at nominal h = L + 6)")
    lines.append(f"{'L':>4} {'n':>4} " + " ".join(f"{m:>12}" for m in ("persistence", "climatology", "AR-A", "AR-B")))
    for L in LEADS:
        cells = [se("ssn_lead", m, L) for m in ("persistence", "climatology", "AR-A", "AR-B")]
        lines.append(f"{L:>4} {len(cells[0][1]):>4} " + " ".join(f"{np.sqrt(c[1].mean()):12.2f}" for c in cells))
    lines.append("   the shift: AR-A reported as h-month vs AR-B at L = h - 6 and at L = h")
    for h in (6, 12, 18, 24):
        a_ = np.sqrt(se("ssn_lead", "AR-A", h - 6)[1].mean())
        lines.append(f"   h={h:2d}: AR-A {a_:6.2f}   AR-B at L={h - 6:2d} {np.sqrt(se('ssn_lead', 'AR-B', h - 6)[1].mean()):6.2f}"
                     f"   AR-B at L={h:2d} {np.sqrt(se('ssn_lead', 'AR-B', h)[1].mean()):6.2f}")
    lines += ["", "2. References, smoothed SSN: RMSE and ratio to McNish-Lincoln (NOAA form) [95% block bootstrap, 12-month blocks]"]
    for L in (1, 6, 12, 24):
        t_ref, s_ref = se("ssn_refs", "mcnish_lincoln_1949", L)
        cells = []
        for part, m in (("ssn_lead", "persistence"), ("ssn_refs", "climatology_lc"), ("ssn_refs", "mcnish_lincoln"),
                        ("ssn_refs", "analog"), ("ssn_lead", "AR-A"), ("ssn_lead", "AR-B")):
            t_m, s_m = se(part, m, L)
            common = np.intersect1d(t_m, t_ref)
            s1, s0 = s_m[np.isin(t_m, common)], s_ref[np.isin(t_ref, common)]
            r, lo, hi = ratio_ci(s1, s0, 12, rng)
            cells.append(f"{m} {np.sqrt(s1.mean()):.2f} ({r:.2f} [{lo:.2f}, {hi:.2f}])")
        lines.append(f"  L={L:2d} n={len(s_ref)} ML-NOAA {np.sqrt(s_ref.mean()):.2f} | " + " | ".join(cells))
    lines += ["", "3. Effective lead, 81-day F10.7 (sfu): RMSE by effective lead L (days; AR-A at nominal h = L + 40)"]
    lines.append(f"{'L':>4} {'n':>5} " + " ".join(f"{m:>15}" for m in ("persistence", "McNish-Lincoln", "AR-A", "AR-B")))
    for L in F_LEADS:
        cells = [se("f107_lead", m, L) for m in ("persistence", "McNish-Lincoln", "AR-A", "AR-B")]
        lines.append(f"{L:>4} {len(cells[0][1]):>5} " + " ".join(f"{np.sqrt(c[1].mean()):15.2f}" for c in cells))
    lines += ["", "4. Decomposition, raw monthly SSN, VMD K=4 alpha=1000, ridge, float32: RMSE ratio to no decomposition "
                  "[95% circular block bootstrap, 12-month blocks]"]
    y = decomp["none"]["y"]
    for use in dm.USES:
        lines.append(f"  use {use}")
        for where in ("global", "separate", "causal_fixed", "causal_expand"):
            cells = []
            for h in dm.CFG["monthly"]["leads"]:
                s1 = (decomp[where][f"h{h}|{use}|float32"] - y) ** 2
                s0 = (decomp["none"][f"h{h}|direct|float32"] - y) ** 2
                r, lo, hi = ratio_ci(s1, s0, 12, rng)
                cells.append(f"h={h:2d} {r:6.3f} [{lo:.3f}, {hi:.3f}]")
            lines.append(f"    {where:14s} " + "  ".join(cells))
    lines.append("  RMSE without decomposition: " + "  ".join(
        f"h={h}: {np.sqrt(np.mean((decomp['none'][f'h{h}|direct|float32'] - y) ** 2)):.2f}" for h in dm.CFG["monthly"]["leads"])
        + f"  (n = {len(y)})")
    lines.append(f"\ndone in {time.time() - t0:.0f}s")
    text = "\n".join(lines)
    (out / "reserve_eval.txt").write_text(text + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(text)


if __name__ == "__main__":
    main()
