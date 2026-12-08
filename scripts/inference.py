"""Protocol section 8 for the decomposition matrix: per-cycle Wilcoxon, Diebold-Mariano, block
bootstrap, skill against causal references (baselines.py), phases. Revised 2026-12-07 after an internal code review (docs/desvios.md, D8).

Reads <pred_dir>/<series>_<where>_a<alpha>_c<cycle>.npz (keys tau, y, "h<h>|<use>|<precision>") written
by decomp_matrix.py or decomp_nets.py and compares every variant with "no decomposition" (same
series, lead, precision and test months; --base takes "none" from another folder, e.g. the linear
"none" for the networks). Changes against the first version, marked "# I<n>" (numbers of the internal review):

  I1  Diebold-Mariano at three Bartlett bandwidths: the first version's rule max(h-1, ceil(n^(1/3)))
      and the spans of 24 and 66 months. The loss differential is autocorrelated well beyond the
      rule's 12 months (lag-12 autocorrelation 0.2 to 0.4 at h >= 12), so the rule's p-values are
      too small. The 24-month p-value is the reported one; with a bandwidth that is not small
      against n the 5 % decision uses the fixed-b critical value (Kiefer & Vogelsang 2005, Bartlett).
  I2  Diebold-Mariano also on the absolute error (F10.7: 1 % of the days carry 40 to 90 % of the
      squared-error differential).
  I3  The protocol's primary test for the SSN, the paired Wilcoxon test on per-cycle RMSE, is in
      the same table, with the leave-one-cycle-out range of the pooled ratio and the largest share
      of one cycle in the variant's squared error (a pooled ratio can be one cycle).
  I4  Phases use the official SILSO maxima of protocol section 3, not the peak of a running mean.
      Phase ratios are given for ssn and f107 only (the controls have no cycle).
  I5  "Detectable": per comparison, from the bootstrap standard error of log(ratio), the largest
      over the three block lengths: mde80 = exp(2.80 se) - 1 (two-sided 5 %, power 80 %). The
      first version reported the half-width of the 95 % interval (power 50 %), with the longest
      block that left 10 blocks, as a median over heterogeneous comparisons.
  I6  A comparison with missing cycles or keys is reported and skipped instead of stopping the run.

    python3 -I scripts/inference.py results/decomp_pred > results/decomp_inference.txt
    python3 -I scripts/inference.py results/decomp_nets_pred/LSTM [--base results/decomp_pred]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from decomp_matrix import MINIMA, series_set  # noqa: E402
from baselines import References  # noqa: E402

BLOCK_MONTHS = (24, 66, 132)
DM_MONTHS = (24, 66)  # I1
DAYS_PER_MONTH = 30.4375
N_BOOT = 4000
MAIN = "float32"
PHASES = ("minimum", "rising", "maximum", "declining")
MAXIMA = {10: (1860, 2), 11: (1870, 8), 12: (1883, 12), 13: (1894, 1), 14: (1906, 2), 15: (1917, 8),  # I4: protocol 3
          16: (1928, 4), 17: (1937, 4), 18: (1947, 5), 19: (1958, 3), 20: (1968, 11), 21: (1979, 12),
          22: (1989, 11), 23: (2001, 11), 24: (2014, 4), 25: (2024, 10)}


# ---------------------------------------------------------------- statistics
def dm_test(d, h, lag):
    """Diebold-Mariano for H0: E[d] = 0, Bartlett long-run variance with `lag` lags, Harvey-Leybourne-Newbold
    factor, t(n-1). Returns (statistic, two-sided p, significant at 5 % by the fixed-b critical value applied to the
    statistic without the HLN factor)."""
    n = len(d)
    lag = min(lag, n - 1)
    dc = d - d.mean()
    gamma = [dc @ dc / n] + [dc[k:] @ dc[:-k] / n for k in range(1, lag + 1)]
    lrv = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    if lrv <= 0:
        return float("nan"), float("nan"), False
    hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n) if n > 2 * h else 1.0
    stat = d.mean() / math.sqrt(lrv / n) * hln
    b = (lag + 1) / n
    crit = 1.9600 + 2.9694 * b + 0.4160 * b**2 - 0.5324 * b**3  # Kiefer & Vogelsang (2005), Bartlett, 97.5 %
    # the fixed-b decision uses the statistic without the HLN factor: fixed-b asymptotics are themselves the
    # small-sample correction (docs/desvios.md, D15); the p-value is the HLN / t(n-1) one
    return stat, float(2 * stats.t.sf(abs(stat), n - 1)), bool(abs(stat / hln) > crit)


def block_bootstrap_ratio(se1, se0, block, rng, n_boot=N_BOOT):
    """Circular block bootstrap replicates of sqrt(sum se1 / sum se0)."""
    n = len(se1)
    block = min(block, n)
    ext1, ext0 = np.r_[se1, se1[:block]], np.r_[se0, se0[:block]]
    c1, c0 = np.r_[0, np.cumsum(ext1)], np.r_[0, np.cumsum(ext0)]
    b1, b0 = c1[block:block + n] - c1[:n], c0[block:block + n] - c0[:n]  # sum of the block starting at i
    starts = rng.integers(0, n, size=(n_boot, math.ceil(n / block)))
    return np.sqrt(b1[starts].sum(1) / b0[starts].sum(1))


def by_cycle(se1, se0, cyc):
    """I3: per-cycle statistics of the comparison."""
    cs = sorted(set(cyc.tolist()))
    s1 = np.array([se1[cyc == c].sum() for c in cs])
    s0 = np.array([se0[cyc == c].sum() for c in cs])
    n = np.array([(cyc == c).sum() for c in cs])
    r1, r0 = np.sqrt(s1 / n), np.sqrt(s0 / n)
    out = dict(n_cycles=len(cs), wins=int(np.sum(r1 < r0)), median_cycle_ratio=float(np.median(r1 / r0)),
               max_cycle_share=float(s1.max() / s1.sum()), worst_cycle=int(cs[int(np.argmax(s1))]))
    if len(cs) > 1:
        loo = [math.sqrt((s1.sum() - s1[i]) / (s0.sum() - s0[i])) for i in range(len(cs))]
        out["loo_lo"], out["loo_hi"] = min(loo), max(loo)
    else:
        out["loo_lo"] = out["loo_hi"] = float("nan")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["wilcoxon_p"] = float(stats.wilcoxon(r1 - r0).pvalue) if len(cs) >= 3 else float("nan")
    except ValueError:  # all differences zero
        out["wilcoxon_p"] = float("nan")
    return out


# ---------------------------------------------------------------- data
def load_predictions(pred_dir):
    """(series, where, alpha) -> key -> (tau, y, pred, cycle) concatenated over cycles in time order."""
    parts = defaultdict(lambda: defaultdict(list))
    for f in sorted(Path(pred_dir).glob("*.npz")):
        series, rest = f.stem.split("_", 1)
        where, tail = rest.rsplit("_a", 1)
        alpha, cycle = tail.split("_c")
        d = np.load(f)
        for k in d.files:
            if k not in ("tau", "y") and not k.startswith("seeds|"):
                parts[(series, where, float(alpha))][k].append((int(cycle), d["tau"], d["y"], d[k].astype(float)))
    out = {}
    for g, keys in parts.items():
        out[g] = {}
        for k, chunks in keys.items():
            chunks.sort(key=lambda c: c[0])
            out[g][k] = tuple(np.concatenate([c[i] for c in chunks]) for i in (1, 2, 3)) + (
                np.concatenate([np.full(len(c[1]), c[0]) for c in chunks]),)
    return out


def cycle_phases(series, mins, cycles):
    """I4. Protocol 8: minimum = within 12 months of a minimum, maximum = within 12 months of the official
    maximum (protocol 3), rising / declining in between. Index -> label, for monthly SSN or daily F10.7."""
    lab = {}
    step = 1 if series == "ssn" else DAYS_PER_MONTH
    for c in cycles:
        lo, hi = mins[c], mins[c + 1]
        (y0, m0), (y1, m1) = MINIMA[c], MAXIMA[c]
        peak = lo + ((y1 - y0) * 12 + m1 - m0 if series == "ssn" else (dt.date(y1, m1, 1) - dt.date(y0, m0, 1)).days)
        for i in range(lo, hi):
            if i - lo <= 12 * step or hi - i <= 12 * step:
                lab[i] = "minimum"
            elif abs(i - peak) <= 12 * step:
                lab[i] = "maximum"
            else:
                lab[i] = "rising" if i < peak else "declining"
    return lab


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir")
    ap.add_argument("--base", help="folder with the 'none' predictions (default: pred_dir)")
    ap.add_argument("--out", help="prefix of the CSV (default: next to the prediction folder)")
    a = ap.parse_args()
    pred_dir = Path(a.pred_dir)
    sets, _ = series_set(False)
    preds = load_predictions(pred_dir)
    bases = load_predictions(a.base) if a.base else preds
    rng = np.random.default_rng(20261208)
    rows, skipped, phase_of = [], [], {}
    ref_obj, ref_cache, ref_rmse = {}, {}, {}
    for (series, where, alpha), keys in sorted(preds.items()):
        if where == "none" or series not in sets:
            continue
        freq, x, mins = sets[series]
        step = 1 if freq == "monthly" else DAYS_PER_MONTH
        base = bases.get((series, "none", 0.0))
        for key, (tau, y, p, cyc) in sorted(keys.items()):
            hs, use, prec = key.split("|")
            if prec != MAIN:
                continue
            h = int(hs[1:])
            b = None if base is None else base.get(f"{hs}|direct|{prec}")
            if b is None or not np.array_equal(tau, b[0]):  # I6
                skipped.append(f"{series} {where} a{alpha:g} {key}: no 'none' prediction on the same test months")
                continue
            assert np.allclose(y, b[1]) and np.allclose(y, x[tau]), "stored targets do not match the series"
            if not (np.isfinite(p).all() and np.isfinite(b[2]).all()):
                skipped.append(f"{series} {where} a{alpha:g} {key}: non-finite predictions")
                continue
            e1, e0 = p - y, b[2] - y
            se1, se0 = e1**2, e0**2
            n = len(y)
            row = dict(series=series, where=where, alpha=alpha, use=use, lead=h, n=n, rmse=math.sqrt(se1.mean()),
                       rmse_none=math.sqrt(se0.mean()), ratio=math.sqrt(se1.sum() / se0.sum()),
                       mae_ratio=float(np.abs(e1).sum() / np.abs(e0).sum()))
            if series in ("ssn", "f107"):  # protocol 8: skill against every causal reference (baselines.py)
                if (series, h) not in ref_cache:
                    if series not in ref_obj:
                        ref_obj[series] = References(x, mins, step)
                    ref_cache[(series, h)] = (tau.copy(), ref_obj[series].all(series, tau, h, cyc))
                rtau, refs = ref_cache[(series, h)]
                assert np.array_equal(rtau, tau)
                mse_ref = {k: float(np.mean((v - y) ** 2)) for k, v in refs.items() if np.isfinite(v).all()}
                for k, m in mse_ref.items():
                    row[f"skill_{k}"], row[f"skill_{k}_none"] = 1 - se1.mean() / m, 1 - se0.mean() / m
                best = min(mse_ref, key=mse_ref.get)  # the strongest reference on these test months
                row["best_ref"], row["skill_best"], row["skill_best_none"] = best, 1 - se1.mean() / mse_ref[best], 1 - se0.mean() / mse_ref[best]
                ref_rmse.setdefault((series, h), {k: math.sqrt(m) for k, m in mse_ref.items()})
                if (series, h, "val") not in ref_cache:
                    ref_cache[(series, h, "val")] = ref_obj[series].best_on_validation(
                        series, tau, h, cyc, 2 if series == "ssn" else 1)
                bv, bnames = ref_cache[(series, h, "val")]
                mbv = float(np.mean((bv - y) ** 2))
                row["best_ref_val"] = "/".join(sorted(set(bnames.values())))
                row["skill_bestval"], row["skill_bestval_none"] = 1 - se1.mean() / mbv, 1 - se0.mean() / mbv
            row.update(by_cycle(se1, se0, cyc))  # I3
            lags = {"rule": max(h - 1, math.ceil(n ** (1 / 3)))}
            lags.update({f"{m}m": max(h - 1, round(m * step)) for m in DM_MONTHS})
            for name, lag in lags.items():  # I1
                row[f"dm_{name}"], row[f"dm_p_{name}"], row[f"dm_sig5_fixedb_{name}"] = dm_test(se1 - se0, h, lag)
            _, row["dm_abs_p_24m"], row["dm_abs_sig5_fixedb_24m"] = dm_test(np.abs(e1) - np.abs(e0), h, lags["24m"])  # I2
            se_log = 0.0
            for bm in BLOCK_MONTHS:
                r = block_bootstrap_ratio(se1, se0, round(bm * step), rng)
                row[f"ci{bm}_lo"], row[f"ci{bm}_hi"] = np.percentile(r, [2.5, 97.5])
                row[f"nblocks{bm}"] = n / round(bm * step)
                se_log = max(se_log, float(np.std(np.log(r))))
            row["se_log_ratio"], row["mde80"] = se_log, math.exp(2.80 * se_log) - 1  # I5
            if series in ("ssn", "f107"):  # I4
                if series not in phase_of:
                    phase_of[series] = cycle_phases(series, mins, sorted(set(cyc.tolist())))
                lab = np.array([phase_of[series][t] for t in tau])
            else:
                lab = np.full(n, "")
            for ph in PHASES:
                m = lab == ph
                row[f"ratio_{ph}"] = math.sqrt(se1[m].sum() / se0[m].sum()) if m.any() else float("nan")
                row[f"n_{ph}"] = int(m.sum())
            rows.append(row)
    if not rows:
        sys.exit("no comparison could be made: " + "; ".join(skipped[:5]))
    rows.sort(key=lambda r: (r["series"], r["where"], r["alpha"], r["use"], r["lead"]))
    if a.out:
        prefix = Path(a.out)
    elif pred_dir.name.endswith("_pred"):
        prefix = pred_dir.parent / pred_dir.name.removesuffix("_pred")
    else:  # <out>_pred/<model>
        prefix = pred_dir.parent.parent / f"{pred_dir.parent.name.removesuffix('_pred')}_{pred_dir.name}"
    with open(f"{prefix}_inference.csv", "w", newline="") as fh:
        fields = list(dict.fromkeys(k for r in rows for k in r))  # reference columns differ by series
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)

    lines = [f"Decomposition vs none ({MAIN}). ratio = pooled RMSE variant / none. cyc = cycles won / Wilcoxon p on per-cycle RMSE "
             "(protocol: primary for ssn; descriptive with 3 cycles). LOO = range of the pooled ratio leaving one cycle out; "
             "top = largest share of one cycle in the variant's squared error. DM p (squared error) at Bartlett bandwidth "
             "rule / 24 / 66 months, '*' = significant at 5 % with the fixed-b critical value; DMa = the same on absolute "
             f"error, 24 months. CI = 95 % circular block bootstrap, blocks {BLOCK_MONTHS} months. mde = ratio change "
             "detectable with power 80 % (largest bootstrap se over block lengths). skill = 1 - MSE / MSE(reference) against "
             "persistence (skP), McNish-Lincoln (skML) and the strongest reference on the same test months (skB, with its name), "
             "each for the variant and for none; every reference skill is in the CSV, including skill_bestval (the reference "
             "chosen on the validation cycles of each test cycle, protocol 8).",
             f"{'series':7s} {'where':14s} {'alpha':>5} {'use':17s} {'h':>3} {'ratio':>6} {'cyc':>12} {'LOO':>13} {'top':>4} "
             f"{'DM rule':>8} {'DM 24m':>8} {'DM 66m':>8} {'DMa 24m':>8} "
             + " ".join(f"{'CI ' + str(b):>13}" for b in BLOCK_MONTHS) + f" {'mde':>5} {'skP':>6} {'skP0':>6} {'skML':>6} {'skML0':>6} {'skB':>6} {'skB0':>6} {'best':>14}  "
             + " ".join(f"{ph[:4]:>5}" for ph in PHASES)]

    def star(r, name, prefix_="dm"):
        return f"{r[f'{prefix_}_p_{name}']:7.4f}{'*' if r[f'{prefix_}_sig5_fixedb_{name}'] else ' '}"

    for r in rows:
        if r["series"] not in ("ssn", "f107") and r["use"] != "mode_sum":
            continue
        g = lambda k: r.get(k, float("nan"))  # noqa: E731  (controls have no reference forecasts)
        lines.append(
            f"{r['series']:7s} {r['where']:14s} {r['alpha']:5g} {r['use']:17s} {r['lead']:3d} {r['ratio']:6.3f} "
            f"{r['wins']:2d}/{r['n_cycles']:<2d} {r['wilcoxon_p']:6.4f} [{r['loo_lo']:5.2f},{r['loo_hi']:5.2f}] {r['max_cycle_share']:4.2f} "
            f"{star(r, 'rule')} {star(r, '24m')} {star(r, '66m')} {star(r, '24m', 'dm_abs')} "
            + " ".join(f"[{r[f'ci{b}_lo']:.3f},{r[f'ci{b}_hi']:.3f}]" for b in BLOCK_MONTHS)
            + f" {r['mde80']:5.3f} {g('skill_persistence'):6.3f} {g('skill_persistence_none'):6.3f}"
            f" {g('skill_mcnish_lincoln'):6.3f} {g('skill_mcnish_lincoln_none'):6.3f}"
            f" {g('skill_best'):6.3f} {g('skill_best_none'):6.3f} {r.get('best_ref', '-'):>14}  "
            + " ".join(f"{r[f'ratio_{ph}']:5.2f}" for ph in PHASES))
    lines.append("\nSmallest detectable change of the RMSE ratio (power 80 %, two-sided 5 %), main variant (mode_sum, alpha 1000), "
                 "per 'where'. With fewer than about 10 blocks (nblocks in the CSV) the bootstrap se is itself uncertain "
                 "and too small rather than too large: read the F10.7 values as lower bounds.")
    for r in rows:
        if r["series"] in ("ssn", "f107") and r["use"] == "mode_sum" and r["alpha"] == 1000.0:
            few = [b for b in BLOCK_MONTHS if r[f"nblocks{b}"] < 10]
            lines.append(f"  {r['series']:5s} {r['where']:14s} h={r['lead']:2d}: {100 * r['mde80']:5.1f} %"
                         + (f"   (fewer than 10 blocks at {few} months)" if few else ""))
    lines.append("\nReference forecasts: pooled test RMSE (baselines.py, all causal)")
    for (series, h), d in sorted(ref_rmse.items()):
        lines.append(f"  {series:5s} h={h:2d}: " + "  ".join(f"{k} {v:6.2f}" for k, v in d.items()))
    if skipped:
        lines.append(f"\nSKIPPED ({len(skipped)}):")
        lines += [f"  {s}" for s in skipped]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
