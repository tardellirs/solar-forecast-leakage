"""Three summaries the protocol asks for that no other script pools (protocol sections 6.2, 6.4 and 8).

  1. AR-B against AR-A on the effective-lead curve (lead_curve.csv): pooled RMSE ratio with a 95 % interval from
     resampling the test cycles, next to the median per-cycle ratio already in lead_curve.txt.
  2. Smallest detectable change (mde80) for model-against-reference and model-against-model comparisons on the
     smoothed SSN (lead_curve.csv, lead_nets.csv, lead_refs.csv): mde80 = exp(2.80 se) - 1, with se the standard
     deviation of the log pooled ratio over cycle resamples (the definition of inference.py, with cycles instead of
     blocks of months).
  3. "Chosen on validation" against "best on test" for the networks of the effective-lead experiment
     (lead_nets.csv: test RMSE of the networks trained on the training block, pooled over cycles).

    python3 -I scripts/closing_checks.py > results/closing_checks.txt
    SOLAR_SENS=ssn1849 python3 -I scripts/closing_checks.py --only-ar > results/closing_checks_ssn1849.txt
"""
import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LEADS = (1, 6, 12, 24)
B, SEED = 4000, 20261208


def read(name):
    return list(csv.DictReader(open(ROOT / "results" / name)))


def table(rows, name_of):
    per = defaultdict(dict)  # (model, lead) -> cycle -> (sse, n)
    for r in rows:
        if int(r["lead"]) in LEADS:
            per[(name_of(r), int(r["lead"]))][int(r["cycle"])] = (float(r["sse"]), int(r["n"]))
    return per


def ratio_stats(per, m, ref, L, rng):
    cyc = sorted(set(per[(m, L)]) & set(per[(ref, L)]))
    a = np.array([per[(m, L)][c] for c in cyc])
    b = np.array([per[(ref, L)][c] for c in cyc])
    assert np.array_equal(a[:, 1], b[:, 1]), (m, ref, L)  # same target months in every cycle
    idx = rng.integers(0, len(cyc), size=(B, len(cyc)))
    boot = np.sqrt(a[idx, 0].sum(1) / b[idx, 0].sum(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    se = np.std(np.log(boot), ddof=1)
    med = np.median(np.sqrt(a[:, 0] / a[:, 1]) / np.sqrt(b[:, 0] / b[:, 1]))
    return np.sqrt(a[:, 0].sum() / b[:, 0].sum()), lo, hi, np.exp(2.80 * se) - 1, med, len(cyc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-ar", action="store_true", help="part 1 only (for the 1849 sensitivity record)")
    a = ap.parse_args()
    sens = os.environ.get("SOLAR_SENS", "")
    suffix = "_ssn1849" if sens == "ssn1849" else ""
    rng = np.random.default_rng(SEED)
    per = table(read(f"lead_curve{suffix}.csv"), lambda r: r["model"])
    out = [f"1. AR-B / AR-A, smoothed SSN at effective lead L{' (record from 1849)' if suffix else ''}: pooled RMSE ratio "
           f"[95 % interval, {B} resamples of the test cycles], mde80, median per-cycle ratio"]
    for L in LEADS:
        r, lo, hi, mde, med, n = ratio_stats(per, "AR-B", "AR-A", L, rng)
        out.append(f"  L={L:2d}: {r:.3f} [{lo:.3f}, {hi:.3f}]  mde80 {100 * mde:4.1f} %  median {med:.3f}  ({n} cycles)")
    if not suffix:  # 1b: the same comparison on the cycles of the 1849 sensitivity (14-24), full record
        sub = {k: {c: v for c, v in d.items() if c >= 14} for k, d in per.items()}
        rng_b = np.random.default_rng(SEED + 1)  # own stream: parts 2 and 3 keep their draws
        out.append("\n1b. The same on the full record, test cycles 14-24 only (compare closing_checks_ssn1849.txt)")
        for L in LEADS:
            r, lo, hi, mde, med, n = ratio_stats(sub, "AR-B", "AR-A", L, rng_b)
            out.append(f"  L={L:2d}: {r:.3f} [{lo:.3f}, {hi:.3f}]  mde80 {100 * mde:4.1f} %  median {med:.3f}  ({n} cycles)")
    if not a.only_ar:
        per.update(table(read("lead_nets.csv"), lambda r: f"{r['model']}-{r['inputs']}"))
        per.update(table(read("lead_refs.csv"), lambda r: r["model"]))
        out.append("\n2. Smallest detectable change of the pooled RMSE ratio (power 80 %, two-sided 5 %), cycle resampling;"
                   " ratio [95 % interval] mde80")
        pairs = [(m, "mcnish_lincoln_1949") for m in ("AR-B", "LSTM-B", "DLinear-B", "AR-A", "LSTM-A", "DLinear-A")]
        pairs += [("LSTM-B", "AR-B"), ("DLinear-B", "AR-B"), ("LSTM-A", "AR-A"), ("DLinear-A", "AR-A")]
        out.append(f"  {'model / reference':32s} " + "  ".join(f"{'L=' + str(L):>27}" for L in LEADS))
        for m, ref in pairs:
            cells = []
            for L in LEADS:
                r, lo, hi, mde, _, _ = ratio_stats(per, m, ref, L, rng)
                cells.append(f"{r:5.3f} [{lo:5.3f},{hi:5.3f}] {100 * mde:4.1f}%")
            out.append(f"  {m + ' / ' + ref:32s} " + "  ".join(cells))
        out.append("\n3. Networks of the effective-lead experiment, trained on the training block only: pooled test RMSE of"
                   " the configuration chosen on validation and of the best configuration on the test cycles")
        acc = defaultdict(lambda: np.zeros(3))
        for r in read("lead_nets.csv"):
            if int(r["lead"]) in LEADS:
                n = int(r["n"])
                acc[(r["model"], r["inputs"], int(r["lead"]))] += (n * float(r["chosen_trainonly_test"]) ** 2,
                                                                  n * float(r["best_trainonly_test"]) ** 2, n)
        for (m, inp, L), (c, b, n) in sorted(acc.items(), key=lambda k: (k[0][0], k[0][1], k[0][2])):
            out.append(f"  {m:8s} {inp}  L={L:2d}: chosen {np.sqrt(c / n):6.2f}  best on test {np.sqrt(b / n):6.2f}"
                       f"  ({100 * (1 - np.sqrt(b / c)):4.1f} % lower)")
    print("\n".join(out))


if __name__ == "__main__":
    main()
