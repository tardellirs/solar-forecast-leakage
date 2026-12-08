"""Protocol section 6.2: stronger references on the effective-lead curve (13-month smoothed SSN).

Adds McNish-Lincoln and analogs (baselines.py, delay = 6: the smoothed value of month i is known
at i + 6) to lead_curve.py's persistence and climatology, on the same target months and test cycles,
and compares them per cycle with the AR (lead_curve.csv) and the networks (lead_nets.csv).
Effective lead L = tau - t, t = the month of the last raw value (lead_curve.py).

    python3 -I scripts/lead_refs.py > results/lead_refs.txt     (also results/lead_refs.csv)
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from baselines import References  # noqa: E402
from lead_curve import MINS, SM, TEST_CYCLES, climatology  # noqa: E402

LEADS = (1, 6, 12, 24)


def main():
    R = References(SM, MINS, 1, delay=6)
    rec = []
    for c in TEST_CYCLES:
        tau = np.arange(MINS[c], MINS[c + 1])
        tau = tau[np.isfinite(SM[tau])]
        cyc = np.full(len(tau), c)
        y = SM[tau]
        for L in LEADS:
            refs = {"persistence": R.persistence(tau, L), "climatology_lc": climatology(c, L, tau),
                    "mcnish_lincoln": R.mcnish_lincoln(tau, L, cyc), "mcnish_lincoln_1949": R.mcnish_lincoln_phase(tau, L),
                    "analog": R.analog(tau, L, cyc)}
            for name, pr in refs.items():
                e = pr - y
                assert np.isfinite(e).all(), (c, L, name)
                rec.append(dict(cycle=c, lead=L, model=name, n=len(y), sse=float(e @ e), rmse=float(np.sqrt(np.mean(e**2)))))
    with open(ROOT / "results/lead_refs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec[0]))
        w.writeheader()
        w.writerows(rec)

    # other models, per cycle and lead
    per = defaultdict(dict)  # (model, lead) -> cycle -> (sse, n)
    for r in rec:
        per[(r["model"], r["lead"])][r["cycle"]] = (r["sse"], r["n"])
    for r in csv.DictReader(open(ROOT / "results/lead_curve.csv")):
        if int(r["lead"]) in LEADS and r["model"] in ("AR-A", "AR-B", "persistence", "climatology"):
            per[(f"{r['model']} (lead_curve)", int(r["lead"]))][int(r["cycle"])] = (float(r["sse"]), int(r["n"]))
    for r in csv.DictReader(open(ROOT / "results/lead_nets.csv")):
        if int(r["lead"]) in LEADS:
            per[(f"{r['model']}-{r['inputs']}", int(r["lead"]))][int(r["cycle"])] = (float(r["sse"]), int(r["n"]))

    def pooled(m, L):
        d = per[(m, L)]
        return np.sqrt(sum(v[0] for v in d.values()) / sum(v[1] for v in d.values()))

    def cyc_rmse(m, L):
        d = per[(m, L)]
        return np.array([np.sqrt(d[c][0] / d[c][1]) for c in TEST_CYCLES])

    # sanity: our persistence must equal lead_curve's
    for L in LEADS:
        assert np.allclose(cyc_rmse("persistence", L), cyc_rmse("persistence (lead_curve)", L)), L
    models = ["persistence", "climatology_lc", "mcnish_lincoln", "mcnish_lincoln_1949", "analog", "AR-A (lead_curve)", "AR-B (lead_curve)",
              "LSTM-A", "LSTM-B", "DLinear-A", "DLinear-B"]
    out = ["Smoothed SSN, effective lead L, test cycles 12-24: pooled RMSE",
           f"{'model':20s} " + " ".join(f"{'L=' + str(L):>8}" for L in LEADS)]
    for m in models:
        out.append(f"{m:20s} " + " ".join(f"{pooled(m, L):8.2f}" for L in LEADS))
    rng = np.random.default_rng(20261208)

    def sse_n(m, L):
        d = per[(m, L)]
        return np.array([d[c][0] for c in TEST_CYCLES]), np.array([d[c][1] for c in TEST_CYCLES])

    for refname in ("mcnish_lincoln_1949", "mcnish_lincoln"):
        out.append(f"\nPer cycle against {refname}: cycles won / median RMSE ratio / Wilcoxon p / pooled RMSE ratio "
                   "[95 % interval, 4000 resamples of the 13 cycles]")
        for m in models:
            if m == refname:
                continue
            cells = []
            for L in LEADS:
                a, b = cyc_rmse(m, L), cyc_rmse(refname, L)
                (sa, na), (sb, _) = sse_n(m, L), sse_n(refname, L)
                idx = rng.integers(0, len(sa), size=(4000, len(sa)))
                boot = np.sqrt(sa[idx].sum(1) / sb[idx].sum(1))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                cells.append(f"{int(np.sum(a < b)):2d}/13 {np.median(a / b):4.2f} p={wilcoxon(a, b).pvalue:.4f} "
                             f"{np.sqrt(sa.sum() / sb.sum()):4.2f}[{lo:4.2f},{hi:4.2f}]")
            out.append(f"{m:20s} " + "  ".join(cells))
    out.append("\nMcNish-Lincoln slope C per test cycle (first and last) and analog (W, k) chosen on validation:")
    for L in LEADS:
        out.append(f"  L={L:2d}: C {R._C[(12, L)]:.3f} .. {R._C[(24, L)]:.3f};  analog {R._analog[(12, L)]} .. {R._analog[(24, L)]}")
    out.append("Not significant is not equivalent (protocol 8): read the intervals.")
    print("\n".join(out))


if __name__ == "__main__":
    main()
