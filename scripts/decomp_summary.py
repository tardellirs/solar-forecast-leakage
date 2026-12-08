"""Summary of decomp_matrix records (revised 2026-12-07 after an internal code review).

Same selection rule (lags and penalty with the smallest validation RMSE, per series, where, alpha,
use, precision, cycle and lead) and the same pooling. Additions:
  * per-cycle paired comparison with "no decomposition" (protocol 8: the cycle is the unit):
    cycles won, median RMSE ratio, two-sided Wilcoxon (only descriptive when there are < 6 cycles);
  * MAE when the records carry test_sae (decomp_matrix_v2);
  * the control table lists every where/use present in the records (the original hard-coded three
    uses and four wheres) and every control series, for both precisions if asked;
  * the stop rule of protocol 9 is evaluated explicitly;
  * how often the choice sits on the edge of the penalty grid.
Works on the records of the original script too.

    python3 -I scripts/decomp_summary.py results/decomp_records.csv.gz > results/decomp_summary.txt
"""
import csv
import gzip
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import wilcoxon

GROUP = ("series", "where", "alpha", "use", "precision")
MAIN = "float32"  # protocol 7: representative variant
recs = defaultdict(list)  # (group..., cycle, lead) -> rows over p and lambda
with gzip.open(sys.argv[1], "rt") as fh:
    for r in csv.DictReader(fh):
        recs[tuple(r[k] for k in GROUP) + (int(r["cycle"]), int(r["lead"]))].append(r)

cell = {}  # (group, cycle, lead) -> dict
edge = defaultdict(Counter)
for key, rows in recs.items():
    chosen = min(rows, key=lambda r: float(r["val_rmse"]))
    oracle = min(rows, key=lambda r: float(r["test_sse"]))
    n = int(chosen["n_test"])
    cell[key] = dict(n=n, sse=float(chosen["test_sse"]), sse_best=float(oracle["test_sse"]),
                     sae=float(chosen["test_sae"]) if "test_sae" in chosen else np.nan)
    lams = sorted({float(r["lam"]) for r in rows})
    lam = float(chosen["lam"])
    edge[key[:5]]["low" if lam == lams[0] else "high" if lam == lams[-1] else "inside"] += 1

groups = sorted({k[:5] for k in cell})
cycles_of = defaultdict(set)
leads_of = defaultdict(set)
for k in cell:
    cycles_of[k[0]].add(k[5])
    leads_of[k[0]].add(k[6])


def pooled(g, h, field="sse"):
    c = [cell[g + (cy, h)] for cy in sorted(cycles_of[g[0]])]
    tot, n = sum(x[field] for x in c), sum(x["n"] for x in c)
    return tot / n if field == "sae" else np.sqrt(tot / n)


def per_cycle(g, h):
    return np.array([np.sqrt(cell[g + (cy, h)]["sse"] / cell[g + (cy, h)]["n"]) for cy in sorted(cycles_of[g[0]])])


def none_group(series, precision):
    return (series, "none", "0.0", "direct", precision)


out = []
for series in ("ssn", "f107"):
    if series not in cycles_of:
        continue
    leads, ncyc = sorted(leads_of[series]), len(cycles_of[series])
    for precision in ("float32", "float64"):
        base = none_group(series, precision)
        out.append(f"\n{series}, {precision}, {ncyc} cycles: pooled test RMSE (ratio to no decomposition); "
                   "lags and penalty chosen on validation")
        out.append(f"  {'where':14s} {'alpha':>6} {'use':17s} " + " ".join(f"{'h=' + str(h):>16}" for h in leads))
        out.append(f"  {'none':14s} {'':>6} {'direct':17s} " + " ".join(f"{pooled(base, h):9.2f} (1.00)" for h in leads))
        for g in groups:
            if g[0] == series and g[4] == precision and g[1] != "none":
                out.append(f"  {g[1]:14s} {float(g[2]):6g} {g[3]:17s} "
                           + " ".join(f"{pooled(g, h):9.2f} ({pooled(g, h) / pooled(base, h):.2f})" for h in leads))
    base = none_group(series, MAIN)
    out.append(f"\n{series}, {MAIN}: per-cycle RMSE against no decomposition: cycles won / median ratio / Wilcoxon p"
               + ("" if ncyc >= 6 else f"  (only {ncyc} cycles: descriptive, p cannot go below {2 / 2 ** ncyc:.2f})"))
    for g in groups:
        if g[0] == series and g[4] == MAIN and g[1] != "none":
            cells = []
            for h in leads:
                a, b = per_cycle(g, h), per_cycle(base, h)
                p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
                cells.append(f"{int(np.sum(a < b)):2d}/{ncyc} {np.median(a / b):5.2f} p={p:.3f}")
            out.append(f"  {g[1]:14s} {float(g[2]):6g} {g[3]:17s} " + "  ".join(cells))
    if not np.isnan(pooled(base, leads[0], "sae")):
        out.append(f"\n{series}, {MAIN}: pooled test MAE (ratio to no decomposition)")
        for g in [base] + [g for g in groups if g[0] == series and g[4] == MAIN and g[1] != "none"]:
            out.append(f"  {g[1]:14s} {float(g[2]):6g} {g[3]:17s} " + " ".join(
                f"{pooled(g, h, 'sae'):9.2f} ({pooled(g, h, 'sae') / pooled(base, h, 'sae'):.2f})" for h in leads))
    out.append(f"\n{series}, {MAIN}: stop rule of protocol 9 (effect of global or separate mode_sum below 10% of RMSE?)")
    for g in groups:
        if g[0] == series and g[4] == MAIN and g[1] in ("global", "separate") and g[3] == "mode_sum":
            eff = [1 - pooled(g, h) / pooled(base, h) for h in leads]
            out.append(f"  {g[1]:9s} alpha {float(g[2]):6g}: effect " + " ".join(f"h={h}: {e:+.0%}" for h, e in zip(leads, eff))
                       + ("   <- below 10% at every lead" if max(np.abs(eff)) < 0.10 else ""))

controls = sorted(set(cycles_of) - {"ssn", "f107"})
if controls:
    leads = sorted(leads_of[controls[0]])
    surr = [c for c in controls if c.startswith("surr")]
    other = [c for c in controls if not c.startswith("surr")]
    out.append(f"\nControls ({MAIN}): ratio of pooled test RMSE to no decomposition; "
               f"{len(surr)} surrogates as median [min, max]")
    out.append(f"  {'where':14s} {'use':17s} {'series':10s} " + " ".join(f"{'h=' + str(h):>22}" for h in leads))
    combos = sorted({(g[1], g[2], g[3]) for g in groups if g[0] in controls and g[1] != "none" and g[4] == MAIN})
    for where, alpha, use in combos:
        for name in other:
            g = (name, where, alpha, use, MAIN)
            if g + (min(cycles_of[name]), leads[0]) in cell:
                out.append(f"  {where:14s} {use:17s} {name:10s} " + " ".join(
                    f"{pooled(g, h) / pooled(none_group(name, MAIN), h):22.2f}" for h in leads))
        ok = [s for s in surr if (s, where, alpha, use, MAIN, min(cycles_of[s]), leads[0]) in cell]
        if ok:
            cells = []
            for h in leads:
                r = [pooled((s, where, alpha, use, MAIN), h) / pooled(none_group(s, MAIN), h) for s in ok]
                cells.append(f"{np.median(r):.2f} [{min(r):.2f}, {max(r):.2f}]")
            out.append(f"  {where:14s} {use:17s} {'surrogates':10s} " + " ".join(f"{c:>22}" for c in cells))

for series in ("ssn", "f107"):
    sel = [g for g in groups if g[0] == series and g[4] == MAIN]
    if sel:
        out.append(f"\nSelection effect ({series}, {MAIN}): pooled RMSE chosen on validation / best on test; "
                   "penalty chosen at the low edge / inside / high edge of the grid")
        for g in sel:
            best = [np.sqrt(sum(cell[g + (cy, h)]["sse_best"] for cy in cycles_of[series])
                            / sum(cell[g + (cy, h)]["n"] for cy in cycles_of[series])) for h in sorted(leads_of[series])]
            out.append(f"  {g[1]:14s} {float(g[2]):6g} {g[3]:17s} " + " ".join(
                f"{pooled(g, h):7.2f}/{b:7.2f}" for h, b in zip(sorted(leads_of[series]), best))
                + f"   {edge[g]['low']}/{edge[g]['inside']}/{edge[g]['high']}")
print("\n".join(out))
