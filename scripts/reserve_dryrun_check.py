"""Check that the dry run of reserve_eval.py (cycle 24 as the reserve) reproduces the published cycle-24 results."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "results/reserve_dryrun"
rec = defaultdict(list)
for r in csv.DictReader(open(D / "lead_records.csv")):
    rec[(r["part"], r["model"], int(r["lead"]))].append((float(r["pred"]) - float(r["y"])) ** 2)
worst = {}


def cmp(label, got_sse, got_n, want_sse, want_n):
    assert got_n == want_n, (label, got_n, want_n)
    d = abs(got_sse - want_sse) / max(want_sse, 1e-12)
    worst[label.split()[0]] = max(worst.get(label.split()[0], 0), d)


for r in csv.DictReader(open(ROOT / "results/lead_curve.csv")):
    if r["cycle"] == "24":
        s = rec[("ssn_lead", r["model"], int(r["lead"]))]
        cmp(f"lead_curve {r['model']} {r['lead']}", sum(s), len(s), float(r["sse"]), int(r["n"]))
for r in csv.DictReader(open(ROOT / "results/lead_refs.csv")):
    if r["cycle"] == "24":
        part = "ssn_lead" if r["model"] == "persistence" else "ssn_refs"
        s = rec[(part, r["model"], int(r["lead"]))]
        cmp(f"lead_refs {r['model']} {r['lead']}", sum(s), len(s), float(r["sse"]), int(r["n"]))
for r in csv.DictReader(open(ROOT / "results/lead_curve_f107.csv")):
    if r["cycle"] == "24":
        s = rec[("f107_lead", r["model"], int(r["lead"]))]
        cmp(f"lead_curve_f107 {r['model']} {r['lead']}", sum(s), len(s), float(r["sse"]), int(r["n"]))
for where in ("none", "global", "separate", "causal_fixed", "causal_expand"):
    pub = np.load(ROOT / f"results/decomp_pred/ssn_{where}_{'a0' if where == 'none' else 'a1000'}_c24.npz")
    got = np.load(D / f"decomp_{where}.npz")
    assert np.array_equal(pub["tau"], got["tau"]) and np.array_equal(pub["y"], got["y"])
    for k in got.files:
        if k.startswith("h"):
            y = got["y"]
            sp, sg = float(np.sum((pub[k] - y) ** 2)), float(np.sum((got[k] - y) ** 2))
            cmp(f"decomp_{where} {k}", sg, len(y), sp, len(y))
            worst[f"maxabs_{where}"] = max(worst.get(f"maxabs_{where}", 0), float(np.max(np.abs(pub[k] - got[k]))))
for k, v in worst.items():
    print(f"{k:28s} largest relative SSE difference / max |pred diff|: {v:.2e}")
