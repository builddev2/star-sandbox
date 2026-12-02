#!/usr/bin/env python
"""usage: eventscmp.py A.json B.json [--rtol 1e-6]  -> exit 1 on any discrete mismatch."""
import json, sys
import numpy as np
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
rtol = float(sys.argv[sys.argv.index("--rtol") + 1]) if "--rtol" in sys.argv else 1e-6
bad = 0
print("| scenario | n A/B | events A/B | outcome sequence | max rel dpos | dE A -> B | dP A -> B |\n|---|---|---|---|---|---|---|")
for k in a["scenarios"]:
    x, y = a["scenarios"][k], b["scenarios"][k]
    same_seq = x["outcomes"] == y["outcomes"] and [l["t"] for l in x["log"]] == [l["t"] for l in y["log"]]
    ok = same_seq and x["n_final"] == y["n_final"] and x["events_total"] == y["events_total"] and x["kinds"] == y["kinds"]
    if x["n_final"] == y["n_final"]:
        pa, pb = np.array(x["pos"]), np.array(y["pos"])
        d = float(np.abs(pa - pb).max() / max(np.abs(pa).max(), 1e-300))
    else:
        d = float("nan")
    bad += (not ok)
    print(f"| {k} | {x['n_final']}/{y['n_final']} | {x['events_total']}/{y['events_total']} | {'identical' if same_seq else 'DIFFERENT'} | {d:.2e} | {x['dE_rel']:.3e} -> {y['dE_rel']:.3e} | {x['dP_rel']:.3e} -> {y['dP_rel']:.3e} |")
sys.exit(1 if bad else 0)
