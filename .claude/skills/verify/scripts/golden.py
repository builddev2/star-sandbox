#!/usr/bin/env python
"""Golden expectations for functional.py: the discrete facts a clean tree produces.

usage: golden.py check FUNCTIONAL.json [--golden FILE] [--out FILE]
       golden.py write FUNCTIONAL.json [--golden FILE]       (only from a clean, verified tree)

The facts kept are every int, bool, string and None leaf of each flow's observations plus
its ok flag -- body counts, impact outcome sequences, tool names, time indices, kinds, slot
file names, frames-to-impact.  Dropped: every float (the numba-vs-numpy comparison owns
those, with a tolerance) and the strings that are reprs of floats (KEYS_DROPPED).
Both kernel paths must match the same golden file; it was written from the numba path of a
clean tree and checked against the numpy path before being committed.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "golden", "functional.json")
#: strings that print floats at full precision (flight plans, explain report, ruler text)
KEYS_DROPPED = {"plan_after", "plan_after_keys", "plan_after_prograde", "explain_report",
                "readout", "note"}


def discrete(x):
    if isinstance(x, dict):
        return {k: discrete(v) for k, v in sorted(x.items())
                if k not in KEYS_DROPPED and not isinstance(v, float)}
    if isinstance(x, list):
        if x and all(isinstance(v, float) for v in x):
            return "<floats:%d>" % len(x)
        return [discrete(v) for v in x]
    if isinstance(x, float):
        return "<float>"
    return x


def extract(res):
    return {name: {"ok": f["ok"], "obs": discrete(f.get("obs", {}))}
            for name, f in sorted(res["flows"].items())}


def diff(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((path + "." + k, a.get(k, "<missing>"), b.get(k, "<missing>")))
            else:
                diff(a[k], b[k], path + "." + k, out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, "%s[%d]" % (path, i), out)
    elif a != b:
        out.append((path, a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "write"))
    ap.add_argument("functional_json")
    ap.add_argument("--golden", default=DEFAULT)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    got = extract(json.load(open(a.functional_json)))
    if a.mode == "write":
        os.makedirs(os.path.dirname(a.golden), exist_ok=True)
        with open(a.golden, "w") as f:
            json.dump(got, f, indent=1, sort_keys=True)
        print("golden: wrote %d flows -> %s" % (len(got), a.golden))
        return
    want = json.load(open(a.golden))
    out = []
    diff(want, got, "flows", out)
    for p, w, g in out:
        print("GOLDEN MISMATCH %s: want %s got %s" % (p, json.dumps(w)[:160], json.dumps(g)[:160]))
    print("golden(functional): %d flows, %d mismatches" % (len(want), len(out)))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"mismatches": [{"path": p, "want": w, "got": g} for p, w, g in out]},
                      f, indent=1, default=str)
    sys.exit(1 if out else 0)


if __name__ == "__main__":
    main()
