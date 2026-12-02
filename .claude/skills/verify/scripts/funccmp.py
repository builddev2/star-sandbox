#!/usr/bin/env python
"""Compare two functional.py results.  Exact for discrete fields, rtol for floats.

usage: funccmp.py A.json B.json [--rtol 1e-9] [--atol 1e-15] [--out FILE]
Exit 1 on any mismatch (including a flow that is ok in one and failing in the other).
Ignored: the 'error' traceback text and the top-level 'repo' path.
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H


def walk(a, b, path, out, rtol, atol):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
        if a != b:
            out.append((path, a, b))
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                out.append((path, a, b))
        elif not (math.isclose(a, b, rel_tol=rtol, abs_tol=atol) or (math.isnan(a) and math.isnan(b))):
            out.append((path, a, b))
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((path + "." + k, a.get(k, "<missing>"), b.get(k, "<missing>")))
            else:
                walk(a[k], b[k], path + "." + k, out, rtol, atol)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path + ".len", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, "%s[%d]" % (path, i), out, rtol, atol)
        return
    if a != b:
        out.append((path, a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--atol", type=float, default=1e-15)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    A, B = json.load(open(a.a)), json.load(open(a.b))
    mism = []
    flows = sorted(set(A["flows"]) | set(B["flows"]))
    per_flow = {}
    for name in flows:
        fa, fb = A["flows"].get(name), B["flows"].get(name)
        m = []
        if fa is None or fb is None:
            m.append(("flows." + name, "present" if fa else "<missing>", "present" if fb else "<missing>"))
        else:
            walk(fa.get("ok"), fb.get("ok"), "flows.%s.ok" % name, m, a.rtol, a.atol)
            walk(fa.get("obs", {}), fb.get("obs", {}), "flows.%s.obs" % name, m, a.rtol, a.atol)
        per_flow[name] = {"ok_a": bool(fa and fa["ok"]), "ok_b": bool(fb and fb["ok"]), "mismatches": len(m)}
        mism += m
    for p, x, y in mism:
        print("MISMATCH %s: A=%s B=%s" % (p, json.dumps(x)[:120], json.dumps(y)[:120]))
    print("funccmp: %d flows, %d mismatches" % (len(flows), len(mism)))
    if a.out:
        H.write_json(a.out, {"a": a.a, "b": a.b, "flows": per_flow,
                             "mismatches": [{"path": p, "a": x, "b": y} for p, x, y in mism]})
    sys.exit(1 if mism else 0)


if __name__ == "__main__":
    main()
