#!/usr/bin/env python
"""Turn verify.sh's results.tsv into one table: OUT/summary.md + OUT/summary.json.

usage: summary.py OUT [--mode quick|full] [--paths "numba numpy"] [--repo R] [--wall SECONDS]
Exit 0 only if no row is FAIL (and at least one row PASSed).
For each FAIL row the last lines of its log are appended, so the first failing check is
readable without opening anything else.
"""
import argparse, json, os, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mode", default="?")
    ap.add_argument("--paths", default="?")
    ap.add_argument("--repo", default="?")
    ap.add_argument("--wall", default="?")
    a = ap.parse_args()
    rows = []
    with open(os.path.join(a.out, "results.tsv")) as f:
        for line in f:
            name, path, status, secs, ev = line.rstrip("\n").split("\t")
            rows.append({"check": name, "path": path, "status": status, "seconds": float(secs),
                         "evidence": ev})
    fails = [r for r in rows if r["status"] == "FAIL"]
    ok = not fails and any(r["status"] == "PASS" for r in rows)
    md = ["# star-sandbox verify: %s" % ("PASS" if ok else "FAIL"), "",
          "mode `%s`, kernel paths `%s`, repo `%s`, wall %ss, evidence `%s`" % (
              a.mode, a.paths, a.repo, a.wall, a.out), "",
          "| check | path | result | s | evidence |", "|---|---|---|---|---|"]
    md += ["| %s | %s | %s | %.1f | %s |" % (r["check"], r["path"], r["status"], r["seconds"],
                                               r["evidence"]) for r in rows]
    for r in fails:
        log = os.path.join(a.out, r["evidence"])
        tail = ""
        if os.path.isfile(log):
            with open(log, errors="replace") as f:
                lines = [l.rstrip() for l in f if l.strip() and "pygame-ce" not in l]
            # failure lines first: they say what broke
            keys = ("FAIL", "MISMATCH", "PROBLEM", "DIFF", "Error", "assert", "BLANK", "failed")
            hits = [l for l in lines if any(k in l for k in keys)]
            tail = "\n".join((hits[:12] or []) + ["..."] + lines[-6:])
        md += ["", "## FAIL %s [%s]" % (r["check"], r["path"]), "```", tail[:4000], "```"]
    text = "\n".join(md) + "\n"
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(text)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"ok": ok, "mode": a.mode, "paths": a.paths, "repo": a.repo, "wall_s": a.wall,
                   "rows": rows}, f, indent=1)
    print(text)
    print("verify: %s (%d checks, %d failed) -> %s" % ("PASS" if ok else "FAIL", len(rows),
                                                      len(fails), a.out))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
