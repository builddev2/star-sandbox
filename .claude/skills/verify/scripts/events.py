#!/usr/bin/env python
"""Scenario event logs: deterministic physics runs of the preset worlds, no UI.

usage: events.py --repo PATH --out FILE [--golden FILE] [--write-golden FILE]

Kernel path: numba unless STARSANDBOX_NO_NUMBA=1 (pinned up front by _harness.select_kernels).
Scenarios (src/scenarios.py): black_hole 40 d (80 x 0.5 d), solar_system 365 d (73 x 5 d),
two_body 3650 d (100 x 36.5 d), each through Simulation.advance(dt, budget_s=inf).
Records per advance with an impact: sim time, event count, outcomes + positions; at the end
n, body kinds, energy / momentum drift, positions.

Absolute checks (exit 1): every position finite, and the kernel path unchanged at the end.
--golden FILE: the discrete facts (n_final, events_total, outcome sequence, kinds) must equal
the committed expectation exactly -- counts and kinds, never floats.
--write-golden FILE: write those facts from this run (only from a clean, verified tree).
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H

SPANS = {"black_hole": (80, 0.5), "solar_system": (73, 5.0), "two_body": (100, 36.5)}
GOLDEN_KEYS = ("n_final", "events_total", "outcomes", "kinds")


def run(repo):
    H.use_repo(repo)
    import numpy as np
    from src import scenarios
    from src.sim import Simulation
    path = H.select_kernels()
    out = {"path": path, "scenarios": {}}
    for name, (steps, dt) in SPANS.items():
        sim = Simulation(world=getattr(scenarios, name)())
        w = sim.world

        def mom():
            return (w.mass[:w.n, None] * w.vel[:w.n]).sum(axis=0)
        e0, p0 = w.total_energy(), mom()
        pscale = float(np.abs(w.mass[:w.n, None] * w.vel[:w.n]).sum())
        log = []
        for _ in range(steps):
            sim.advance(dt, budget_s=float("inf"))
            if sim.events or sim.impacts:
                log.append({"t": float(w.time), "events": int(sim.events),
                            "impacts": [[str(e.outcome), list(e.pos)] for e in sim.impacts]})
        out["scenarios"][name] = {
            "n_final": int(w.n), "events_total": sum(x["events"] for x in log),
            "outcomes": [o for x in log for o, _ in x["impacts"]], "log": log,
            "kinds": sorted(str(b.kind) for b in w.bodies[:w.n]),
            "dE_rel": float(abs((w.total_energy() - e0) / e0)),
            "dP_rel": float(np.linalg.norm(mom() - p0) / pscale),
            "pos": w.pos[:w.n].tolist(), "finite": bool(np.all(np.isfinite(w.pos[:w.n])))}
    out["kernels"] = H.kernel_status()
    return out


def golden_of(res):
    return {k: {g: v[g] for g in GOLDEN_KEYS} for k, v in res["scenarios"].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--golden", default=None)
    ap.add_argument("--write-golden", default=None)
    a = ap.parse_args()
    res = run(os.path.abspath(a.repo))
    problems = []
    for k, v in res["scenarios"].items():
        if not v["finite"]:
            problems.append("%s: non-finite positions" % k)
    if not H.kernels_still_ok():
        problems.append("kernel path changed during the run: %r" % res["kernels"])
    if a.golden:
        want, got = json.load(open(a.golden)), golden_of(res)
        for scen in sorted(set(want) | set(got)):
            for g in GOLDEN_KEYS:
                w_, g_ = want.get(scen, {}).get(g), got.get(scen, {}).get(g)
                if w_ != g_:
                    problems.append("golden %s.%s: want %s got %s"
                                    % (scen, g, json.dumps(w_)[:200], json.dumps(g_)[:200]))
    if a.write_golden:
        H.write_json(a.write_golden, golden_of(res))
    res["problems"] = problems
    res["ok"] = not problems
    H.write_json(a.out, res)
    for k, v in res["scenarios"].items():
        print("%s: n=%d events=%d outcomes=%s dE=%.3e dP=%.3e finite=%s" % (
            k, v["n_final"], v["events_total"], sorted(set(v["outcomes"])), v["dE_rel"],
            v["dP_rel"], v["finite"]))
    for p in problems:
        print("PROBLEM", p)
    print("events[%s]: %s" % (res["path"], "ok" if res["ok"] else "FAIL"))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
