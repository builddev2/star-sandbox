#!/usr/bin/env python
"""Experience metrics, each run in a FRESH subprocess.

usage: perf.py --repo PATH --out FILE [--runs 5] [--cold] [--quick] [--ns 15,200,1000]

  frame      App.step_once at n bodies (solar system padded with light debris, as in
             scratch/v2/world_build.py), default time speed, REAL physics budget; clock.tick
             is stubbed to 16 ms without sleeping so frame time = CPU work.  30 warm-up +
             120 measured frames (60 at n>=1000).  Per run: median and p95 frame ms,
             simulated days per frame.
  startup    process spawn -> App() constructed -> first frame done, and the max frame time
             of the first 60 frames (after start.new, i.e. running).  --cold deletes every
             numba cache file (*.nbi, *.nbc) and every __pycache__ under REPO before EACH run;
             otherwise one untimed startup run happens first to warm the caches.
  blackhole  black_hole scenario, 40 simulated days, advance(<=0.5 d, budget inf): wall s.
--quick: smoke-test sizes (warm 5, measured 20/10 frames, 5 black-hole days); not for numbers.
Output metrics are lists of per-run values (lower is better), consumed by perfcmp.py.
"""
import argparse, json, os, shutil, statistics, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# --------------------------------------------------------------------------- children
def _child_env(repo):
    os.environ["SDL_VIDEODRIVER"] = "dummy"; os.environ["SDL_AUDIODRIVER"] = "dummy"
    sys.path.insert(0, repo)


def build_world(n_target, world):
    """Copy of scratch/v2/world_build.build: solar system padded to n with light debris."""
    import math
    import numpy as np
    from src import scenarios, materials, units
    from src.body import KIND_DEBRIS
    w = scenarios.solar_system(world=world)
    rng = np.random.default_rng(0)
    rock = materials.get("rock")
    while w.n < n_target:
        r = rng.uniform(40, 60); th = rng.uniform(0, 2 * np.pi)
        pos = np.array([r * np.cos(th), r * np.sin(th)])
        v = math.sqrt(units.G * 1.0 / r)
        vel = np.array([-v * np.sin(th), v * np.cos(th)])
        w.add("D", rock, 1e-12, units.radius_from_mass_density(1e-12, rock.density), pos, vel,
              kind=KIND_DEBRIS)
    return w


class _StubClock:
    def tick(self, fps=0):
        return 16


def child_frame(repo, n, warm, frames):
    _child_env(repo)
    from src.app.main import App
    from src.sim import Simulation
    from src.world import World
    app = App(fullscreen=False, saves_dir=tempfile.mkdtemp(prefix="verify_perf_saves_"))
    app.state.start_new()
    app.clock = _StubClock()
    app.state.sim = Simulation(build_world(n, World(capacity=max(200, n))))
    for _ in range(warm):
        app.step_once()
    ts = []
    t_sim0 = app.state.sim.world.time
    for _ in range(frames):
        t = time.perf_counter(); app.step_once(); ts.append((time.perf_counter() - t) * 1e3)
    ts_sorted = sorted(ts)
    p95 = ts_sorted[min(len(ts) - 1, int(round(0.95 * (len(ts) - 1))))]
    return {"n": int(app.state.sim.world.n), "median_ms": statistics.median(ts), "p95_ms": p95,
            "mean_ms": sum(ts) / len(ts), "max_ms": max(ts),
            "days_per_frame": (app.state.sim.world.time - t_sim0) / frames,
            "requested_days_per_frame": app.state.days_per_second * 0.016,
            "time_label": app.state.time_label}


def child_startup(repo, t_spawn):
    t_proc = time.time()
    _child_env(repo)
    from src.app.main import App
    t_import = time.time()
    app = App(fullscreen=False, saves_dir=tempfile.mkdtemp(prefix="verify_perf_saves_"))
    t_app = time.time()
    app.state.start_new()
    app.clock = _StubClock()
    ft = []
    for k in range(60):
        t = time.perf_counter(); app.step_once(); ft.append((time.perf_counter() - t) * 1e3)
        if k == 0:
            t_first = time.time()
    return {"spawn_to_main_s": t_proc - t_spawn, "spawn_to_import_s": t_import - t_spawn,
            "spawn_to_app_s": t_app - t_spawn, "spawn_to_first_frame_s": t_first - t_spawn,
            "first_frame_ms": ft[0], "max_frame_first60_ms": max(ft)}


def child_blackhole(repo, days):
    _child_env(repo)
    import numpy as np
    from src import scenarios
    from src.sim import Simulation
    sim = Simulation(world=scenarios.black_hole())
    ev = 0
    t0 = time.perf_counter()
    while sim.world.time < days:
        sim.advance(min(0.5, days - sim.world.time + 1e-12), budget_s=float("inf")); ev += sim.events
    return {"wall_s": time.perf_counter() - t0, "n_final": int(sim.world.n), "events": ev,
            "sim_days": float(sim.world.time), "finite": bool(np.all(np.isfinite(sim.world.pos[:sim.world.n])))}


# --------------------------------------------------------------------------- parent
def run_child(args, timeout=900):
    t_spawn = time.time()
    cmd = [sys.executable, os.path.abspath(__file__), "--child"] + [str(x) for x in args] + ["--spawn", repr(t_spawn)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("child %s failed:\n%s\n%s" % (args, r.stdout[-2000:], r.stderr[-4000:]))
    return json.loads(r.stdout.strip().splitlines()[-1])


def clean_caches(repo):
    removed = 0
    for root, dirs, files in os.walk(repo):
        if ".git" in root.split(os.sep):
            continue
        for f in files:
            if f.endswith((".nbi", ".nbc")):
                os.remove(os.path.join(root, f)); removed += 1
        for d in list(dirs):
            if d == "__pycache__":
                shutil.rmtree(os.path.join(root, d)); dirs.remove(d); removed += 1
    return removed


def main():
    if "--child" in sys.argv:
        argv = sys.argv[sys.argv.index("--child") + 1:]
        spawn = float(argv[argv.index("--spawn") + 1]); argv = argv[:argv.index("--spawn")]
        kind, repo = argv[0], argv[1]
        if kind == "frame":
            res = child_frame(repo, int(argv[2]), int(argv[3]), int(argv[4]))
        elif kind == "startup":
            res = child_startup(repo, spawn)
        else:
            res = child_blackhole(repo, float(argv[2]))
        print(json.dumps(res))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ns", default="15,200,1000")
    ap.add_argument("--warm", type=int, default=None, help="override warm-up frames (steady state)")
    ap.add_argument("--skip", default="", help="comma list of frame,startup,blackhole to skip")
    a = ap.parse_args()
    import _harness as H
    repo = os.path.abspath(a.repo)
    ns = [int(x) for x in a.ns.split(",") if x]
    warm, meas, meas_big, bh_days = (5, 20, 10, 5.0) if a.quick else (30, 120, 60, 40.0)
    if a.warm is not None:
        warm = a.warm
    skip = set(a.skip.split(","))
    out = {"repo": repo, "runs": a.runs, "cold": a.cold, "quick": a.quick,
           "config": {"warm": warm, "frames": meas, "frames_n1000": meas_big, "blackhole_days": bh_days},
           "metrics": {}, "info": {}, "raw": {}}
    M, I, R = out["metrics"], out["info"], out["raw"]
    t0 = time.time()

    if "startup" not in skip:
        if not a.cold:
            run_child(["startup", repo])                     # untimed warm-up (fills caches)
        R["startup"] = []
        for _ in range(a.runs):
            if a.cold:
                time.sleep(15)   # let any precompile child from the previous run finish first
                I.setdefault("cold_removed", []).append(clean_caches(repo))
            R["startup"].append(run_child(["startup", repo]))
        for k in ("spawn_to_app_s", "spawn_to_first_frame_s", "max_frame_first60_ms", "first_frame_ms"):
            M["startup_" + k] = [r[k] for r in R["startup"]]

    if "frame" not in skip:
        for n in ns:
            f = meas_big if n >= 1000 else meas
            R["frame_n%d" % n] = [run_child(["frame", repo, n, warm, f]) for _ in range(a.runs)]
            rs = R["frame_n%d" % n]
            M["frame_n%d_median_ms" % n] = [r["median_ms"] for r in rs]
            M["frame_n%d_p95_ms" % n] = [r["p95_ms"] for r in rs]
            I["frame_n%d_days_per_frame" % n] = [r["days_per_frame"] for r in rs]
            I["frame_n%d_requested_days_per_frame" % n] = rs[0]["requested_days_per_frame"]

    if "blackhole" not in skip:
        R["blackhole"] = [run_child(["blackhole", repo, bh_days]) for _ in range(a.runs)]
        M["blackhole_%gd_wall_s" % bh_days] = [r["wall_s"] for r in R["blackhole"]]
        I["blackhole_n_final"] = [r["n_final"] for r in R["blackhole"]]
        I["blackhole_events"] = [r["events"] for r in R["blackhole"]]

    out["wall_s"] = time.time() - t0
    H.write_json(a.out, out)
    for k, v in M.items():
        print("%-36s median=%9.3f  runs=%s" % (k, statistics.median(v), ["%.3f" % x for x in v]))
    for k, v in I.items():
        print("%-36s %s" % (k, v))


if __name__ == "__main__":
    main()
