#!/usr/bin/env python
"""Wall-clock smoke run of the real App (real clock, real physics budget).

usage: smoke.py --repo PATH --out FILE --saves DIR [--driver dummy|xvfb] [--seconds 120]
For xvfb wrap the call:  SDL_VIDEODRIVER=x11 xvfb-run -a -s "-screen 0 1280x800x24" python smoke.py --driver xvfb ...

Cycles through every scenario in src.app.state.SCENARIOS (via the scenario + Restart buttons)
and several time speeds (via the [ ] keys), visits every tool by hotkey, throws a body per
segment, and checks finite positions every frame and invariants.check_world every 10 frames.
Quits by posting pygame.QUIT and letting App.run() exit.  Exit code 1 on any failure.
"""
import argparse, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H

SPEEDS = (0, 5, 7, 9)       # TIME_SCALES indices: 1 hr/s, 1 month/s (default), 1 yr/s, 10 yr/s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--driver", choices=("dummy", "xvfb"), default="dummy")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--saves", required=True, help="scratch slot folder; never the repo's saves/")
    a = ap.parse_args()
    if a.driver == "dummy":
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    H.use_repo(a.repo)
    import numpy as np
    import pygame
    from src import invariants
    from src.app import state as state_mod, tools

    res = {"repo": a.repo, "driver_requested": a.driver, "env_SDL_VIDEODRIVER": os.environ.get("SDL_VIDEODRIVER"),
           "seconds_requested": a.seconds, "segments": [], "frames_per_scenario": {},
           "exceptions": [], "checks": 0, "ok": False}
    t_start = time.perf_counter()
    app = None
    try:
        app = H.make_app(saves_dir=a.saves, deterministic=False)
        res["sdl_driver"] = pygame.display.get_driver()
        res["buffer"] = [app.ctx.width, app.ctx.height]
        if a.driver == "xvfb" and res["sdl_driver"] != "x11":
            raise RuntimeError("asked for xvfb but SDL driver is %r" % res["sdl_driver"])
        if a.driver == "dummy" and res["sdl_driver"] != "dummy":
            raise RuntimeError("asked for dummy but SDL driver is %r" % res["sdl_driver"])
        H.click_control(app, "start.new")                     # the opening menu, as a user
        scen_list = list(state_mod.SCENARIOS)
        tool_keys = list(tools.TOOLS)
        n_seg = len(scen_list) * len(SPEEDS)
        seg_s = a.seconds / n_seg
        frames_total = 0
        for rep in range(1000):
            for scen in scen_list:
                # Pick the scenario with the button, then Restart -- as a child would.
                guard = 0
                while app.state.scenario != scen:
                    H.click_control(app, "scenario.cycle"); guard += 1
                    assert guard <= len(scen_list), "scenario button never reached %s" % scen
                H.click_control(app, "sim.reset")
                for si, speed in enumerate(SPEEDS):
                    while app.state.time_index < speed:
                        H.key(app, pygame.K_RIGHTBRACKET)
                    while app.state.time_index > speed:
                        H.key(app, pygame.K_LEFTBRACKET)
                    assert app.state.time_index == speed
                    # one tool per segment, and one throw from the Throw tool
                    H.key(app, tool_keys[(si + rep) % len(tool_keys)])
                    if si == 1:
                        H.key(app, pygame.K_2)                    # Throw tool
                        cx, cy = app.ctx.width * 0.7, app.ctx.height * 0.3
                        H.drag(app, (cx, cy), (cx + 15, cy - 10))
                        H.key(app, pygame.K_1)
                    t_seg = time.perf_counter(); f = 0; max_n = 0
                    while time.perf_counter() - t_seg < seg_s:
                        H.step(app, 1); f += 1
                        w = app.state.sim.world
                        max_n = max(max_n, w.n)
                        if not np.all(np.isfinite(w.pos[:w.n])):
                            raise AssertionError("non-finite positions in %s at speed %d" % (scen, speed))
                        if f % 10 == 0:
                            invariants.check_world(w); res["checks"] += 1
                    invariants.check_world(app.state.sim.world); res["checks"] += 1
                    frames_total += f
                    res["frames_per_scenario"][scen] = res["frames_per_scenario"].get(scen, 0) + f
                    res["segments"].append({"scenario": scen, "time_index": speed,
                                            "time_label": app.state.time_label, "frames": f,
                                            "n_end": int(app.state.sim.world.n), "n_max": int(max_n),
                                            "sim_time": float(app.state.sim.world.time),
                                            "last_ratio": float(app.state.sim.last_ratio)})
            if time.perf_counter() - t_start >= a.seconds:
                break
        res["final"] = H.snapshot(app)
        res["impact_outcomes"] = sorted(set(H.REC.outcomes))
        res["events_total"] = H.REC.events
        res["frames_total"] = frames_total
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        rc = app.run()
        res["run_returned"] = rc
        res["kernels"] = H.kernel_status()
        res["ok"] = rc == 0 and not app.state.running and H.kernels_still_ok()
        if not H.kernels_still_ok():
            res["exceptions"].append("kernel path changed during the run: %r" % res["kernels"])
    except Exception:
        res["exceptions"].append(traceback.format_exc())
    res["wall_s"] = time.perf_counter() - t_start
    res["ok"] = bool(res["ok"] and not res["exceptions"])
    H.write_json(a.out, res)
    print("smoke[%s/%s/%s]: ok=%s frames=%s per-scenario=%s exceptions=%d wall=%.1fs"
          % (a.driver, res.get("sdl_driver"), H.kernel_status()["requested"], res["ok"], res.get("frames_total"),
             res["frames_per_scenario"], len(res["exceptions"]), res["wall_s"]))
    for e in res["exceptions"]:
        print(e)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
