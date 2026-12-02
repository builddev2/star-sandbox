#!/usr/bin/env python
"""Deterministic screenshots of every preset scenario.

usage: screens.py --repo PATH --outdir DIR [--frames 0,30,120,300] [--out FILE]

For each scenario in src.app.state.SCENARIOS (the presets the Restart button can load):
switch to it through the app state, reset, step fixed 16 ms frames with an unlimited
physics budget and a virtual clock, and save the display surface at each frame mark.
"""
import argparse, hashlib, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H

#: A drawn frame (starfield + bodies + interface) has far more; a black or frozen-fill
#: surface has 1-2.  Sampled every 7th pixel.
MIN_COLOURS = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--out", default=None, help="JSON summary (default OUTDIR/screens.json)")
    ap.add_argument("--frames", default="0,30,120,300")
    a = ap.parse_args()
    H.use_repo(a.repo)
    marks = sorted(int(x) for x in a.frames.split(","))
    os.makedirs(a.outdir, exist_ok=True)
    import pygame
    from src.app import state as state_mod
    app = H.make_app(saves_dir=tempfile.mkdtemp(prefix="verify_screens_saves_"), deterministic=True)
    app.state.start_new()
    shots = []
    blank = []
    t0 = time.perf_counter()
    for scen in state_mod.SCENARIOS:
        # Fresh camera/view/effects per scenario so earlier scenarios cannot leak in.
        while app.state.scenario != scen:
            app.state.cycle_scenario()
        app.state.reset()
        app.state.effects.clear()
        app.state.camera.reset_view()
        app.state.time_index = state_mod.DEFAULT_TIME_INDEX
        frame = 0
        for m in marks:
            if m > frame:
                H.step(app, m - frame)
                frame = m
            elif m == 0:
                # Frame 0: one paused frame draws the reset state without physics.
                app.state.sim.paused = True
                H.step(app, 1)
                app.state.sim.paused = False
            path = os.path.join(a.outdir, "%s_f%04d.png" % (scen, m))
            pygame.image.save(app.ctx.surface, path)
            raw = pygame.image.tobytes(app.ctx.surface, "RGB")
            # Absolute check: a real frame has the sky, bodies, HUD -- hundreds of colours.
            colours = len(set(raw[i:i + 3] for i in range(0, len(raw), 3 * 7)))
            if colours < MIN_COLOURS:
                blank.append("%s f%d: only %d colours" % (scen, m, colours))
            shots.append({"scenario": scen, "frame": m, "file": os.path.basename(path),
                          "sha1": hashlib.sha1(raw).hexdigest(),
                          "n": int(app.state.sim.world.n),
                          "sim_time": float(app.state.sim.world.time)})
    app.state.running = False
    app.run()
    out = a.out or os.path.join(a.outdir, "screens.json")
    kernels = H.kernel_status()
    H.write_json(out, {"repo": a.repo, "kernels": kernels, "scenarios": list(state_mod.SCENARIOS),
                       "frames": marks, "size": None if not shots else
                       list(pygame.image.load(os.path.join(a.outdir, shots[0]["file"])).get_size()),
                       "shots": shots, "blank": blank, "wall_s": time.perf_counter() - t0})
    print("screens[%s]: %d PNGs -> %s; kernels at end %s" % (kernels["requested"], len(shots), a.outdir, kernels))
    for b in blank:
        print("BLANK", b)
    sys.exit(0 if H.kernels_still_ok() and not blank else 1)


if __name__ == "__main__":
    main()
