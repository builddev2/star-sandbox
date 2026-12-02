"""Shared helpers for the verify skill's drivers (imported by the scripts beside it).

Nothing in here modifies the repo under test: determinism is obtained by monkeypatching at
runtime (virtual clock for pygame ticks + clock.tick, unlimited physics budget), and the
kernel path is chosen up front (``select_kernels``) instead of whenever the app's background
warm-up thread happens to finish.
"""
import json
import math
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

# Start / exit stamps on stderr, so a step whose wall time in verify.sh's table is far above
# its own measured work shows whether the time went before the driver ran or after it ended.
import atexit as _atexit
import time as _time
_T0 = _time.time()
print("[harness] pid %d start %.3f" % (os.getpid(), _T0), file=sys.stderr, flush=True)
_atexit.register(lambda: print("[harness] pid %d exit %.3f (+%.1f s)" % (
    os.getpid(), _time.time(), _time.time() - _T0), file=sys.stderr, flush=True))

FRAME_MS = 16          # fixed frame time used in deterministic mode (0.016 s per frame)


def no_numba():
    """True when this process was asked for the numpy path (STARSANDBOX_NO_NUMBA=1)."""
    return os.environ.get("STARSANDBOX_NO_NUMBA", "") not in ("", "0")


def select_kernels():
    """Pin the physics to one kernel path for the whole run, before the App exists.

    numba path: ``fastkernels.warm_up()`` loads the compiled kernels synchronously, so every
    frame from the first one runs compiled (the app alone would switch mid-run, whenever its
    background thread finished).  numpy path: STARSANDBOX_NO_NUMBA=1 must have put the module
    in state "disabled".  Raises if the requested path is not what we got.
    """
    from src import fastkernels
    if no_numba():
        if fastkernels.state != "disabled" or fastkernels.ACTIVE:
            raise RuntimeError("STARSANDBOX_NO_NUMBA=1 but fastkernels.state=%r ACTIVE=%r"
                               % (fastkernels.state, fastkernels.ACTIVE))
        return "numpy"
    if not fastkernels.warm_up(timeout=600):
        raise RuntimeError("numba path requested but fastkernels did not activate "
                           "(state=%r); run doctor.py" % fastkernels.state)
    return "numba"


def kernel_status():
    """Where the kernels are now.  A numba run whose kernel raised mid-run would have fallen
    back to numpy silently (fastkernels.fail), so drivers check this again at the end."""
    from src import fastkernels
    return {"requested": "numpy" if no_numba() else "numba",
            "state": fastkernels.state, "active": bool(fastkernels.ACTIVE)}


def kernels_still_ok():
    k = kernel_status()
    return (k["state"] == "disabled" and not k["active"]) if k["requested"] == "numpy" \
        else (k["state"] == "ready" and k["active"])


def use_repo(repo):
    repo = os.path.abspath(repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    return repo


def write_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True, default=_jsonable)
    return path


def _jsonable(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    return repr(o)


class VirtualClock:
    """Stands in for pygame.time.Clock *and* pygame.time.get_ticks: every tick advances
    exactly FRAME_MS, so frame_dt, effects, explain settling, double-click windows,
    stepper repeats and the selection tether all see the same time on every run."""

    def __init__(self, ms=FRAME_MS):
        self.ms = ms
        self.now = 100_000          # arbitrary non-zero start

    def tick(self, fps=0):
        self.now += self.ms
        return self.ms

    def get_ticks(self):
        return self.now


def make_deterministic_budget():
    """Unlimited wall-clock physics budget: Simulation.advance always simulates the full
    request, so the result no longer depends on machine speed."""
    from src import sim as sim_mod
    orig = sim_mod.Simulation.advance
    if getattr(orig, "_harness_wrapped", False):
        return

    def advance(self, days, budget_s=None):
        return orig(self, days, budget_s=float("inf"))
    advance._harness_wrapped = True
    sim_mod.Simulation.advance = advance


def make_app(saves_dir, deterministic=True):
    """Construct the real App.  deterministic=True: virtual clock + infinite budget."""
    import pygame
    clock = None
    if deterministic:
        clock = VirtualClock()
        pygame.time.get_ticks = clock.get_ticks
        make_deterministic_budget()
    select_kernels()
    from src.app.main import App
    app = App(fullscreen=False, saves_dir=saves_dir)
    if deterministic:
        app.clock = clock
    return app


# --- input as a user would produce it ------------------------------------------------

def to_window(app, pos):
    """Internal pixel -> window point (inverse of ctx.to_internal)."""
    ctx = app.ctx
    if getattr(ctx, "_identity", True):
        return (int(round(pos[0])), int(round(pos[1])))
    return (int(round(pos[0] / ctx.s)), int(round(pos[1] / ctx.s)))


def post(etype, **kw):
    import pygame
    pygame.event.post(pygame.event.Event(etype, **kw))


def key(app, k, mod=0, unicode="", frames=1):
    import pygame
    post(pygame.KEYDOWN, key=k, mod=mod, unicode=unicode, scancode=0)
    post(pygame.KEYUP, key=k, mod=mod, unicode=unicode, scancode=0)
    return step(app, frames)


def mouse_down(app, pos):
    import pygame
    w = to_window(app, pos)
    post(pygame.MOUSEMOTION, pos=w, rel=(0, 0), buttons=(0, 0, 0))
    post(pygame.MOUSEBUTTONDOWN, pos=w, button=1)


def mouse_move(app, pos):
    import pygame
    post(pygame.MOUSEMOTION, pos=to_window(app, pos), rel=(0, 0), buttons=(1, 0, 0))


def mouse_up(app, pos):
    import pygame
    post(pygame.MOUSEBUTTONUP, pos=to_window(app, pos), button=1)


def click(app, pos, frames=1):
    mouse_down(app, pos)
    mouse_up(app, pos)
    return step(app, frames)


def drag(app, p0, p1, moves=4):
    """Press at p0, move over `moves` frames, release at p1."""
    mouse_down(app, p0)
    step(app, 1)
    for k in range(1, moves + 1):
        t = k / moves
        mouse_move(app, (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t))
        step(app, 1)
    mouse_up(app, p1)
    return step(app, 1)


def find_control(app, cid, payload=None, label_contains=None):
    for c in app.ui.controls:
        if c.id != cid or c.rect is None:
            continue
        if payload is not None and c.payload != payload:
            continue
        if label_contains is not None and label_contains not in (c.label or ""):
            continue
        return c
    return None


def click_control(app, cid, payload=None, frames=1, required=True):
    c = find_control(app, cid, payload)
    if c is None:
        if required:
            raise AssertionError("control %r (payload %r) not on screen; have %s"
                                 % (cid, payload, sorted({x.id for x in app.ui.controls})))
        return False
    if not c.clickable:
        raise AssertionError("control %r is not clickable (disabled)" % cid)
    click(app, c.rect.center, frames)
    return True


# --- stepping with observation -------------------------------------------------------

class Recorder:
    """Accumulates events/impacts seen across step() calls."""

    def __init__(self):
        self.events = 0
        self.outcomes = []

    def reset(self):
        self.events = 0
        self.outcomes = []


REC = Recorder()


def step(app, frames=1):
    for _ in range(frames):
        app.step_once()
        sim = app.state.sim
        REC.events += int(sim.events)
        REC.outcomes.extend(str(e.outcome) for e in sim.impacts)
    return app


def body_screen(app, index):
    w = app.state.sim.world
    p = app.state.camera.world_to_screen(w.pos[index])
    return (float(p[0]), float(p[1]))


def isolated_bodies(app, min_sep=24, margin=30):
    """Indices of bodies on screen, away from every other body and from the UI, so a
    click at their position picks exactly them."""
    w = app.state.sim.world
    W, H = app.ctx.width, app.ctx.height
    pts = [body_screen(app, i) for i in range(w.n)]
    out = []
    for i, (x, y) in enumerate(pts):
        if not (margin <= x <= W - margin and margin <= y <= H - margin):
            continue
        if app.ui.blocks((int(x), int(y))):
            continue
        if all(j == i or math.hypot(x - a, y - b) >= min_sep for j, (a, b) in enumerate(pts)):
            out.append(i)
    return out


def snapshot(app):
    """Observable state, for recording and cross-run comparison."""
    import numpy as np
    st = app.state
    w = st.sim.world
    n = w.n
    kinds = {}
    for b in w.bodies[:n]:
        kinds[b.kind] = kinds.get(b.kind, 0) + 1
    return {
        "n": int(n),
        "kinds": kinds,
        "names": sorted(b.name for b in w.bodies[:n]),
        "tool": st.tool_name,
        "paused": bool(st.sim.paused),
        "time_index": int(st.time_index),
        "time_label": st.time_label,
        "scenario": st.scenario,
        "sim_time": float(w.time),
        "selected_id": st.selected_id,
        "dialog": None if st.dialog is None else st.dialog.kind,
        "running": bool(st.running),
        "total_mass": float(np.sum(w.mass[:n])),
        "pos_sum": [float(v) for v in np.sum(w.pos[:n], axis=0)],
        "pos_abs_sum": float(np.sum(np.abs(w.pos[:n]))),
        "finite": bool(np.all(np.isfinite(w.pos[:n])) and np.all(np.isfinite(w.vel[:n]))),
    }
