"""The compiled path, the numpy path, and the switch between them.

``fastkernels`` runs the numpy physics until the compiled kernels are warm,
and for good if numba is missing or fails.  These tests hold that the two
paths do the same thing (events, body counts, positions to float tolerance),
that switching mid-run changes nothing, that every failure mode lands on the
numpy path, and that loading never compiles on the caller's thread.
"""

import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src import fastkernels, scenarios, thermal
from src.sim import Simulation

from .test_black_hole_reference import REFERENCE, run_black_hole

ROOT = Path(__file__).resolve().parent.parent

compiled = pytest.mark.skipif(not fastkernels.ACTIVE,
                              reason="compiled kernels not loaded (numba missing or disabled)")


@pytest.fixture
def numpy_path(monkeypatch):
    """Force the numpy path for one test; restored afterwards."""
    monkeypatch.setattr(fastkernels, "ACTIVE", False)


def _run(world_factory, chunks, chunk_days, switch_at=None):
    """(events, final world) of a scenario advanced with an unlimited budget.
    ``switch_at``: run the numpy path for that many chunks, then compiled --
    what the app does when the warm-up thread finishes mid-run."""
    active = fastkernels.ACTIVE
    sim = Simulation(world=world_factory())
    events = []
    try:
        for c in range(chunks):
            if switch_at is not None:
                fastkernels.ACTIVE = active and c >= switch_at
            sim.advance(chunk_days, budget_s=math.inf)
            sim.update_trails()
            thermal.advance(sim.world, chunk_days)
            events += [(c, e.outcome, sim.world.n) for e in sim.impacts]
    finally:
        if switch_at is not None:
            fastkernels.ACTIVE = active
    return events, sim.world


SCENARIOS = {
    "solar_system": (scenarios.solar_system, 40, 10.0),
    "two_body": (scenarios.two_body, 40, 10.0),
    "black_hole_25d": (scenarios.black_hole, 50, 0.5),
}


def _close(wa, wb, rtol):
    n = wa.n
    assert wb.n == n
    scale = max(1.0, float(np.max(np.abs(wa.pos[:n]))))
    assert np.max(np.abs(wa.pos[:n] - wb.pos[:n])) <= rtol * scale
    assert np.allclose(wa.mass[:n], wb.mass[:n], rtol=1e-12, atol=0.0)


@compiled
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_compiled_and_numpy_paths_agree(name):
    factory, chunks, days = SCENARIOS[name]
    ev_c, w_c = _run(factory, chunks, days)
    fastkernels.ACTIVE = False
    try:
        ev_n, w_n = _run(factory, chunks, days)
    finally:
        fastkernels.ACTIVE = True
    twin = ("_jitkernels.advance inlines Integrator.choose_k and Integrator.step "
            "(and every numba kernel has a numpy twin): keep the compiled copy "
            "equivalent to the numpy code, change both together")
    assert ev_c == ev_n, "%s: compiled events %r != numpy events %r. %s" % (
        name, ev_c, ev_n, twin)
    n = w_c.n
    assert w_n.n == n, "%s: %d bodies compiled, %d numpy. %s" % (name, n, w_n.n, twin)
    scale = max(1.0, float(np.max(np.abs(w_c.pos[:n]))))
    drift = float(np.max(np.abs(w_c.pos[:n] - w_n.pos[:n])))
    assert drift <= 1e-9 * scale, (
        "%s: compiled and numpy positions differ by %.3g AU. %s" % (name, drift, twin))
    _close(w_c, w_n, 1e-9)


@compiled
@pytest.mark.parametrize("switch_at", [1, 17, 33])
def test_switching_paths_mid_run_changes_nothing(switch_at):
    factory, chunks, days = SCENARIOS["black_hole_25d"]
    ev_c, w_c = _run(factory, chunks, days)
    ev_s, w_s = _run(factory, chunks, days, switch_at=switch_at)
    assert ev_s == ev_c and ev_c
    _close(w_c, w_s, 1e-9)


def test_numpy_path_reproduces_black_hole_reference(numpy_path):
    seq, sim = run_black_hole()
    assert seq == REFERENCE
    assert not fastkernels.ACTIVE


@compiled
def test_compiled_black_hole_matches_numpy_positions():
    """The 35-day run (tides, grazes, an accretion, 48 bodies) lands in the
    same place on both paths, not merely with the same events."""
    _, sim_c = run_black_hole()
    fastkernels.ACTIVE = False
    try:
        _, sim_n = run_black_hole()
    finally:
        fastkernels.ACTIVE = True
    _close(sim_c.world, sim_n.world, 1e-6)


@compiled
def test_warm_up_compiled_every_signature_the_physics_uses(monkeypatch):
    """Warm-up must compile exactly what the call sites pass, or the first
    real call would compile again -- seconds, on the main thread."""
    from src import _jitkernels as jk
    for name in jk.KERNELS:
        assert len(getattr(jk, name).signatures) == 1, name
    reached = _record_kernel_calls(monkeypatch)
    _run(scenarios.black_hole, 50, 0.5)
    sim = Simulation(world=scenarios.solar_system())
    sim.advance(1, budget_s=1)             # int days must not add a signature
    sim.world.time = 5                     # nor an int clock
    sim.advance(2, budget_s=math.inf)
    sim.update_trails()
    thermal.settle(sim.world)
    sim.world.clamp_contact_radii(sim.world.radius[:sim.world.n] * 10)
    for name in jk.KERNELS:
        assert len(getattr(jk, name).signatures) == 1, (name, getattr(jk, name).signatures)
    missed = sorted(_kernel_call_sites() - reached)
    assert not missed, (
        f"fastkernels.call site(s) {missed} never reached by this test, so nothing checks "
        "that warm-up compiled the argument types they pass; a mismatch compiles a second "
        "signature on the main thread at the first real call (seconds of freeze). Drive "
        "each new call site here with the argument types the app produces")


@compiled
def test_a_kernel_failing_at_run_time_falls_back_once(monkeypatch, caplog):
    """A compiled kernel that raises part-way: the world is restored, the
    substeps are retaken on the numpy path, it is logged once, and the
    compiled path stays off."""
    factory, chunks, days = SCENARIOS["black_hole_25d"]
    ev_ref, w_ref = _run(factory, chunks, days)

    real = fastkernels._kernels["run_substeps"]
    calls = {"n": 0}

    def flaky(*args):
        calls["n"] += 1
        if calls["n"] == 30:
            real(*args[:12], 3, *args[13:])        # move the arrays, then die
            raise ZeroDivisionError("injected")
        return real(*args)

    monkeypatch.setitem(fastkernels._kernels, "run_substeps", flaky)
    monkeypatch.setattr(fastkernels, "ACTIVE", True)
    monkeypatch.setattr(fastkernels, "state", "ready")
    with caplog.at_level(logging.WARNING, logger="src.fastkernels"):
        ev, w = _run(factory, chunks, days)
    assert calls["n"] == 30
    assert not fastkernels.ACTIVE and fastkernels.state == "failed"
    assert len([r for r in caplog.records if "injected" in r.getMessage()]) == 1
    assert ev == ev_ref
    _close(w_ref, w, 1e-9)


_CHILD = r"""
import json, math, sys, time
{prelude}
t0 = time.perf_counter()
import src.sim
from src import fastkernels, scenarios
imported_numba = "numba" in sys.modules
sim = src.sim.Simulation(world=scenarios.black_hole())
seq = []
for c in range(50):
    sim.advance(0.5, budget_s=math.inf)
    seq += [[c, e.outcome, sim.world.n] for e in sim.impacts]
ok = fastkernels.warm_up(timeout=120)
print(json.dumps(dict(imported_numba=imported_numba, state=fastkernels.state,
                      active=ok, seq=seq, pos=sim.world.pos[:sim.world.n].tolist(),
                      numba_loaded="numba" in sys.modules)))
"""


def _child(prelude="", env=None):
    e = dict(os.environ)
    e.pop("STARSANDBOX_NO_NUMBA", None)
    e.update(env or {})
    out = subprocess.run([sys.executable, "-c", _CHILD.format(prelude=prelude)],
                         cwd=ROOT, env=e, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1]), out.stderr


def _expected_seq():
    events, world = _run(*SCENARIOS["black_hole_25d"])
    return [list(e) for e in events], world


def test_importing_the_physics_does_not_import_numba():
    out = subprocess.run(
        [sys.executable, "-c",
         "import sys, src.sim, src.world, src.collisions, src.destruction, "
         "src.orbits, src.thermal, src.integrator, src.fastkernels; "
         "print('numba' in sys.modules)"],
        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "False", out.stderr


def test_environment_switch_keeps_numba_out(numpy_path):
    got, _ = _child(env={"STARSANDBOX_NO_NUMBA": "1"})
    assert got["state"] == "disabled" and not got["active"]
    assert not got["numba_loaded"]
    seq, world = _expected_seq()
    assert got["seq"] == seq
    assert np.allclose(got["pos"], world.pos[:world.n], rtol=0, atol=1e-9)


def test_numba_missing_falls_back_to_numpy(numpy_path):
    # None in sys.modules makes ``import numba`` raise ImportError.
    got, err = _child(prelude="sys.modules['numba'] = None")
    assert got["state"] == "failed" and not got["active"]
    assert "compiled physics kernels unavailable" in err
    seq, world = _expected_seq()
    assert got["seq"] == seq
    assert np.allclose(got["pos"], world.pos[:world.n], rtol=0, atol=1e-9)


@compiled
def test_background_warm_up_switches_on_in_a_fresh_process():
    """The app's path: Simulation() starts the thread, advance() runs at once
    on whichever path is ready, and the compiled path is on by the end --
    with the same events as a run that was compiled throughout."""
    got, _ = _child()
    assert not got["imported_numba"]
    assert got["state"] == "ready" and got["active"]
    events, world = _run(*SCENARIOS["black_hole_25d"])
    assert got["seq"] == [list(e) for e in events]
    assert np.allclose(got["pos"], world.pos[:world.n], rtol=0, atol=1e-9)


_APP_CHILD = r"""
import faulthandler, os, sys
faulthandler.dump_traceback_later(90, exit=True)     # a hang prints every stack
from src.app.main import App
from src import fastkernels
app = App(fullscreen=False, saves_dir=sys.argv[1])
for _ in range(60):                 # the start menu, real 60 fps clock
    app.step_once()
app.state.start_new()
for _ in range(240):
    app.step_once()
print("frames ok", fastkernels.state)
"""


@pytest.mark.parametrize("cache", ["warm", "cold"])
def test_app_loop_never_hangs_while_the_kernels_load(cache, tmp_path):
    """The real frame loop (real clock, start menu, then play) while the
    background loader imports numba and loads or compiles the kernels, under
    a hard timeout: a loader that ever waits on the frame loop (an idle-time
    gate tried once did) must fail here, not hang.  ``cold`` points numba at
    an empty cache, so the loader compiles in-process for the whole run."""
    e = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    e.pop("STARSANDBOX_NO_NUMBA", None)
    if cache == "cold":
        e["NUMBA_CACHE_DIR"] = str(tmp_path / "numba")
    out = subprocess.run([sys.executable, "-c", _APP_CHILD, str(tmp_path / "saves")],
                         cwd=ROOT, env=e, capture_output=True, text=True, timeout=150)
    assert out.returncode == 0, out.stderr[-4000:]
    last = out.stdout.strip().splitlines()[-1].split()
    assert last[:2] == ["frames", "ok"]
    assert last[2] in (("loading", "ready") if fastkernels.ACTIVE else ("loading", "ready", "failed"))



_QUIT_CHILD = r"""
import os, sys, time
mode, delay, saves = sys.argv[1], float(sys.argv[2]), sys.argv[3]
from src import fastkernels
if mode == "app":
    import pygame
    from src.app.main import App
    app = App(fullscreen=False, saves_dir=saves)
    app.step_once()                     # first frame: go()
else:
    from src.sim import Simulation
    Simulation()                        # starts the loader
    if delay >= 0:
        fastkernels.go()
if delay > 0:
    time.sleep(delay)
print("quit", fastkernels.state, "numba" in sys.modules, time.time(), flush=True)
if mode == "sys.exit":
    sys.exit(0)
if mode == "ctrl-c":
    raise KeyboardInterrupt
if mode == "app":                       # the window's close button
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    sys.exit(app.run())
"""


def _quit_child(mode, delay, tmp_path):
    import time
    e = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
             NUMBA_CACHE_DIR=str(tmp_path / "numba"))     # cold: compiles in-process
    e.pop("STARSANDBOX_NO_NUMBA", None)
    out = subprocess.run([sys.executable, "-c", _QUIT_CHILD, mode, str(delay),
                          str(tmp_path / "saves")],
                         cwd=ROOT, env=e, capture_output=True, text=True, timeout=120)
    ended = time.time()
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("quit ")]
    assert line, (out.returncode, out.stderr[-3000:])
    return out, ended - float(line[-1].split()[3])


@pytest.mark.parametrize("delay", [-1, 0.1, 0.5, 1.5],
                         ids=["before-go", "numba-import", "compiling", "compiling-later"])
@pytest.mark.parametrize("mode", ["end", "sys.exit", "app", "ctrl-c"])
def test_quitting_while_the_kernels_load_never_crashes(mode, delay, tmp_path):
    """Quit at each stage of a cold load -- before go(), while numba
    imports, while LLVM compiles -- by every way out: the script ending,
    sys.exit, the window's close button through App.run, and Ctrl-C.  A
    daemon loader still inside native code at interpreter exit once crashed
    the process (SIGSEGV); ``fastkernels._at_exit`` stops it, waits at most
    ``SHUTDOWN_JOIN_S`` and otherwise skips finalisation.  Quit stays quick."""
    out, quit_s = _quit_child(mode, delay, tmp_path)
    if mode == "ctrl-c":
        # An interrupted exit, never a signal crash: CPython reports an
        # uncaught KeyboardInterrupt as SIGINT (-2), or 1 when the loader
        # thread was joined; _at_exit's own fallback uses 130.
        assert out.returncode in (1, 130, -2), (out.returncode, out.stderr[-3000:])
    else:
        assert out.returncode == 0, (out.returncode, out.stderr[-3000:])
    assert quit_s < fastkernels.SHUTDOWN_JOIN_S + 3.0, quit_s


_STOP_CHILD = r"""
import sys, time
from src import fastkernels
from src.sim import Simulation
Simulation()
fastkernels.go()
t = time.monotonic()
while "numba" not in sys.modules and time.monotonic() - t < 30:
    time.sleep(0.01)
time.sleep(0.3)                           # into the in-process compile
stopped = fastkernels.shutdown(60)
print("stop", stopped, fastkernels.state, fastkernels.ACTIVE)
"""


def test_shutdown_mid_compile_stops_the_loader_and_installs_nothing(tmp_path):
    """Deterministic half of the exit guard: told to stop part-way through a
    cold compile, the loader finishes at most the kernel it is on, then
    stops without switching the compiled path on."""
    from importlib.util import find_spec
    if find_spec("numba") is None:
        pytest.skip("numba not installed: the child has no loader to stop")
    e = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "numba"))
    e.pop("STARSANDBOX_NO_NUMBA", None)
    out = subprocess.run([sys.executable, "-c", _STOP_CHILD], cwd=ROOT, env=e,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-3000:]
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("stop ")][-1].split()
    assert line[1:] == ["True", "loading", "False"], (
        f"child printed {line}, wanted 'stop True loading False': told to stop part-way "
        "through a cold compile, the loader must stop between kernels and leave the "
        "compiled path off, or quitting mid-load can crash at interpreter exit")

@pytest.fixture
def loader_sandbox(monkeypatch):
    """A private copy of the loader's module state, so a test can drive
    ``_background``/``_load`` to any exit without touching the real kernels."""
    import threading
    for name in ("_done", "_go", "_stop"):
        monkeypatch.setattr(fastkernels, name, threading.Event())
    monkeypatch.setattr(fastkernels, "_kernels", {})
    monkeypatch.setattr(fastkernels, "ACTIVE", False)
    monkeypatch.setattr(fastkernels, "state", "loading")
    monkeypatch.setattr(fastkernels, "load_seconds", None)
    monkeypatch.setattr(fastkernels, "_cache_is_warm", lambda: True)
    fastkernels._go.set()


def _cache_check_dies():
    raise RuntimeError("injected")


@pytest.mark.parametrize("exit_path", ["stopped", "nothing_installed", "raised"])
def test_a_loader_that_ends_early_still_releases_warm_up(loader_sandbox, monkeypatch,
                                                         exit_path):
    """Every way the loader thread can end -- told to stop before loading, a
    load that returns having installed nothing, or an exception -- leaves
    ``_done`` set, so ``warm_up()`` never waits on a thread that is gone."""
    if exit_path == "stopped":
        fastkernels._stop.set()
    elif exit_path == "nothing_installed":
        monkeypatch.setattr(fastkernels, "_load", lambda: None)
    else:
        monkeypatch.setattr(fastkernels, "_cache_is_warm", _cache_check_dies)
    fastkernels._background()
    assert fastkernels._done.is_set(), (
        "fastkernels._background ended (%s) without setting _done: "
        "warm_up() waits on _done and would hang on a dead loader. Set _done on "
        "every exit path -- keep `_done.set()` in _background's `finally`." % exit_path)
    assert not fastkernels.ACTIVE


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit, ImportError])
def test_any_failure_inside_the_loader_switches_the_kernels_off(loader_sandbox,
                                                                monkeypatch, exc):
    """numba can surface a failure as anything, KeyboardInterrupt and
    SystemExit included; the loader must fail closed, not let it out."""
    import types

    def warm(should_stop=None):
        raise exc("injected")

    fake = types.ModuleType("src._jitkernels")
    fake.warm, fake.KERNELS = warm, ()
    import src
    monkeypatch.setitem(sys.modules, "src._jitkernels", fake)
    monkeypatch.setattr(src, "_jitkernels", fake, raising=False)
    try:
        fastkernels._load()
    except BaseException as escaped:
        pytest.fail("%r escaped fastkernels._load: the loader must catch "
                    "BaseException (numba failures of any kind), call fail() and "
                    "leave the numpy path on -- an escape kills the loader thread "
                    "or the caller of warm_up()" % escaped)
    assert fastkernels.state == "failed" and not fastkernels.ACTIVE, (
        "a %s inside _jitkernels.warm left state=%r ACTIVE=%r: any loader "
        "failure must land in fastkernels.fail (state 'failed', ACTIVE False)"
        % (exc.__name__, fastkernels.state, fastkernels.ACTIVE))
    assert fastkernels._done.is_set()


@compiled
def test_the_compiled_loop_never_runs_on_stale_inputs(monkeypatch):
    """The per-body inputs of run_substeps (event ids, immunity, victims,
    attractors, their kinds) describe the world as it was when they were
    derived.  A collision, a tidal break or an ablation changes membership,
    kind or temperature, so every call after one must see inputs re-derived
    from the world as it is now."""
    real = fastkernels._kernels["run_substeps"]
    sim = Simulation(world=scenarios.black_hole())
    names = ("eid", "ncu", "tough", "vic", "star_victim", "att", "hole_attr")
    stale, calls_after_an_event = [], [0]
    events_before_this_frame = [0]

    def checked(*args):
        # Recorded, not asserted: fastkernels.call swallows a kernel's
        # exception and quietly switches to the numpy path.
        fresh = sim._fast_args()
        for name, passed, now in zip(names, args[15:22], fresh[:7]):
            if not np.array_equal(passed, now):
                stale.append((name, passed, now))
        if events_before_this_frame[0] + sim.events > 0:
            calls_after_an_event[0] += 1
        return real(*args)

    monkeypatch.setitem(fastkernels._kernels, "run_substeps", checked)
    monkeypatch.setattr(fastkernels, "ACTIVE", True)
    monkeypatch.setattr(fastkernels, "state", "ready")
    for _ in range(50):
        sim.advance(0.5, budget_s=math.inf)
        events_before_this_frame[0] += sim.events
    assert not stale, (
        "run_substeps got a stale %r (passed %s, world now %s): after any "
        "collision/destruction, or any exit from the compiled loop, "
        "Simulation.advance must re-derive the loop's inputs (set fast = None "
        "so _fast_args runs again) or the kernel judges tides and hits with "
        "the wrong bodies" % stale[0])
    assert fastkernels.ACTIVE and calls_after_an_event[0] > 0, \
        "no compiled call followed an event, so this check proved nothing"



def _record_kernel_calls(monkeypatch):
    """Wrap ``fastkernels.call``; returns the set of (file, line, kernel)
    call sites reached from now on."""
    reached = set()
    real = fastkernels.call

    def recording(name, *args):
        caller = sys._getframe(1)
        path = Path(caller.f_code.co_filename).resolve().relative_to(ROOT)
        reached.add((path.as_posix(), caller.f_lineno, name))
        return real(name, *args)

    monkeypatch.setattr(fastkernels, "call", recording)
    return reached


def _kernel_call_sites():
    """Every ``fastkernels.call("<kernel>", ...)`` in src/, as (file, line, kernel)."""
    import ast
    sites = set()
    for path in sorted((ROOT / "src").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "call"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "fastkernels"):
                assert node.args and isinstance(node.args[0], ast.Constant), (
                    f"{path.relative_to(ROOT)}:{node.lineno}: fastkernels.call needs the "
                    "kernel name as a string literal so tests can find every call site")
                sites.add((path.relative_to(ROOT).as_posix(), node.lineno, node.args[0].value))
    return sites


def test_no_test_passes_by_returning_early_on_the_kernel_state():
    """A test that returns when numba is absent or the compiled path is off
    reports PASS having checked nothing; it must skip, and decide that before
    doing the work."""
    import ast
    offenders = []
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for func in ast.walk(tree):
            if not (isinstance(func, ast.FunctionDef) and func.name.startswith("test_")):
                continue
            for node in ast.walk(func):
                if not isinstance(node, ast.If):
                    continue
                cond = ast.unparse(node.test)
                if ("numba" in cond or "fastkernels.ACTIVE" in cond
                        or "fastkernels.state" in cond) and any(
                            isinstance(n, ast.Return) for n in ast.walk(node)):
                    offenders.append(f"{path.name}:{node.lineno} {func.name}")
    assert not offenders, (
        f"{offenders}: a test returns early on the kernel state, so it reports PASS "
        "without checking anything when numba is missing or disabled; use "
        "pytest.skip(reason) (or the `compiled` mark), decided before the work, so the "
        "run says it was skipped")
