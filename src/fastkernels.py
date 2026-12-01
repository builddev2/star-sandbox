"""The switch between the compiled physics kernels and their numpy twins.

The compiled kernels (``_jitkernels``, numba) make a substep 30-80x cheaper,
but they cost something the numpy code does not: importing numba (~0.2 s)
and, the first time ever, compiling them (several seconds).  Paying either on
the main thread would freeze the first frames, so neither is paid there:

* Importing this module, or any of the physics, never imports numba.
* ``start()`` (called by every ``Simulation``) begins a daemon thread that
  imports ``_jitkernels`` and calls each kernel once on a tiny world, which
  compiles it or loads it from numba's on-disk cache.  Until that finishes
  ``ACTIVE`` is False and every caller takes its numpy path -- the physics
  ``main`` always had, so the first seconds run exactly as fast as before.
* That thread still holds the GIL while it imports numba (~0.25 s) and loads
  the cache (~0.1 s), time the frame loop would lose.  So it waits for
  ``go()``, which the app calls once its first frame is on screen (or
  ``GO_TIMEOUT_S`` for a headless caller), and on a cold cache -- the first
  run ever, when compiling takes several seconds -- it compiles in a child
  process first (``_precompile``), on another core and outside this
  process's GIL, so all this process does is load the cache the child wrote.
* When every kernel is warm the thread installs them and sets ``ACTIVE``
  last.  Callers read ``ACTIVE`` once per call (``call``), so the switch
  lands between two kernel calls -- for the substep loop, between substeps.

Both paths compute the same quantities with the same comparisons in the same
order; they differ only in the last bit of floating-point sums, so the
switch moment does not change what a scenario does (``tests/test_fastkernels.py``
and ``tests/test_black_hole_reference.py`` run both paths to the same events).

``warm_up()`` does the same synchronously; the test suite calls it so no test
depends on when the thread finishes.

numba missing, failing to import, failing to compile, or a kernel raising at
run time: the failure is logged once, ``ACTIVE`` stays (or becomes) False for
the rest of the process, and the numpy path carries on.  ``STARSANDBOX_NO_NUMBA=1``
forces the numpy path without importing numba at all.

Thread safety: the warm-up thread touches only its own tiny arrays and,
at the very end, this module's globals -- the kernels first, then ``ACTIVE``.
The main thread never calls a kernel before it sees ``ACTIVE``, so it never
compiles anything and never shares an array with the thread.  Under the GIL
each assignment is atomic and seen in order.
"""

import logging
import os
import sys
import threading
import time

log = logging.getLogger(__name__)

#: Exit codes of ``run_substeps`` (the same values as ``_jitkernels``).
#: EXIT_DONE: reached ``days`` or ``max_steps``.  The others mean the last
#: step taken needs Python to finish it -- a burn is due, a non-immune pair
#: touched, or a tide reached its victim's strength.
EXIT_DONE = 0
EXIT_BURN = 1
EXIT_HIT = 2
EXIT_TIDE = 3

#: True once the compiled kernels are loaded and warm; read at call boundaries.
ACTIVE = False
#: "idle", "loading", "ready", "failed" or "disabled".
state = "disabled" if os.environ.get("STARSANDBOX_NO_NUMBA", "") not in ("", "0") else "idle"
#: Seconds the last load took (import + compile or cache load), for the curious.
load_seconds = None

#: How long the warm-up thread waits for ``go()`` before loading anyway.
GO_TIMEOUT_S = 1.0

_kernels = {}
_lock = threading.Lock()
_done = threading.Event()
_go = threading.Event()
#: Set once the process is exiting: the loader starts no new work.
_stop = threading.Event()
_thread = None
#: Longest the interpreter's exit waits for the loader to finish its current
#: step (``_at_exit``).
SHUTDOWN_JOIN_S = 0.5
if state == "disabled":
    _done.set()


def fail(exc):
    """Drop to the numpy path for the rest of the process, logging once."""
    global ACTIVE, state
    ACTIVE = False
    if state != "failed":
        state = "failed"
        log.warning("compiled physics kernels unavailable, using numpy: %r", exc)
    _done.set()


def _cache_is_warm():
    """Whether numba's cache beside the kernels already holds the substep
    loop (the last kernel ``warm`` compiles).  A stale or relocated cache
    reads as warm; numba then compiles in-process, which is still correct."""
    from pathlib import Path
    return any(Path(__file__).with_name("__pycache__").glob(
        "_jitkernels.run_substeps-*.nbi"))


def _precompile():
    """Fill numba's on-disk cache from a child process.  Any failure is
    ignored: the in-process load that follows compiles, or fails and logs.
    (Imports here, not at the top: the physics' import time stays main's.)"""
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    try:
        child = subprocess.Popen(
            [sys.executable, "-c", f"from {__package__} import _jitkernels; _jitkernels.warm()"],
            cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
    except OSError:
        return
    deadline = time.monotonic() + 600.0
    # Polled, not waited on, so an exiting app need not wait for it.  Left
    # running at exit, the child still finishes and writes the cache.
    while child.poll() is None and time.monotonic() < deadline:
        if _stop.wait(0.05):
            return


def _background():
    # Whatever happens, ``_done`` ends up set (``_load`` and ``fail`` both
    # set it), so ``warm_up`` never waits on a thread that died.
    try:
        if not _cache_is_warm():
            _precompile()
        _go.wait(GO_TIMEOUT_S)
        if not _stop.is_set():
            _load()
    except BaseException as exc:
        fail(exc)
    finally:
        _done.set()


def go():
    """Let the warm-up thread start its in-process work (the app calls this
    once its first frame is on screen)."""
    _go.set()


def _load():
    """Import, compile or load, and warm every kernel; then switch them on."""
    global ACTIVE, state, load_seconds
    t0 = time.perf_counter()
    try:
        from . import _jitkernels as jk
        if not jk.warm(should_stop=_stop.is_set):
            return                          # exiting: install nothing
        kernels = {name: getattr(jk, name) for name in jk.KERNELS}
    except BaseException as exc:            # ImportError, numba errors, anything
        fail(exc)
        return
    _kernels.update(kernels)
    load_seconds = time.perf_counter() - t0
    state = "ready"
    ACTIVE = True
    _done.set()


def shutdown(timeout=SHUTDOWN_JOIN_S):
    """Stop the loader starting new work and wait up to ``timeout`` for it
    to finish the step it is in.  True when no loader thread is running."""
    _stop.set()
    _go.set()
    thread = _thread
    if thread is None or not thread.is_alive():
        return True
    thread.join(timeout)
    return not thread.is_alive()


def _exit_status():
    """The status the interpreter was about to exit with, as far as an
    atexit hook can tell: 1 after an uncaught exception (130 for Ctrl-C),
    else 0.  An explicit ``sys.exit(n)`` is invisible here."""
    exc = getattr(sys, "last_exc", None) or getattr(sys, "last_value", None)
    if exc is None:
        return 0
    return 130 if isinstance(exc, KeyboardInterrupt) else 1


def _at_exit():
    """Interpreter exit with the loader still running.

    The loader is a daemon thread, and it spends most of a load inside numba
    and LLVM's native code with the GIL released.  Python freezes a daemon
    thread only when it comes back for the GIL, so a loader still compiling
    when the interpreter finalises (and the C runtime runs LLVM's static
    destructors) can crash the process at exit -- SIGSEGV, "Python quit
    unexpectedly" on macOS.  So: tell it to stop (it checks between kernels,
    and its waits for go() and for the precompile child wake at once), give it
    ``SHUTDOWN_JOIN_S`` to finish the step it is in, and if it is still inside
    one, skip finalisation entirely with ``os._exit`` after flushing stdio --
    nothing of value is lost, the app has already closed its window, and its
    saves are written whole or not at all.  Quit therefore never waits more
    than ``SHUTDOWN_JOIN_S``.
    """
    if shutdown(SHUTDOWN_JOIN_S):
        return
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    os._exit(_exit_status())


def start():
    """Begin loading the compiled kernels in the background (idempotent)."""
    global _thread, state
    with _lock:
        if state != "idle":
            return
        state = "loading"
        import atexit
        atexit.register(_at_exit)
        _thread = threading.Thread(target=_background, name="fastkernels-warm-up",
                                   daemon=True)
        _thread.start()


def warm_up(timeout=None):
    """Load the compiled kernels now, blocking; True if they are active."""
    global state
    with _lock:
        if state == "idle":
            state = "loading"
            run_here = True
        else:
            run_here = False
    if run_here:
        _load()
    else:
        _go.set()
        _done.wait(timeout)
    return ACTIVE


def call(name, *args):
    """The compiled kernel ``name`` applied to ``args``, or None when the
    compiled path is not active -- or has just failed, in which case it is
    logged and switched off for good.  None means: take the numpy path."""
    if not ACTIVE:
        return None
    try:
        return _kernels[name](*args)
    except Exception as exc:
        fail(exc)
        return None
