"""The simulation driver: one object that owns the world, the integrator and
collision resolution, and advances all three under a wall-clock budget.

**The budget is not optional.**  At ten years per second the integrator needs
thousands of substeps per frame.  Without a cap the window stops responding and
the child reads it as a crash; with one the simulation quietly degrades to slow
motion and the HUD reports the shortfall.

Imports numpy and nothing from pygame -- ``tests/test_layering.py`` asserts it.
"""

import math
import time

import numpy as np

from . import destruction, fastkernels, maneuver, orbits, scenarios, thermal, units
from .body import KIND_BLACK_HOLE, KIND_STAR
from .collisions import CollisionResolver
from .integrator import DT_BASE, ETA, MAX_K, SOFTENING, Integrator

#: Milliseconds of a 60fps frame we are willing to spend on physics.
DEFAULT_BUDGET_S = 0.012


class Simulation:
    def __init__(self, world=None, seed=1234):
        # Load the compiled kernels in the background; the numpy path runs
        # until they are warm (fastkernels' docstring).
        fastkernels.start()
        self.world = world if world is not None else scenarios.solar_system()
        self.integrator = Integrator(self.world.capacity)
        self.integrator.refresh(self.world)
        thermal.settle(self.world)
        self.resolver = CollisionResolver(seed)
        self._prev = np.zeros_like(self.world.pos)
        self.paused = False
        self.last_ratio = 1.0
        self.events = 0
        #: ImpactEvent records from the frame just advanced, for the effects
        #: layer to draw.  Cleared at the top of every advance() call.
        self.impacts = []
        self._seed = seed
        self._chunk = 1
        #: The soonest maneuver node anywhere in the world, cached so the
        #: substep loop below is one float comparison rather than a scan.
        #: Kept current by refresh(), reset(), and every burn that fires.
        self._next_burn_time = maneuver.next_burn_time(self.world)

    # --- lifecycle --------------------------------------------------------------

    def reset(self, scenario="solar_system", **kwargs):
        scenarios.REGISTRY[scenario](world=self.world, **kwargs)
        self.integrator = Integrator(self.world.capacity)
        self.integrator.refresh(self.world)
        thermal.settle(self.world)
        self.resolver = CollisionResolver(self._seed)
        self.last_ratio = 1.0
        self.events = 0
        self.impacts = []
        self._next_burn_time = maneuver.next_burn_time(self.world)

    def refresh(self):
        """Recompute cached accelerations.  Call after any edit to mass or membership.

        Also re-reads the soonest maneuver node: adding a craft, removing one,
        or re-planning a burn is exactly the kind of edit that invalidates the
        cached time, and every one of those already calls through here.
        """
        self.integrator.refresh(self.world)
        self._next_burn_time = maneuver.next_burn_time(self.world)

    # --- stepping ---------------------------------------------------------------

    def advance(self, days, budget_s=DEFAULT_BUDGET_S):
        """Advance up to ``days``, stopping early if the wall-clock budget runs out.

        Returns the days actually simulated and records ``last_ratio`` so the HUD
        can tell the child the sim is running behind.
        """
        self.events = 0
        self.impacts = []
        if self.paused or days <= 0.0:
            self.last_ratio = 0.0 if self.paused else 1.0
            return 0.0

        started = time.perf_counter()
        # The most recent clock reading.  A chunk of compiled substeps starts
        # from it rather than from a fresh read, so the clock is read once to
        # start and once after each piece of work, and no work ever begins
        # after a reading that already showed the budget spent.
        last_read = started
        done = 0.0
        world = self.world
        fast = None
        # Carried between calls, so the first chunk of a frame is sized from
        # the last measured substep cost instead of a guess.
        chunk = self._chunk
        t2 = -1.0
        while done < days:
            if fast is None:
                fast = self._fast_args()
            if fast is not False:
                t0 = last_read
                n = world.n
                # The kernel steps the arrays in place; should it raise part
                # way (fastkernels then switches itself off for good), put
                # them back so the numpy path retakes the same substeps.
                saved = (world.pos[:n].copy(), world.vel[:n].copy(),
                         world.acc[:n].copy())
                # Every scalar is cast: an int where warm-up compiled a float
                # would compile a second signature, on this thread.
                result = fastkernels.call(
                    "run_substeps",
                    world.pos, world.vel, world.acc, world.mass, world.radius,
                    world.contact_radius, int(n), float(world.time),
                    int(self.integrator.k), float(done), float(days),
                    float(self._next_burn_time), int(chunk), self._prev,
                    float(t2), *fast)
                if result is None:
                    world.pos[:n], world.vel[:n], world.acc[:n] = saved
                    fast = False
                    continue
                steps, now, k, done, code, dt, t2 = result
                world.time = now
                self.integrator.k = k
                self.integrator.dt = DT_BASE / 2 ** k
                if code == fastkernels.EXIT_DONE:
                    # Size the next chunk to at most 2 ms of work and never past the
                    # budget left, so the overrun stays under one substep as before.
                    t1 = last_read = time.perf_counter()
                    left = budget_s - (t1 - started)
                    if left <= 0.0:
                        break
                    per = (t1 - t0) / max(steps, 1)
                    chunk = max(1, min(4096, int(min(2e-3, left) / max(per, 1e-7))))
                    self._chunk = max(1, min(4096, int(2e-3 / max(per, 1e-7))))
                    continue
                # The step just taken needs Python to finish it: fall through
                # to exactly the tail the per-substep loop runs.
            else:
                self.integrator.choose_k(world)
                dt = min(self.integrator.dt, days - done)
                self._prev[:world.n] = world.pos[:world.n]
                self.integrator.step(world, dt)
            came_from_fast = fast is not False
            t2 = -1.0
            # Per substep, never per frame.  At one year a second a frame
            # is six days of simulated time, and a node checked only at
            # frame boundaries would fire up to six days late -- millions
            # of kilometres of miss at transfer speeds.  The cost is one
            # float comparison; the scan happens only when one is due.
            if world.time >= self._next_burn_time:
                if maneuver.execute_due(world):
                    self.integrator.refresh(world)
                self._next_burn_time = maneuver.next_burn_time(world)
            count, event = self.resolver.resolve(world, self.integrator, self._prev)
            self.events += count
            if event is not None:
                self.impacts.append(event)
            # Refreshes the integrator itself after any change of mass, as
            # resolve() does: ablation changes mass without destroying
            # anything, so d_count alone cannot say when one is due.
            d_count, d_event = destruction.apply(world, self.resolver, dt,
                                                 self.integrator)
            if d_count:
                self.events += d_count
            if d_event is not None:
                self.impacts.append(d_event)
            # Membership, mass, kind or temperature may have changed; re-derive
            # the compiled loop's inputs before it runs again.  A body still
            # ablating keeps the Python path without re-deriving every substep.
            if came_from_fast or count or d_count:
                fast = None
            done += dt
            last_read = time.perf_counter()
            if last_read - started >= budget_s:
                break

        # Once a frame, over what was actually simulated -- never per substep.
        # The same call update_trails makes, and for the same reason: at ten
        # years a second the integrator takes thousands of substeps per frame,
        # and an O(n^2) thermal pass at 200 bodies would eat the wall-clock
        # budget many times over.  Temperature is slow-varying and feeds back
        # into nothing the integrator reads, so a frame is the right grain.
        thermal.advance(world, done)

        self.last_ratio = done / days
        return done

    def _fast_args(self):
        """Inputs for fastkernels.run_substeps, or False when a substep needs
        the Python path: no numba, fewer than two bodies, or a body hot enough
        to ablate (ablation changes mass every substep)."""
        world = self.world
        n = world.n
        if not fastkernels.ACTIVE or n < 2:
            return False
        bodies = world.bodies[:n]
        kinds = [b.kind for b in bodies]
        for i in range(n):
            if kinds[i] in (KIND_STAR, KIND_BLACK_HOLE):
                continue
            if world.temperature[i] > bodies[i].material.vapour_temperature_k:
                return False
        vic = [i for i in range(n) if kinds[i] != KIND_BLACK_HOLE]
        att = [i for i in range(n) if kinds[i] in (KIND_STAR, KIND_BLACK_HOLE)]
        eid = np.array([b.event_id for b in bodies], dtype=np.int64)
        ncu = np.array([b.no_collide_until for b in bodies], dtype=np.float64)
        tough = np.array([bodies[i].material.toughness for i in vic], dtype=np.float64)
        return (eid, ncu, tough, np.array(vic, dtype=np.int64),
                np.array([kinds[i] == KIND_STAR for i in vic], dtype=np.bool_),
                np.array(att, dtype=np.int64),
                np.array([kinds[i] == KIND_BLACK_HOLE for i in att], dtype=np.bool_),
                SOFTENING * SOFTENING, units.G, DT_BASE, MAX_K, ETA,
                units.AU_M, units.QD_STRENGTH_SI, units.QD_STRENGTH_EXP,
                units.AUD2_TO_MS2)

    # --- trails -----------------------------------------------------------------

    def update_trails(self):
        """Sample every body's trail once per frame, never per substep."""
        world = self.world
        n = world.n
        if n == 0:
            return
        attractors = orbits.dominant_attractors(world)
        idx = np.array([i if k is None else k for i, k in enumerate(attractors)])
        rel = world.pos[:n] - world.pos[idx]
        angles = np.arctan2(rel[:, 1], rel[:, 0]).tolist()
        bodies = world.bodies
        pos = world.pos
        for i in range(n):
            bodies[i].trail.maybe_append(
                pos[i], None if attractors[i] is None else angles[i])
