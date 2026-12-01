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

from . import destruction, maneuver, orbits, scenarios, thermal
from .collisions import CollisionResolver
from .integrator import Integrator

#: Milliseconds of a 60fps frame we are willing to spend on physics.
DEFAULT_BUDGET_S = 0.012


class Simulation:
    def __init__(self, world=None, seed=1234):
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
        done = 0.0
        world = self.world
        while done < days:
            self.integrator.choose_k(world)
            dt = min(self.integrator.dt, days - done)
            self._prev[:world.n] = world.pos[:world.n]
            self.integrator.step(world, dt)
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
            done += dt
            if time.perf_counter() - started >= budget_s:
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

    # --- trails -----------------------------------------------------------------

    def update_trails(self):
        """Sample every body's trail once per frame, never per substep."""
        world = self.world
        for i in range(world.n):
            attractor = orbits.dominant_attractor(world, i)
            if attractor is None:
                angle = None
            else:
                rel = world.pos[i] - world.pos[attractor]
                angle = math.atan2(float(rel[1]), float(rel[0]))
            world.bodies[i].trail.maybe_append(world.pos[i], angle)
