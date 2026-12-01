"""Any sequence of operations leaves a sound world.

A seeded Hypothesis state machine applies random operations to a running
world -- add a body, every edit setter, collapse, throw (through the real
Throw tool's key and mouse events), collisions resolved by the real
resolver, tides and ablation near an attractor, the thermal pass, simulated
time, delete, and a save -> load round trip -- and runs
``invariants.check_world`` after every one.  Kind, temperature and
``contact_radius`` have one owner, ``kinds.assign``; this is what keeps a
new path from forgetting one of the three.

Below it, one example per defect the harness was built to catch, so each has
a name of its own in the suite.
"""

import json
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest
from hypothesis import HealthCheck, event, settings
from hypothesis import strategies as st
from hypothesis.stateful import (Bundle, RuleBasedStateMachine, initialize,
                                 invariant, precondition, rule)

from src import (collisions, destruction, edits, materials, save, scenarios,
                 thermal, units)
from src.body import KIND_BLACK_HOLE, KIND_CRAFT, KIND_PLANET, KIND_STAR
from src.integrator import Integrator
from src.invariants import check_world
from src.world import World

SUBSTANCES = list(materials.MATERIALS)
#: Room kept free so a shattering always has space for its fragments.
HEADROOM = 2 * collisions.MAX_FRAGMENTS + 2


def _log_uniform(lo, hi):
    return st.floats(math.log10(lo), math.log10(hi)).map(lambda x: 10.0 ** x)


#: Impact speed in mutual escape speeds, and offset in contact radii.
SPEEDS = _log_uniform(1e-3, 300.0)
OFFSETS = st.floats(0.0, 0.99)


def _app_state(world):
    from src.app.state import AppState
    from src.app.tools import LaunchTool
    from src.render.camera import Camera
    from src.render.draw import ViewSettings
    from src.sim import Simulation
    state = AppState(Simulation(world), Camera(1000, 700), ViewSettings())
    state.set_tool(LaunchTool)
    return state


class WorldOps(RuleBasedStateMachine):
    """The world under test is ``self.state.sim.world``; indices are taken
    modulo ``n`` inside each rule and never held across one.  Bodies the run
    adds go into the ``added`` bundle by *id*, resolved with ``index_of``."""

    added = Bundle("added")
    dwarfs = Bundle("dwarfs")

    @initialize(scenario=st.sampled_from(sorted(scenarios.REGISTRY)))
    def start(self, scenario):
        pygame.init()
        self.state = _app_state(scenarios.REGISTRY[scenario]())

    @property
    def world(self):
        return self.state.sim.world

    @property
    def sim(self):
        return self.state.sim

    def _pick(self, k, allowed=None):
        """Newest first: Hypothesis favours small ``k``, and the bodies the
        run itself made are the interesting ones."""
        world = self.world
        rows = [i for i in range(world.n)
                if allowed is None or world.bodies[i].kind in allowed]
        return rows[-1 - k % len(rows)] if rows else None

    def _has_room(self):
        return self.world.n < self.world.capacity - HEADROOM

    # --- making bodies ---------------------------------------------------------

    @precondition(lambda self: self._has_room())
    @rule(target=added, mass=_log_uniform(1e-12, 0.079) | st.floats(0.02, 0.079),
          material=st.sampled_from(SUBSTANCES),
          debris=st.booleans(), r_au=_log_uniform(0.05, 40.0),
          angle=st.floats(0.0, 2 * math.pi))
    def add_body(self, mass, material, debris, r_au, angle):
        """What a scenario does: a sub-stellar body, at the background
        temperature, somewhere in the system."""
        pos = r_au * np.array([math.cos(angle), math.sin(angle)])
        body = self.world.add("Added", material, mass,
                              units.radius_from_mass_density(mass, material.density),
                              pos, np.zeros(2), kind="debris" if debris else KIND_PLANET)
        self.sim.refresh()
        return body.id

    @precondition(lambda self: self._has_room())
    @rule(target=dwarfs, mass=st.floats(0.07, 0.0799), r_au=_log_uniform(0.05, 40.0),
          angle=st.floats(0.0, 2 * math.pi))
    def add_brown_dwarf(self, mass, r_au, angle):
        """Just short of a star: a little more and it ignites."""
        hydrogen = materials.get("hydrogen")
        pos = r_au * np.array([math.cos(angle), math.sin(angle)])
        body = self.world.add("Brown dwarf", hydrogen, mass,
                              units.radius_from_mass_density(mass, hydrogen.density),
                              pos, np.zeros(2), temperature=300.0)
        self.sim.refresh()
        return body.id

    @precondition(lambda self: self._has_room())
    @rule(preset=st.integers(0, 5), x=st.integers(50, 950), y=st.integers(50, 650),
          dx=st.integers(-200, 200), dy=st.integers(-200, 200))
    def throw(self, preset, x, y, dx, dy):
        """The Throw tool, driven the way a player drives it."""
        from src.render.widgets import Control
        tool = self.state.tool
        tool.perform(Control("throw.preset", payload=preset), self.state)
        tool.on_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x, y), button=1),
                      self.state)
        tool.on_event(pygame.event.Event(pygame.MOUSEMOTION, pos=(x + dx, y + dy),
                                         rel=(dx, dy), buttons=(1, 0, 0)), self.state)
        n = self.world.n
        tool.on_event(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(x + dx, y + dy),
                                         button=1), self.state)
        if self.world.n > n:
            event("throw: " + self.world.bodies[-1].kind)

    @precondition(lambda self: self.world.n > 2)
    @rule(k=st.integers(0, 10 ** 6))
    def delete(self, k):
        self.world.remove(self._pick(k))
        self.sim.refresh()

    # --- the Edit tool's setters -----------------------------------------------

    def _editable(self, k, field):
        """A body whose Edit panel offers ``field``, as the panel offers it."""
        rows = [i for i in range(self.world.n)
                if field in edits.edit_fields(self.world.bodies[i])]
        return rows[-1 - k % len(rows)] if rows else None

    @rule(k=st.integers(0, 10 ** 6), factor=_log_uniform(1e-3, 1e4))
    def set_mass(self, k, factor):
        i = self._editable(k, "mass")
        if i is not None:
            edits.set_mass(self.world, i, float(self.world.mass[i]) * factor)
            self.sim.refresh()

    @rule(k=st.integers(0, 10 ** 6),
          gcm3=st.floats(materials.MIN_DENSITY_GCM3, materials.MAX_DENSITY_GCM3))
    def set_density(self, k, gcm3):
        i = self._editable(k, "density")
        if i is not None:
            edits.set_density(self.world, i, units.from_gcm3(gcm3))
            self.sim.refresh()

    @rule(k=st.integers(0, 10 ** 6), material=st.sampled_from(SUBSTANCES))
    def set_material(self, k, material):
        i = self._editable(k, "material")
        if i is not None:
            edits.set_material(self.world, i, material)
            self.sim.refresh()

    @rule(k=st.integers(0, 10 ** 6), step=st.sampled_from([-1, 1]))
    def cycle_material(self, k, step):
        i = self._editable(k, "material")
        if i is not None:
            edits.cycle_material(self.world, i, step)
            self.sim.refresh()

    @rule(k=st.integers(0, 10 ** 6), kelvin=_log_uniform(1.0, 2e5))
    def set_temperature(self, k, kelvin):
        # Not filtered: set_temperature itself refuses stars and holes.
        edits.set_temperature(self.world, self._pick(k), kelvin)

    @rule(k=st.integers(0, 10 ** 6), spin=st.floats(-1.0, 2.0), disk=st.floats(-1.0, 2.0))
    def spin_and_disk(self, k, spin, disk):
        i = self._editable(k, "spin")
        if i is not None:
            edits.set_spin(self.world, i, spin)
            edits.set_disk(self.world, i, disk)

    @rule(k=st.integers(0, 10 ** 6), field=st.sampled_from(edits.PLANET_EDIT_FIELDS))
    def toggle_lock(self, k, field):
        edits.toggle_lock(self.world.bodies[self._pick(k)], field)

    @precondition(lambda self: any(b.kind == KIND_STAR for b in self.world.bodies))
    @rule(k=st.integers(0, 10 ** 6))
    def collapse(self, k):
        """Offered on a star only, as the Edit tool offers it."""
        edits.collapse(self.world, self._pick(k, {KIND_STAR}))
        self.sim.refresh()

    # --- physics ---------------------------------------------------------------

    @precondition(lambda self: self.world.n >= 2 and self._has_room())
    @rule(a=st.integers(0, 10 ** 6), b=st.integers(0, 10 ** 6),
          speed=SPEEDS, offset=OFFSETS, angle=st.floats(0.0, 2 * math.pi))
    def collide(self, a, b, speed, offset, angle):
        """Fire body b into body a within one step and let the real resolver
        decide: accretion (with or without ejecta), graze or shattering.
        ``speed`` is in units of the pair's mutual escape speed."""
        i, j = self._pick(a), self._pick(b)
        if i == j:
            j = self._pick(b + 1)           # (0, 0) is the two newest bodies
        self._fire(i, j, speed, offset, angle)

    @precondition(lambda self: self._has_room())
    @rule(a=dwarfs, b=added, speed=SPEEDS, offset=OFFSETS,
          angle=st.floats(0.0, 2 * math.pi))
    def collide_added(self, a, b, speed, offset, angle):
        """The same, between a brown dwarf and a body this run added."""
        i, j = self.world.index_of(a), self.world.index_of(b)
        if i is not None and j is not None and i != j:
            self._fire(i, j, speed, offset, angle)

    @precondition(lambda self: self._has_room())
    @rule(a=dwarfs, mass=_log_uniform(1e-4, 0.03), material=st.sampled_from(SUBSTANCES),
          speed=SPEEDS, offset=st.floats(0.0, 0.3), angle=st.floats(0.0, 2 * math.pi))
    def feed_dwarf(self, a, mass, material, speed, offset, angle):
        """Drop a fresh body near head-on into a brown dwarf: a merger that
        tips it over the line ignites a star, the case nothing else reaches
        (``collide`` covers grazes)."""
        i = self.world.index_of(a)
        if i is None:
            return
        body = self.world.add("Feed", material, mass,
                              units.radius_from_mass_density(mass, material.density),
                              self.world.pos[i] + 1.0, np.zeros(2))
        self._fire(i, self.world.index_of(body.id), speed, offset, angle)

    def _fire(self, i, j, speed, offset, angle):
        world = self.world
        reach = float(world.radius[i] + world.radius[j])
        direction = np.array([math.cos(angle), math.sin(angle)])
        across = np.array([-direction[1], direction[0]])
        v_esc = units.escape_velocity(float(world.mass[i] + world.mass[j]), reach)
        prev = world.pos.copy()
        prev[j] = world.pos[i] + direction * 3.0 * reach + across * offset * reach
        world.pos[j] = world.pos[i] - direction * reach + across * offset * reach
        world.vel[j] = world.vel[i] - direction * speed * v_esc
        self.sim.refresh()
        before = {b.id: b.kind for b in world.bodies}
        _, impact = self.sim.resolver.resolve(world, self.sim.integrator, prev)
        if impact is not None:
            event("collide: " + impact.outcome)
        for body in world.bodies:
            if before.get(body.id, body.kind) != body.kind:
                event("collide: %s became %s" % (before[body.id], body.kind))

    @precondition(lambda self: any(b.kind in (KIND_STAR, KIND_BLACK_HOLE)
                                   for b in self.world.bodies) and self._has_room())
    @rule(a=st.integers(0, 10 ** 6), v=st.integers(0, 10 ** 6),
          distance=_log_uniform(1.05, 50.0), angle=st.floats(0.0, 2 * math.pi))
    def tide(self, a, v, distance, angle):
        """Drop a body just outside an attractor and let destruction.apply
        tear it apart or boil it, if it will."""
        world = self.world
        k = self._pick(a, {KIND_STAR, KIND_BLACK_HOLE})
        i = self._pick(v)
        if i == k:
            return
        reach = float(world.radius[k] + world.radius[i])
        if world.bodies[k].kind == KIND_BLACK_HOLE:
            reach = max(reach, float(world.radius[i]) * 10.0)
        direction = np.array([math.cos(angle), math.sin(angle)])
        world.pos[i] = world.pos[k] + direction * distance * reach
        world.vel[i] = world.vel[k]
        world.bodies[i].no_collide_until = -1.0
        self.sim.refresh()
        count, what = destruction.apply(world, self.sim.resolver, 0.05)
        if what is not None:
            event("tide: " + what.outcome)
        self.sim.refresh()

    @rule(days=_log_uniform(1e-4, 30.0))
    def thermal_pass(self, days):
        thermal.advance(self.world, days)

    @rule(days=_log_uniform(1e-3, 0.5))
    def advance(self, days):
        """Real simulated time, unbudgeted so the run is deterministic."""
        self.sim.advance(days, budget_s=math.inf)

    @rule()
    def save_and_load(self):
        sess = save.Session(
            scenario="solar_system", time_index=0, paused=False, show_trails=True,
            real_size=False, show_labels=True, explain_enabled=True,
            show_body_list=False, selected_id=None, centre=(0.0, 0.0),
            follow_id=None, au_across=10.0)
        data = json.loads(json.dumps(save.to_data(self.world, sess, "ops", "ops")))
        save.from_data(data, self.world)
        self.sim.refresh()

    @invariant()
    def sound(self):
        if hasattr(self, "state"):
            check_world(self.world)

    def teardown(self):
        pygame.quit()


WorldOps.TestCase.settings = settings(
    derandomize=True, max_examples=100, stateful_step_count=25, deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
test_any_sequence_of_operations_leaves_a_sound_world = WorldOps.TestCase


# --- the defects, one by one -------------------------------------------------------

def _rock(world, mass, x, kind=KIND_PLANET, temperature=300.0, material="rock"):
    m = materials.get(material)
    return world.add("Body", m, mass, units.radius_from_mass_density(mass, m.density),
                     np.array([x, 0.0]), np.zeros(2), kind=kind,
                     temperature=temperature)


def _merge_at_rest(world):
    """Bring body 1 head-on into body 0 from contact, at rest, and resolve
    it: a pair falling together, which arrives at escape speed and merges."""
    reach = float(world.radius[0] + world.radius[1])
    prev = world.pos.copy()
    prev[1] = world.pos[0] + np.array([reach, 0.0])
    world.pos[1] = world.pos[0] + np.array([reach * 1e-3, 0.0])
    integrator = Integrator(world.capacity)
    integrator.refresh(world)
    _, event = collisions.CollisionResolver(seed=1).resolve(world, integrator, prev)
    assert event.outcome == collisions.ACCRETE


def test_a_merge_that_ignites_a_star_pins_its_temperature():
    """The review's number: 0.09 M_sun is 5772 * sqrt(0.09) = 1731.6 K.  Two
    brown dwarfs at 300 K, both under the line, merge into a star with no
    ejecta; it used to keep the impact's 44,227 K."""
    world = World(32)
    _rock(world, 0.0799, 0.0, material="hydrogen")
    _rock(world, 0.0101, 1.0, material="hydrogen")
    assert [b.kind for b in world.bodies] == [KIND_PLANET, KIND_PLANET]
    _merge_at_rest(world)
    assert world.n == 1 and world.bodies[0].kind == KIND_STAR
    assert world.temperature[0] == pytest.approx(1731.6, abs=0.05)
    check_world(world)


def test_a_violent_merge_that_ignites_a_star_pins_its_temperature():
    """The same, between equals: the impact heat (and its ejecta) used to
    leave the new star at the 100,000 K clamp."""
    world = World(32)
    _rock(world, 0.045, 0.0, material="hydrogen")
    _rock(world, 0.045, 1.0, material="hydrogen")
    _merge_at_rest(world)
    star = int(np.argmax(world.masses))         # the survivor; the rest is ejecta
    assert world.bodies[star].kind == KIND_STAR
    assert world.temperature[star] == units.star_temperature(world.mass[star])
    check_world(world)


def test_a_merge_that_collapses_a_star_pins_the_hawking_temperature():
    world = World(32)
    _rock(world, 100.0, 0.0, kind=KIND_STAR, material="hydrogen")
    _rock(world, 60.0, 5.0, kind=KIND_STAR, material="hydrogen")
    _merge_at_rest(world)
    assert world.n == 1                          # a horizon excavates no crater
    hole = world.bodies[0]
    assert hole.kind == KIND_BLACK_HOLE
    assert world.temperature[0] == units.hawking_temperature_k(160.0)
    assert world.radius[0] == units.schwarzschild_radius(160.0)
    check_world(world)


@pytest.mark.parametrize("setter, value", [
    (edits.set_mass, 8.0 * units.EARTH_MASS),
    (edits.set_density, units.from_gcm3(0.3)),
    (edits.set_material, materials.get("ice")),
])
def test_an_edit_that_grows_a_body_keeps_contact_radius_above_radius(setter, value):
    world = World(8)
    _rock(world, units.EARTH_MASS, 0.0)
    setter(world, 0, value)
    assert world.radius[0] > units.EARTH_RADIUS * 1.01
    assert world.contact_radius[0] >= world.radius[0]


@pytest.mark.parametrize("preset, kind", [(4, KIND_STAR), (5, KIND_BLACK_HOLE)])
def test_a_thrown_star_or_hole_starts_at_its_own_temperature(preset, kind):
    pygame.init()
    try:
        state = _app_state(scenarios.solar_system())
        from src.render.widgets import Control
        tool = state.tool
        tool.perform(Control("throw.preset", payload=preset), state)
        for press in (pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(100, 100), button=1),
                      pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(140, 90), button=1)):
            tool.on_event(press, state)
        world = state.sim.world
        i = world.n - 1
        assert world.bodies[i].kind == kind
        assert world.temperature[i] == thermal.pinned_temperature(world, i)
        assert world.temperature[i] != units.CMB_TEMPERATURE_K
    finally:
        pygame.quit()


def test_a_graze_that_tips_a_body_over_the_line_ignites_it():
    """A graze moves mass between the pair; kind must follow it there too."""
    world = World(8)
    gas = materials.get("hydrogen")
    world.add("A", gas, 0.079, units.radius_from_mass_density(0.079, gas.density),
              np.zeros(2), np.zeros(2), temperature=300.0)
    world.add("B", gas, 0.03, units.radius_from_mass_density(0.03, gas.density),
              np.array([1.0, 0.0]), np.zeros(2), temperature=300.0)
    reach = float(world.radius[0] + world.radius[1])
    c = collisions.Collision(0, 1, 0.5, 0.0, v_impact=1e-3, b=0.99)
    world.pos[1] = np.array([reach * 0.99, 0.0])
    collisions.CollisionResolver(seed=1).graze(world, c)
    assert world.mass[0] >= units.STAR_MASS_THRESHOLD
    check_world(world)


def test_ablation_resets_contact_radius_with_the_radius():
    world = World(8)
    world.add("Sun", materials.get("hydrogen"), 1.0, units.SUN_RADIUS, np.zeros(2),
              np.zeros(2), kind=KIND_STAR)
    comet = _rock(world, 1e-10, 0.02, material="ice", temperature=5000.0)
    i = world.index_of(comet.id)
    world.contact_radius[i] = world.radius[i] * 50.0     # as the frame refresh does
    destruction.apply(world, collisions.CollisionResolver(1), 0.01)
    assert world.contact_radius[i] == world.radius[i]
    check_world(world)


def test_a_craft_is_one_way_through_every_path():
    world = World(8)
    craft = world.add("Shuttle", materials.SPACECRAFT, units.EARTH_MASS * 1e-18,
                      units.CRAFT_RADIUS, np.zeros(2), np.zeros(2), kind=KIND_CRAFT,
                      temperature=250.0)
    edits.set_mass(world, 0, 1.0)            # no amount of mass ignites a shuttle
    edits.collapse(world, 0)                 # nor collapses one
    assert craft.kind == KIND_CRAFT
    assert world.temperature[0] == 250.0
    check_world(world)
