"""Kind stays consistent with mass, including after a gentle contact.

A pair released from rest at contact arrives at mutual escape speed
(``Collision.v_impact`` folds that in when the sampled relative speed is
zero). That meeting is a merger for every mass in this sandbox. It is not a
shattering, and a piece that does come out of a real shattering is not
"debris" once it is heavy enough to be a star.
"""

import math

import numpy as np
from hypothesis import example, given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from src import collisions, destruction, edits, materials, save, units
from src.body import KIND_BLACK_HOLE, KIND_CRAFT, KIND_DEBRIS, KIND_PLANET, KIND_STAR
from src.sim import Simulation
from src.world import World
from tests.invariants import check_world


def _solar_density():
    """Mean density of the Sun, so one solar mass has the Sun's radius."""
    return units.density_from_mass_radius(1.0, units.SUN_RADIUS)


def _head_on(mass, speed):
    """Two equal bodies, swept straight through each other at ``speed``.

    ``speed`` is the relative velocity in AU/day. Zero is a pair released
    from rest: the detector still records impact speed as the mutual escape
    speed, which is the arrival speed from rest at contact.
    """
    density = _solar_density()
    radius = units.radius_from_mass_density(mass, density)
    material = materials.get("hydrogen")
    kind = KIND_STAR if mass >= units.STAR_MASS_THRESHOLD else KIND_PLANET
    world = World()
    world.add("A", material, mass, radius, np.zeros(2), np.zeros(2),
              kind=kind, temperature=300.0)
    sep = 2.0 * radius
    world.add("B", material, mass, radius, np.array([sep, 0.0]),
              np.array([-speed, 0.0]), kind=kind, temperature=300.0)
    prev = world.pos.copy()
    world.pos[1] = np.array([-0.05 * sep, 0.0])
    hits = collisions.find_collisions(world, prev)
    assert hits, "the pair must meet"
    return world, hits[0]


@given(mass=st.floats(min_value=1e-12, max_value=100.0, allow_nan=False,
                      allow_infinity=False))
@example(1e-12)
@example(0.1)
@example(1.0)
@settings(max_examples=60, deadline=None, database=None, derandomize=True)
def test_a_pair_released_from_rest_at_contact_never_disrupts(mass):
    world, hit = _head_on(mass, 0.0)
    assert hit.v_rel == 0.0
    outcome = collisions.classify(world, hit)
    assert outcome != collisions.DISRUPT, (
        "a %.6g solar-mass pair released from rest at contact was %s "
        "(b=%.3f, v_impact=%.4g AU/day)"
        % (mass, outcome, hit.b, hit.v_impact))


@given(
    mass=st.floats(min_value=0.2, max_value=20.0, allow_nan=False,
                   allow_infinity=False),
    escape_multiple=st.floats(min_value=0.0, max_value=2.5, allow_nan=False,
                              allow_infinity=False),
)
@example(1.0, 0.0)
@example(1.0, 1.5)
@settings(max_examples=40, deadline=None, database=None, derandomize=True)
def test_no_fragment_of_stellar_mass_is_debris(mass, escape_multiple):
    """A piece at or above the hydrogen-burning limit is a star, not debris."""
    density = _solar_density()
    radius = units.radius_from_mass_density(mass, density)
    sep = 2.0 * radius
    v_esc = math.sqrt(2.0 * units.G * (2.0 * mass) / sep)
    world, hit = _head_on(mass, escape_multiple * v_esc)
    if collisions.classify(world, hit) != collisions.DISRUPT:
        return
    collisions.CollisionResolver(seed=1).shatter(world, hit)
    for i, body in enumerate(world.bodies):
        if float(world.mass[i]) >= units.STAR_MASS_THRESHOLD:
            assert body.kind != KIND_DEBRIS, (
                "fragment of %.6g solar masses from a %.6g + %.6g impact "
                "at %.3g times escape is %s"
                % (float(world.mass[i]), mass, mass, escape_multiple, body.kind))


def _session():
    return save.Session(
        scenario="solar_system", time_index=1, paused=True, show_trails=True,
        real_size=False, show_labels=True, explain_enabled=False,
        show_body_list=True, selected_id=None, centre=(0.0, 0.0),
        follow_id=None, au_across=20.0)


class KindChanges(RuleBasedStateMachine):
    """Edits, merges, throws, destruction and save/load keep one world valid.

    The opening step merges two 0.045-solar-mass bodies.  That crosses the
    ignition threshold at 0.09 solar masses, whose pinned temperature is
    1731.6 K.  A merge that only writes the kind leaves the body at 300 K.
    """

    def __init__(self):
        super().__init__()
        self.world = World()
        # Settling an empty world does not pin a star that does not exist yet.
        # Doing it later would hide a merge that forgot the pinned temperature.
        self.sim = Simulation(self.world)

    @initialize()
    def merge_ignites_a_star(self):
        half = 0.045
        radius = units.radius_from_mass_density(half, materials.get("rock").density)
        self.world.add("A", materials.get("rock"), half, radius, np.zeros(2),
                       np.zeros(2), temperature=300.0)
        self.world.add("B", materials.get("rock"), half, radius,
                       np.array([2.0 * radius, 0.0]), np.zeros(2),
                       temperature=300.0)
        collisions.merge(self.world, collisions.Collision(0, 1, 0.0, 0.0))

    @invariant()
    def world_stays_consistent(self):
        check_world(self.world)

    @rule(mass=st.floats(min_value=1e-15, max_value=150.0, allow_nan=False,
                         allow_infinity=False))
    def edit_mass(self, mass):
        if self.world.n == 0:
            return
        edits.set_mass(self.world, 0, mass)

    @rule(factor=st.floats(min_value=0.05, max_value=8.0, allow_nan=False,
                           allow_infinity=False))
    def edit_density(self, factor):
        if self.world.n == 0:
            return
        if self.world.bodies[0].kind == KIND_CRAFT:
            return
        density = edits.body_density(self.world, 0) * factor
        edits.set_density(self.world, 0, density)

    @rule(which=st.integers(min_value=0, max_value=len(materials.MATERIALS) - 1))
    def edit_material(self, which):
        if self.world.n == 0:
            return
        if self.world.bodies[0].kind in (KIND_BLACK_HOLE, KIND_CRAFT):
            return
        edits.set_material(self.world, 0, materials.MATERIALS[which])

    @rule(mass=st.floats(min_value=1e-8, max_value=0.04, allow_nan=False,
                         allow_infinity=False))
    def merge_a_companion(self, mass):
        if self.world.n == 0 or self.world.n >= self.world.capacity - 1:
            return
        radius = units.radius_from_mass_density(mass, materials.get("rock").density)
        self.world.add("Pebble", materials.get("rock"), mass, radius,
                       self.world.pos[0] + np.array([radius, 0.0]), np.zeros(2),
                       temperature=250.0)
        j = self.world.n - 1
        target, other = (0, j) if self.world.mass[0] >= self.world.mass[j] else (j, 0)
        collisions.merge(self.world, collisions.Collision(target, other, 0.0, 0.0))

    @rule(preset=st.integers(min_value=0, max_value=5))
    def throw_a_preset(self, preset):
        if self.world.n >= self.world.capacity - 1:
            return
        import os
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        import pygame
        from src.app.state import AppState
        from src.app.tools import LaunchTool
        from src.render.camera import Camera
        from src.render.draw import ViewSettings
        if not pygame.get_init():
            pygame.init()
        tool = LaunchTool()
        tool.preset_index = preset
        tool._origin = np.array([80.0 + 3.0 * self.world.n, float(preset)])
        tool._cursor = None
        if not hasattr(self, "_state"):
            self._state = AppState(self.sim, Camera(640, 360), ViewSettings())
        tool._launch(self._state)

    @rule()
    def shatter_two_suns(self):
        """Shatter mints the pieces itself.  A gentle one leaves a stellar
        remnant, which has to be a star at its own temperature."""
        world = self.world
        if world.n > world.capacity - 14:
            return
        mass = 1.0
        radius = units.SUN_RADIUS
        origin = np.array([500.0 + 4.0 * world.n, 0.0])
        first = world.add(
            "A", materials.get("hydrogen"), mass, radius, origin, np.zeros(2),
            kind=KIND_STAR, temperature=300.0)
        if first is None:
            return
        edits.adopt_kind(world, world.index_of(first.id), KIND_STAR)
        second = world.add(
            "B", materials.get("hydrogen"), mass, radius,
            origin + np.array([2.0 * radius, 0.0]), np.zeros(2),
            kind=KIND_STAR, temperature=300.0)
        if second is None:
            return
        edits.adopt_kind(world, world.index_of(second.id), KIND_STAR)
        speed = units.escape_velocity(mass, radius)
        self.sim.resolver.shatter(
            world, collisions.Collision(
                world.index_of(first.id), world.index_of(second.id),
                0.0, speed, v_impact=speed))

    @rule()
    def shred_a_star_near_a_hole(self):
        """A tide mints new bodies.  The largest piece of a solar-mass star
        split six ways is still a star, and it has to come out at its own
        pinned temperature rather than its parent's."""
        world = self.world
        if world.n > world.capacity - 10:
            return
        mass = 1.0
        density = materials.get("hydrogen").density
        radius = units.radius_from_mass_density(mass, density)
        origin = np.array([300.0 + 5.0 * world.n, 0.0])
        star = world.add(
            "Victim", materials.get("hydrogen"), mass, radius,
            origin + np.array([2.0 * radius, 0.0]), np.zeros(2),
            kind=KIND_STAR, temperature=300.0)
        if star is None:
            return
        edits.adopt_kind(world, world.index_of(star.id), KIND_STAR)
        hole = world.add(
            "Hole", materials.SINGULARITY, 10.0, units.schwarzschild_radius(10.0),
            origin, np.zeros(2), kind=KIND_BLACK_HOLE)
        if hole is None:
            return
        hole.spin = 0.7
        hole.disk = 0.6
        edits.adopt_kind(world, world.index_of(hole.id), KIND_BLACK_HOLE)
        destruction.apply(world, self.sim.resolver, 0.01)

    @rule()
    def ablate_a_rock(self):
        world = self.world
        rock = next((i for i, body in enumerate(world.bodies)
                     if body.kind in (KIND_PLANET, KIND_DEBRIS)), None)
        if rock is None:
            if world.n >= world.capacity - 1:
                return
            world.add("Rock", materials.ROCK, units.EARTH_MASS, units.EARTH_RADIUS,
                      (40.0, 0.0), np.zeros(2), temperature=400.0)
            rock = world.n - 1
        world.pos[rock] = np.array([40.0, 0.0])
        world.temperature[rock] = 8000.0
        destruction.apply(world, self.sim.resolver, 0.5)

    @rule()
    def save_and_load(self):
        data = save.to_data(self.world, _session(), "round", "round")
        restored = World()
        save.from_data(data, restored)
        check_world(restored)


KindChanges.TestCase.settings = settings(
    max_examples=20, stateful_step_count=12, deadline=None, database=None,
    derandomize=True)
TestKindChanges = KindChanges.TestCase
