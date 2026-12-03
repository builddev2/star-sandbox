"""Kind follows mass on every path, and touching is not shattering.

Property tests (Hypothesis, derandomised so the suite is deterministic):

* Two bodies released from rest at contact arrive at their mutual escape
  speed.  That is a merger, at any size: Leinhardt & Stewart (2012) need
  several times the escape speed for a catastrophic disruption.  The
  threshold used to be the Benz & Asphaug basalt fit alone, extrapolated
  from the 1 cm..100 km bodies it was fitted to all the way up to stars,
  where its R**1.36 gravity term falls below the body's own binding energy.
* Whatever a collision or a tide leaves behind, a body in the stellar mass
  band is a star and one past the collapse threshold is a hole; nothing of
  stellar mass is labelled debris.
"""

from dataclasses import replace

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src import collisions, materials, units
from src.body import KIND_BLACK_HOLE, KIND_CRAFT, KIND_DEBRIS, KIND_STAR
from src.integrator import Integrator
from src.world import World

PROPERTY = settings(derandomize=True, max_examples=150, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])

#: Every substance a body can be made of; holes and craft are one-way kinds
#: and never shatter.
SUBSTANCES = [m.key for m in materials.MATERIALS]


def _log_uniform(lo, hi):
    return st.floats(np.log10(lo), np.log10(hi)).map(lambda x: 10.0 ** x)


def _radius(mass, material_key, star_sized):
    """A true radius: from the material's density, or main-sequence sized
    (R ~ M**0.8 R_sun) for something massive enough to be a star."""
    if star_sized and mass >= units.STAR_MASS_THRESHOLD:
        return units.SUN_RADIUS * mass ** 0.8
    return units.radius_from_mass_density(mass, materials.get(material_key).density)


def _expected_kind(mass, kind):
    if kind in (KIND_BLACK_HOLE, KIND_CRAFT):
        return kind
    if mass >= units.COLLAPSE_MASS_THRESHOLD:
        return KIND_BLACK_HOLE
    if mass >= units.STAR_MASS_THRESHOLD:
        return KIND_STAR
    return kind


def _assert_kind_follows_mass(world):
    for i, body in enumerate(world.bodies):
        mass = float(world.mass[i])
        if mass >= units.STAR_MASS_THRESHOLD:
            assert body.kind != KIND_DEBRIS, (
                "%r of %.3g M_sun is labelled debris: kind follows mass on every "
                "path, fragments included -- pass kind=KIND_DEBRIS to World.add "
                "only as a request its kinds.assign can overrule, and never write "
                "body.kind afterwards" % (body, mass))
        assert body.kind == _expected_kind(mass, body.kind), (
            "%r has %.3g M_sun, which makes it a %s: kinds.assign must decide the "
            "kind of every body a collision leaves behind"
            % (body, mass, _expected_kind(mass, body.kind)))


@PROPERTY
@given(big=_log_uniform(1e-12, 100.0),
       ratio=_log_uniform(1e-3, 1.0),
       mat_i=st.sampled_from(SUBSTANCES), mat_j=st.sampled_from(SUBSTANCES),
       star_i=st.booleans(), star_j=st.booleans(),
       angle=st.floats(0.0, 2.0 * np.pi))
def test_pair_from_rest_at_contact_never_disrupts(big, ratio, mat_i, mat_j,
                                                  star_i, star_j, angle):
    small = big * ratio
    r_i = _radius(big, mat_i, star_i)
    r_j = _radius(small, mat_j, star_j)
    direction = np.array([np.cos(angle), np.sin(angle)])
    world = World(32)
    world.add("A", materials.get(mat_i), big, r_i, np.zeros(2), np.zeros(2))
    world.add("B", materials.get(mat_j), small, r_j,
              direction * (r_i + r_j) * (1.0 - 1e-9), np.zeros(2))
    # At rest: the step that brought them here moved nothing, so the swept
    # detector sees a touching pair with no relative velocity and folds in
    # the fall from rest -- arrival at the mutual escape speed.
    hits = collisions.find_collisions(world, world.pos.copy())
    assert hits, "a touching pair must register as a collision"
    c = hits[0]
    # Falling together from rest is head-on whichever way the pair is lined up.
    head_on = replace(c, b=0.0)
    assert collisions.classify(world, head_on) != collisions.DISRUPT, (
        "Q_R/Q* = %.3f" % (collisions.specific_impact_energy(world, c)
                          / collisions.threshold_of_target(world, c)))

    integrator = Integrator(world.capacity)
    integrator.refresh(world)
    _, event = collisions.CollisionResolver(seed=7).resolve(
        world, integrator, world.pos.copy())
    assert event.outcome != collisions.DISRUPT


def test_two_suns_touching_from_rest_merge():
    """The review's measured case, spelled out: it shattered into eight
    debris bodies at 100,000 K."""
    world = World(32)
    hydrogen = materials.get("hydrogen")
    r = units.SUN_RADIUS
    world.add("A", hydrogen, 1.0, r, np.array([-r, 0.0]), np.zeros(2), kind=KIND_STAR)
    world.add("B", hydrogen, 1.0, r, np.array([r * (1 - 1e-9), 0.0]), np.zeros(2),
              kind=KIND_STAR)
    c = replace(collisions.find_collisions(world, world.pos.copy())[0], b=0.0)
    assert collisions.classify(world, c) == collisions.ACCRETE


def _head_on(world, big, small, r_i, r_j, speed):
    """Fire j straight through i's centre within one step, at ``speed``."""
    hydrogen = materials.get("hydrogen")
    world.add("Target", hydrogen, big, r_i, np.zeros(2), np.zeros(2))
    start = np.array([1.5 * (r_i + r_j), 0.0])
    world.add("Bullet", hydrogen, small, r_j, -start, np.array([-speed, 0.0]))
    prev = world.pos.copy()
    prev[1] = start
    return prev


@PROPERTY
@given(big=_log_uniform(0.05, 100.0), ratio=_log_uniform(0.05, 1.0),
       speed_factor=_log_uniform(0.3, 30.0), seed=st.integers(0, 2 ** 16))
def test_no_fragment_at_star_mass_is_debris(big, ratio, speed_factor, seed):
    """Shatter, graze or accrete-with-ejecta: every survivor's kind follows
    its mass band."""
    small = big * ratio
    r_i = units.SUN_RADIUS * big ** 0.8
    r_j = units.SUN_RADIUS * small ** 0.8
    v_esc = units.escape_velocity(big + small, r_i + r_j)
    world = World(64)
    prev = _head_on(world, big, small, r_i, r_j, speed_factor * v_esc)
    integrator = Integrator(world.capacity)
    integrator.refresh(world)
    collisions.CollisionResolver(seed=seed).resolve(world, integrator, prev)
    _assert_kind_follows_mass(world)


def test_a_violent_stellar_collision_leaves_stars_not_debris():
    """One concrete shattering, so the property above is never vacuous."""
    world = World(64)
    r = units.SUN_RADIUS
    prev = _head_on(world, 1.0, 1.0, r, r, 40.0 * units.escape_velocity(2.0, 2 * r))
    integrator = Integrator(world.capacity)
    integrator.refresh(world)
    n, event = collisions.CollisionResolver(seed=3).resolve(world, integrator, prev)
    assert event.outcome == collisions.DISRUPT
    stellar = [i for i in range(world.n) if world.mass[i] >= units.STAR_MASS_THRESHOLD]
    assert stellar, "the test needs fragments of stellar mass"
    _assert_kind_follows_mass(world)


def _check_after(world, path):
    from src import invariants
    try:
        invariants.check_world(world)
    except invariants.InvariantError as err:
        raise AssertionError(
            "%s left the world inconsistent (%s): every mass or radius change in "
            "a collision outcome must end in kinds.assign, which sets kind from "
            "the new mass band, pins a star's temperature and resets "
            "contact_radius" % (path, err)) from None


def test_a_graze_that_tips_a_planet_past_ignition_makes_a_star():
    """The graze's mass transfer carries a 0.078 M_sun planet over
    STAR_MASS_THRESHOLD, and its radius grows past its old contact_radius."""
    thr = units.STAR_MASS_THRESHOLD
    world = World(8)
    world.add("Big", materials.get("hydrogen"), 0.97 * thr, units.JUPITER_RADIUS,
              np.zeros(2), np.zeros(2))
    world.add("Small", materials.get("hydrogen"), 0.5 * thr, units.JUPITER_RADIUS,
              np.array([0.6, 1.9]) * units.JUPITER_RADIUS, np.array([-1e-3, 0.0]))
    world.contact_radius[:world.n] = world.radius[:world.n]
    c = collisions.Collision(0, 1, 0.5, 1e-3, v_impact=1e-3, b=0.95)
    collisions.CollisionResolver(seed=1).graze(world, c)
    assert float(world.mass[0]) >= thr, "test setup: the graze must cross the line"
    _check_after(world, "graze")


def test_ejecta_that_takes_a_star_below_ignition_leaves_no_star():
    """A star just over STAR_MASS_THRESHOLD throws off a fifth of its mass as
    ejecta, which leaves it below the line: it is no longer a star."""
    thr = units.STAR_MASS_THRESHOLD
    world = World(32)
    world.add("Star", materials.get("hydrogen"), 1.02 * thr, 0.1 * units.SUN_RADIUS,
              np.zeros(2), np.zeros(2), kind=KIND_STAR)
    world.add("Rock", materials.get("rock"), 1e-3 * thr, units.EARTH_RADIUS,
              np.array([0.11 * units.SUN_RADIUS, 0.0]), np.zeros(2))
    v = 30.0 * units.escape_velocity(1.02 * thr, 0.1 * units.SUN_RADIUS)
    c = collisions.Collision(0, 1, 0.5, v, v_impact=v)
    idx = collisions.CollisionResolver(seed=1).accrete(world, c)
    assert world.n > 1, "test setup: the impact must throw off ejecta"
    assert float(world.mass[idx]) < thr, "test setup: the star must drop below the line"
    _check_after(world, "accrete with ejecta")


@PROPERTY
@given(star=_log_uniform(0.5, 100.0), seed=st.integers(0, 2 ** 16))
def test_a_star_torn_apart_by_a_hole_leaves_stars(star, seed):
    world = World(32)
    world.add("Hole", materials.SINGULARITY, 1000.0,
              units.schwarzschild_radius(1000.0), np.zeros(2), np.zeros(2),
              kind=KIND_BLACK_HOLE)
    world.add("Star", materials.get("hydrogen"), star, units.SUN_RADIUS * star ** 0.8,
              np.array([0.01, 0.0]), np.zeros(2), kind=KIND_STAR,
              temperature=units.star_temperature(star))
    made = collisions.CollisionResolver(seed=seed).tidal_disrupt(world, 1, 0)
    assert made
    _assert_kind_follows_mass(world)
