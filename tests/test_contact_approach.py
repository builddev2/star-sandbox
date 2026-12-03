"""Two bodies that meet slowly, through the real ``Simulation.advance``.

Property tests (Hypothesis, derandomised so the suite is deterministic):

* A pair released from rest, touching, overlapping or a little apart (as a
  Throw or a loaded save can leave it), arrives at no more than its mutual
  escape speed, which is all that falling together can give it, and so never
  shatters.  The block level used to refine only one notch per call, so the
  first substeps were orders of magnitude longer than the pair's dynamical
  time: the bodies leapt through each other inside one step and the swept
  detector measured the leap, 2.4x escape speed for two Suns and 4.6x for two
  Earths, and both shattered.
* A pair aimed well inside a graze never grazes.  The impact parameter used
  to be the closest approach *within the step*, which for a slow approach
  that only crosses into contact at the end of the step is the contact
  distance itself: b ~ 1 whatever the aim, so two Earths falling together
  from rest grazed and bounced instead of merging.
"""

import math

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src import collisions, materials, units
from src.sim import Simulation
from src.world import World

PROPERTY = settings(derandomize=True, max_examples=60, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])

#: Every substance a planet can be made of (holes and craft are one-way kinds).
SUBSTANCES = [m.key for m in materials.MATERIALS]
COLLISION_OUTCOMES = (collisions.ACCRETE, collisions.GRAZE, collisions.DISRUPT)


def _log_uniform(lo, hi):
    return st.floats(math.log10(lo), math.log10(hi)).map(lambda x: 10.0 ** x)


@st.composite
def _pair(draw):
    """(mass, radius, material) twice: two planets, or two stars.

    Never a star and a planet: the star's tide or heat would destroy the
    planet before contact, and this is about contact.
    """
    if draw(st.booleans()):
        big = draw(_log_uniform(units.STAR_MASS_THRESHOLD, 100.0))
        small = max(big * draw(_log_uniform(1e-3, 1.0)), units.STAR_MASS_THRESHOLD)
        hydrogen = materials.get("hydrogen")
        return [(m, units.SUN_RADIUS * m ** 0.8, hydrogen) for m in (big, small)]
    big = draw(_log_uniform(1e-12, 0.05))
    small = big * draw(_log_uniform(1e-3, 1.0))
    out = []
    for m in (big, small):
        material = materials.get(draw(st.sampled_from(SUBSTANCES)))
        out.append((m, units.radius_from_mass_density(m, material.density), material))
    return out


def _first_contact(world, max_days=5.0, chunk=0.05):
    """Run the real simulation until the first collision; its ImpactEvent."""
    sim = Simulation(world)
    elapsed = 0.0
    while elapsed < max_days:
        elapsed += sim.advance(chunk, budget_s=math.inf)
        for event in sim.impacts:
            if event.outcome in COLLISION_OUTCOMES:
                return event
    return None


@PROPERTY
@given(pair=_pair(), gap=st.floats(0.5, 2.0), angle=st.floats(0.0, 2.0 * math.pi))
def test_a_pair_released_from_rest_never_arrives_faster_than_escape(pair, gap, angle):
    (m_i, r_i, mat_i), (m_j, r_j, mat_j) = pair
    sep = r_i + r_j
    direction = np.array([math.cos(angle), math.sin(angle)])
    world = World(32)
    world.add("A", mat_i, m_i, r_i, np.zeros(2), np.zeros(2))
    world.add("B", mat_j, m_j, r_j, direction * sep * gap, np.zeros(2))

    event = _first_contact(world)
    assert event is not None, "a pair falling together from rest must collide"
    speed = math.hypot(*event.vel)
    v_esc = units.escape_velocity(m_i + m_j, sep)
    assert speed <= 1.1 * v_esc, (
        "arrived at %.2fx the mutual escape speed" % (speed / v_esc))
    assert event.outcome != collisions.DISRUPT


def test_two_suns_touching_at_rest_do_not_shatter():
    """The measured case: they shattered, having arrived at 2.4x escape speed."""
    hydrogen = materials.get("hydrogen")
    r = units.SUN_RADIUS
    world = World(32)
    world.add("A", hydrogen, 1.0, r, np.zeros(2), np.zeros(2))
    world.add("B", hydrogen, 1.0, r, np.array([2.0 * r * (1 - 1e-9), 0.0]), np.zeros(2))
    event = _first_contact(world)
    assert event is not None
    assert math.hypot(*event.vel) <= 1.1 * units.escape_velocity(2.0, 2.0 * r)
    assert event.outcome != collisions.DISRUPT


@PROPERTY
@given(pair=_pair(), gap=st.floats(1.05, 2.0), aim=st.floats(-0.4, 0.4),
       speed=st.floats(0.0, 3.0), angle=st.floats(0.0, 2.0 * math.pi))
def test_a_pair_aimed_well_inside_a_graze_never_grazes(pair, gap, aim, speed, angle):
    """``aim`` is the offset of B's path from A's centre, in sums of radii.
    A graze needs more than the target's own critical impact parameter,
    r_i / (r_i + r_j), which is at least 0.5; gravity only bends the path
    further in."""
    (m_i, r_i, mat_i), (m_j, r_j, mat_j) = pair
    sep = r_i + r_j
    along = np.array([math.cos(angle), math.sin(angle)])
    across = np.array([-along[1], along[0]])
    v_esc = units.escape_velocity(m_i + m_j, sep)
    world = World(32)
    world.add("A", mat_i, m_i, r_i, np.zeros(2), np.zeros(2))
    world.add("B", mat_j, m_j, r_j, sep * (gap * along + aim * across),
              -speed * v_esc * along)

    event = _first_contact(world)
    assert event is not None, "a pair aimed at each other must collide"
    assert event.outcome != collisions.GRAZE, (
        "a pair aimed %.2f sums-of-radii off centre grazed: Collision.b must be the "
        "perpendicular offset |r0 x d| / |d| of the relative path, not the "
        "closest approach clipped to the step, which for a pair still closing "
        "at the end of the step is just the contact distance (b ~ 1)" % aim)


def test_two_earths_falling_together_from_rest_merge():
    """The measured case: equal masses from rest read b = 0.99 and grazed."""
    rock = materials.get("rock")
    r = units.EARTH_RADIUS
    world = World(32)
    a = world.add("A", rock, units.EARTH_MASS, r, np.zeros(2), np.zeros(2))
    b = world.add("B", rock, units.EARTH_MASS, r, np.array([4.0 * r, 0.0]), np.zeros(2))
    event = _first_contact(world)
    assert event is not None
    assert event.outcome == collisions.ACCRETE, (
        "two Earths falling together from rest came out %s: a fall from rest is "
        "head-on (b = 0), so Collision.b must be the perpendicular offset of the "
        "relative path, never the clipped closest approach" % event.outcome)
    # One body now, whatever crater's worth of ejecta it threw off.
    survivors = [world.index_of(body.id) is not None for body in (a, b)]
    assert survivors.count(True) == 1
