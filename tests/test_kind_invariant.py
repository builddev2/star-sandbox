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

from src import collisions, materials, units
from src.body import KIND_DEBRIS, KIND_PLANET, KIND_STAR
from src.world import World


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
