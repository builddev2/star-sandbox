"""What must be true of a world between any two operations.

``check_world`` is the executable form of the invariants in
``docs/ARCHITECTURE.md`` that can be read off a single snapshot.  Tests run it
after every operation of a random-operation state machine
(``tests/test_world_ops.py``) and on every world a mutated save loads into
(``tests/test_save_fuzz.py``); any code that wants a debug assertion can call
it too.  It is O(n) apart from
the pinned-temperature lookups and never mutates anything.

Each check raises from its own line, so a property-based test that finds two
different violations reports them as two different bugs.

Pure numpy; imports nothing from pygame -- ``tests/test_layering.py`` asserts it.
"""

import math

import numpy as np

from . import kinds, thermal

#: The arrays a body owns, by attribute name.  Every one must be finite.
STATE_ARRAYS = ("pos", "vel", "acc", "mass", "radius", "contact_radius", "temperature")

#: Relative tolerance on a pinned temperature.  Every writer computes it from
#: the same function of the same mass, so in practice the match is exact; the
#: tolerance only keeps the check from depending on floating-point rounding.
PINNED_REL_TOL = 1e-12


class InvariantError(AssertionError):
    """A world is in a state no operation may leave it in."""


def check_world(world):
    """Raise :class:`InvariantError` on the first broken invariant.

    * ``n <= capacity`` and one Body per live row;
    * ids unique, ``index_of`` and ``bodies`` in step, the id counter ahead
      of every id;
    * every state array finite;
    * ``mass > 0`` and ``radius > 0``;
    * ``contact_radius >= radius``;
    * a known kind, consistent with the mass band (``kinds.kind_for_mass``;
      holes and craft are one-way and excepted);
    * a star's or a hole's temperature is its pinned value
      (``thermal.pinned_temperature``).
    """
    n = world.n
    if not 0 <= n <= world.capacity:
        raise InvariantError("n=%d outside 0..capacity=%d" % (n, world.capacity))
    if len(world.bodies) != n:
        raise InvariantError("%d Body objects for n=%d" % (len(world.bodies), n))

    ids = [body.id for body in world.bodies]
    if len(set(ids)) != n:
        raise InvariantError("duplicate body ids %r" % (ids,))
    if len(world._by_id) != n or any(world.index_of(b) != i for i, b in enumerate(ids)):
        raise InvariantError("id index out of step with bodies")
    if n and world.next_id <= max(ids):
        raise InvariantError("next_id %d not past id %d" % (world.next_id, max(ids)))

    for name in STATE_ARRAYS:
        values = getattr(world, name)[:n]
        if not np.all(np.isfinite(values)):
            bad = int(np.argwhere(~np.isfinite(values))[0][0])
            raise InvariantError("%s of %r is %r" % (name, world.bodies[bad],
                                                      values[bad]))

    mass = world.mass[:n]
    radius = world.radius[:n]
    for i in range(n):
        if not mass[i] > 0.0:
            raise InvariantError("mass of %r is %r" % (world.bodies[i], mass[i]))
        if not radius[i] > 0.0:
            raise InvariantError("radius of %r is %r" % (world.bodies[i], radius[i]))
        if not world.contact_radius[i] >= radius[i]:
            raise InvariantError("contact_radius %r below radius %r on %r" % (
                world.contact_radius[i], radius[i], world.bodies[i]))

    for i, body in enumerate(world.bodies):
        if body.kind not in kinds.KINDS:
            raise InvariantError("unknown kind on %r" % (body,))
        expected = kinds.kind_for_mass(float(mass[i]), body.kind)
        if body.kind != expected:
            raise InvariantError("%r has %.6g M_sun, which makes it a %s" % (
                body, mass[i], expected))
        pinned = thermal.pinned_temperature(world, i)
        if pinned is not None and not math.isclose(
                float(world.temperature[i]), pinned, rel_tol=PINNED_REL_TOL):
            raise InvariantError("%r is at %r K, not its pinned %r K" % (
                body, float(world.temperature[i]), pinned))
