"""What a body is, as a function of what it weighs -- and the one place that
says so.

**Kind follows mass**, in three bands: below ``units.STAR_MASS_THRESHOLD`` a
body is whatever it was made as (planet or debris); from there up to
``units.COLLAPSE_MASS_THRESHOLD`` it is a star; past that it is a black hole,
because nature makes no star that heavy.  Two kinds are one-way and ignore
the bands: a black hole never un-collapses, and no amount of mass ignites a
spacecraft.

``assign`` is the **single owner of a kind change**: it writes kind,
temperature and ``contact_radius`` together.  Every path that creates a body
(``World.add``) or changes one's mass, radius or kind (the edit setters,
``collapse``, every collision outcome, ablation, the loader) ends in it.
There used to be five writers -- ``edits._refresh_kind``, ``collapse``,
``collisions.merge``, the Throw tool and the loader -- and they disagreed: a
merge that ignited a star left it at a planet's temperature, a thrown star
started at 2.7 K, and three setters left ``contact_radius`` below ``radius``.
``invariants.check_world`` states what ``assign`` guarantees.

Imports nothing from pygame -- ``tests/test_layering.py`` asserts it.
"""

from . import materials, thermal, units
from .body import (DEFAULT_BLACK_HOLE_DISK, DEFAULT_BLACK_HOLE_SPIN, KIND_BLACK_HOLE,
                   KIND_CRAFT, KIND_DEBRIS, KIND_PLANET, KIND_STAR)

#: Every kind a body can be.
KINDS = frozenset((KIND_PLANET, KIND_STAR, KIND_DEBRIS, KIND_BLACK_HOLE, KIND_CRAFT))

#: Kinds that mass can never change.
ONE_WAY = frozenset((KIND_BLACK_HOLE, KIND_CRAFT))


def kind_for_mass(mass, kind):
    """The kind a body of ``kind`` is at ``mass``.

    ``kind`` is what the body was, or what a caller asks it to be; the band
    overrides it except for the one-way kinds.  A star that drops out of the
    band goes out and becomes a planet.
    """
    if kind in ONE_WAY:
        return kind
    mass = float(mass)
    if mass >= units.COLLAPSE_MASS_THRESHOLD:
        return KIND_BLACK_HOLE
    if mass >= units.STAR_MASS_THRESHOLD:
        return KIND_STAR
    if kind == KIND_STAR:
        return KIND_PLANET
    return kind


def assign(world, index, kind=None):
    """**The one writer of ``Body.kind``.**  Sets kind, temperature and
    ``contact_radius`` together, so no path can change one and forget the
    others.

    Call it after anything that changes a body's mass, radius or kind --
    ``World.add`` calls it for every new body -- with ``kind`` naming what
    the caller wants the body to be (a merge growing debris into a planet,
    a collapse asking for a hole), or ``None`` to keep what it is.  The mass
    band then has the last word (``kind_for_mass``), and a body that is
    already a hole or a craft stays one whatever is asked.

    * Becoming a hole is a collapse: the material becomes ``SINGULARITY``,
      rings go, the default spin and disk arrive, and the trail (drawn in the
      old colour at the old size) is cleared.  A body *made* as a hole keeps
      what its maker gave it.
    * A hole's radius is its horizon, ``units.schwarzschild_radius``.
    * A star or a hole is written its pinned temperature
      (``thermal.pinned_temperature``) at once, never a frame later; anything
      else keeps the temperature it has, which is state.
    * ``contact_radius`` is reset to the true radius: it must never sit below
      it, and the render layer only re-stretches it once a frame.
    """
    body = world.bodies[index]
    wanted = body.kind if kind is None or body.kind in ONE_WAY else kind
    new = kind_for_mass(float(world.mass[index]), wanted)
    if new == KIND_BLACK_HOLE and body.kind != KIND_BLACK_HOLE:
        body.material = materials.SINGULARITY
        body.rings = False
        body.spin = DEFAULT_BLACK_HOLE_SPIN
        body.disk = DEFAULT_BLACK_HOLE_DISK
        body.trail.clear()
    body.kind = new
    if new == KIND_BLACK_HOLE:
        world.radius[index] = units.schwarzschild_radius(float(world.mass[index]))
    pinned = thermal.pinned_temperature(world, index)
    if pinned is not None:
        world.temperature[index] = pinned
    world.contact_radius[index] = world.radius[index]
