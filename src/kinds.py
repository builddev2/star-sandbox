"""What a body is, as a function of what it weighs.

**Kind follows mass**, in three bands: below ``units.STAR_MASS_THRESHOLD`` a
body is whatever it was made as (planet or debris); from there up to
``units.COLLAPSE_MASS_THRESHOLD`` it is a star; past that it is a black hole,
because nature makes no star that heavy.  Two kinds are one-way and ignore
the bands: a black hole never un-collapses, and no amount of mass ignites a
spacecraft.

Imports nothing from pygame -- ``tests/test_layering.py`` asserts it.
"""

from . import units
from .body import KIND_BLACK_HOLE, KIND_CRAFT, KIND_DEBRIS, KIND_PLANET, KIND_STAR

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
