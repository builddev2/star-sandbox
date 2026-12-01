"""Invariants a live world has to satisfy, whatever built it.

Shared by the save fuzz test and the kind-change harness.  A failure here is
a world that has already been accepted: non-finite state, a radius that is
not positive, a contact radius left below the true radius, a kind that
disagrees with the mass or with a pinned temperature, or a material or lock
this build does not have.
"""

import math

from src import materials, units
from src.body import (KIND_BLACK_HOLE, KIND_CRAFT, KIND_DEBRIS, KIND_PLANET,
                      KIND_STAR)

KINDS = frozenset((KIND_PLANET, KIND_STAR, KIND_DEBRIS, KIND_BLACK_HOLE,
                   KIND_CRAFT))
#: Every name ``edits.toggle_lock`` will accept.  A lock on a field the
#: current kind does not offer is inert, not invalid.
LOCK_FIELDS = frozenset(("mass", "density", "temp", "material", "spin", "disk"))


def _close(got, expected):
    return math.isfinite(got) and math.isfinite(expected) and math.isclose(
        got, expected, rel_tol=1e-6, abs_tol=0.0)


def check_world(world):
    """Raise AssertionError if ``world`` breaks a load-bearing invariant."""
    if not math.isfinite(float(world.time)):
        raise AssertionError("time is not finite: %r" % (world.time,))
    n = world.n
    if len(world.bodies) != n:
        raise AssertionError("bodies list length %d != n %d" % (len(world.bodies), n))
    for i in range(n):
        body = world.bodies[i]
        mass = float(world.mass[i])
        radius = float(world.radius[i])
        contact = float(world.contact_radius[i])
        temp = float(world.temperature[i])
        if not (math.isfinite(mass) and mass > 0.0):
            raise AssertionError("body %d mass is not a positive finite number: %r"
                                 % (i, mass))
        if not (math.isfinite(radius) and radius > 0.0):
            raise AssertionError("body %d radius is not a positive finite number: %r"
                                 % (i, radius))
        if not math.isfinite(contact) or contact < radius:
            raise AssertionError(
                "body %d contact_radius %r is below radius %r" % (i, contact, radius))
        if not (math.isfinite(temp) and temp > 0.0):
            raise AssertionError("body %d temperature is not a positive finite number: %r"
                                 % (i, temp))
        pos = world.pos[i]
        vel = world.vel[i]
        if not (math.isfinite(float(pos[0])) and math.isfinite(float(pos[1]))):
            raise AssertionError("body %d position is not finite: %r" % (i, pos))
        if not (math.isfinite(float(vel[0])) and math.isfinite(float(vel[1]))):
            raise AssertionError("body %d velocity is not finite: %r" % (i, vel))
        if body.kind not in KINDS:
            raise AssertionError("body %d kind %r is unknown" % (i, body.kind))
        material = body.material
        if material.key not in materials.BY_KEY or material is not materials.BY_KEY[material.key]:
            raise AssertionError("body %d material %r is unknown" % (i, material))
        if not set(body.locked_fields) <= LOCK_FIELDS:
            raise AssertionError("body %d locks %r are not known fields"
                                 % (i, body.locked_fields))
        _check_kind(i, body.kind, mass, temp)


def _check_kind(i, kind, mass, temp):
    if kind == KIND_STAR:
        if mass < units.STAR_MASS_THRESHOLD or mass >= units.COLLAPSE_MASS_THRESHOLD:
            raise AssertionError(
                "body %d is a star at %.6g solar masses" % (i, mass))
        expected = units.star_temperature(mass)
        if not _close(temp, expected):
            raise AssertionError(
                "body %d star temperature %.6g is not the pinned %.6g"
                % (i, temp, expected))
    elif kind == KIND_BLACK_HOLE:
        expected = units.hawking_temperature_k(mass)
        if not _close(temp, expected):
            raise AssertionError(
                "body %d black hole temperature %.6g is not the pinned %.6g"
                % (i, temp, expected))
    elif kind in (KIND_PLANET, KIND_DEBRIS):
        if mass >= units.STAR_MASS_THRESHOLD:
            raise AssertionError(
                "body %d is %s at stellar mass %.6g" % (i, kind, mass))
    elif kind == KIND_CRAFT:
        return
    else:
        raise AssertionError("body %d kind %r" % (i, kind))
