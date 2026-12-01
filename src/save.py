"""A world and a session as plain data, and back again.

The physics layer's half of saving: numpy arrays and Body objects in, a dict
of lists, floats, strings and bools out, and the reverse.  Nothing here
touches a file -- ``app/saves.py`` does that -- and nothing here imports
pygame; ``tests/test_layering.py`` asserts it.

**``from_data`` validates everything before it touches the world.**  A load
that fails halfway would leave the child with half a solar system, so every
record is parsed into a checked tuple first and the world is only cleared
once all of them are good.  Validation is of *values*, not just structure:
every number finite and of a number type (never a bool or a string), mass
and radius positive, a known material and kind, lock names that
``edits.edit_fields`` can produce, real booleans (``bool("false")`` is
True), and a kind consistent with the mass band.  A world that loads passes
``invariants.check_world``; ``tests/test_save_fuzz.py`` fuzzes that.

**Kind is loaded as saved, never re-derived from mass.**  A black hole and a
craft are one-way kinds (``kinds.kind_for_mass``) that mass alone cannot
reproduce -- but a saved kind that contradicts its mass (an Earth-mass star)
is refused rather than trusted.

**Temperature is loaded as saved and not settled.**  It is state, and a
planet he heated on purpose must still be hot when he comes back.  A star's
or a hole's is the exception: it is not state but a function of mass
(``thermal.pinned_temperature_of``), so it is re-derived, which also repairs
a file written while a star sat at the wrong temperature.
"""

import math
from dataclasses import asdict, dataclass, replace
from datetime import datetime

from . import edits, kinds, materials, thermal, units
from .maneuver import Maneuver

#: Bump when the file layout changes.  A file with any other version is
#: refused rather than guessed at.
VERSION = 1

KINDS = kinds.KINDS


class SaveFormatError(ValueError):
    """The data is not a save this build can read."""


@dataclass(frozen=True)
class Session:
    """Everything the application saves that is not the world.

    Defined here rather than in ``app/state.py`` so the physics layer never
    has to see ``AppState``.  ``au_across`` is the camera's view width in AU
    -- never ``log_zoom``, which is pixels per AU and would show a different
    stretch of sky in a different window.
    """

    scenario: str
    time_index: int
    paused: bool
    show_trails: bool
    real_size: bool
    show_labels: bool
    explain_enabled: bool
    show_body_list: bool
    selected_id: object
    centre: tuple
    follow_id: object
    au_across: float


# --- writing ------------------------------------------------------------------------

def to_data(world, session, name, scenario_label, now=None):
    """The whole save as a JSON-able dict: header, world, session."""
    bodies = []
    for i in range(world.n):
        b = world.bodies[i]
        bodies.append({
            "id": int(b.id),
            "name": str(b.name),
            "kind": b.kind,
            "material": b.material.key,
            "mass": float(world.mass[i]),
            "radius": float(world.radius[i]),
            "pos": [float(world.pos[i, 0]), float(world.pos[i, 1])],
            "vel": [float(world.vel[i, 0]), float(world.vel[i, 1])],
            "temperature": float(world.temperature[i]),
            "born_day": float(b.born_day),
            "event_id": int(b.event_id),
            "no_collide_until": float(b.no_collide_until),
            "seed": int(b.seed),
            "rings": bool(b.rings),
            "spin": float(b.spin),
            "disk": float(b.disk),
            "look": b.look,
            "locked_fields": sorted(b.locked_fields),
            "fuel_dv": float(b.fuel_dv),
            "plan": [{"due_time": float(n.due_time), "prograde": float(n.prograde),
                      "radial": float(n.radial)} for n in b.plan],
        })
    when = datetime.now() if now is None else now
    sess = asdict(session)
    sess["centre"] = [float(session.centre[0]), float(session.centre[1])]
    return {
        "version": VERSION,
        "name": str(name),
        "saved_at": when.isoformat(timespec="minutes"),
        "summary": {"scenario_label": str(scenario_label),
                    "days": float(world.time), "bodies": int(world.n)},
        "world": {"time": float(world.time), "next_id": int(world.next_id),
                  "bodies": bodies},
        "session": sess,
    }


# --- reading ------------------------------------------------------------------------
#
# Every value is checked for type and range, not merely converted: ``float("nan")``
# and ``bool("false")`` both succeed, and a single NaN mass turns every position in
# the world into NaN within a day.  A bool is not accepted as a number (JSON has
# real booleans), and a number is not accepted as a bool.

#: Every name a lock may carry: the union of what ``edits.edit_fields`` offers.
LOCKABLE = frozenset(edits.PLANET_EDIT_FIELDS + edits.STAR_EDIT_FIELDS
                     + edits.BLACK_HOLE_EDIT_FIELDS)


def _real(value, what):
    """A finite JSON number (int or float, never bool or string)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SaveFormatError("%s is not a number: %r" % (what, value))
    value = float(value)
    if not math.isfinite(value):
        raise SaveFormatError("%s is not finite: %r" % (what, value))
    return value


def _positive(value, what):
    value = _real(value, what)
    if value <= 0.0:
        raise SaveFormatError("%s must be positive: %r" % (what, value))
    return value


def _in_range(value, lo, hi, what):
    value = _real(value, what)
    if not lo <= value <= hi:
        raise SaveFormatError("%s %r outside %r..%r" % (what, value, lo, hi))
    return value


def _integer(value, what):
    if isinstance(value, bool) or not isinstance(value, int):
        raise SaveFormatError("%s is not an integer: %r" % (what, value))
    return value


def _flag(value, what):
    if not isinstance(value, bool):
        raise SaveFormatError("%s is not true or false: %r" % (what, value))
    return value


def _text(value, what):
    if not isinstance(value, str):
        raise SaveFormatError("%s is not text: %r" % (what, value))
    return value


def _pair(value, what):
    if not isinstance(value, list) or len(value) != 2:
        raise SaveFormatError("%s is not an [x, y] pair: %r" % (what, value))
    return (_real(value[0], what), _real(value[1], what))


def _opt_id(value, what):
    return None if value is None else _integer(value, what)


def _parse_plan(nodes):
    if not isinstance(nodes, list):
        raise SaveFormatError("plan is not a list")
    plan = []
    for n in nodes:
        if not isinstance(n, dict):
            raise SaveFormatError("plan node is not a record: %r" % (n,))
        plan.append(Maneuver(_real(n["due_time"], "due_time"),
                             _real(n["prograde"], "prograde"),
                             _real(n["radial"], "radial")))
    return tuple(plan)


def _parse_body(rec):
    """One record into a checked dict of the exact types ``World.add`` and
    ``Body`` want.  Raises SaveFormatError on anything off."""
    try:
        if not isinstance(rec, dict):
            raise SaveFormatError("body record is not a record: %r" % (rec,))
        name = _text(rec["name"], "name")
        what = "body %r" % (name,)
        kind = rec["kind"]
        if kind not in kinds.KINDS:
            raise SaveFormatError("unknown kind %r" % (kind,))
        material = materials.BY_KEY.get(rec["material"]) \
            if isinstance(rec["material"], str) else None
        if material is None:
            raise SaveFormatError("%s: unknown material %r" % (what, rec["material"]))
        mass = _positive(rec["mass"], what + " mass")
        radius = _positive(rec["radius"], what + " radius")
        # Kind follows mass; only a hole and a craft may sit outside the band.
        if kinds.kind_for_mass(mass, kind) != kind:
            raise SaveFormatError("%s: a %s cannot weigh %r solar masses"
                                  % (what, kind, mass))
        temperature = _real(rec["temperature"], what + " temperature")
        if thermal.pinned_temperature_of(kind, mass) is None:
            # A free body's temperature is state and loads as saved, inside
            # the range every writer clamps it to.  A pinned one is checked
            # only for being a number: it is re-derived from mass below.
            temperature = _in_range(temperature, units.MIN_TEMPERATURE_K,
                                    units.MAX_TEMPERATURE_K, what + " temperature")
        locks = rec["locked_fields"]
        if not isinstance(locks, list) or not all(
                isinstance(f, str) and f in LOCKABLE for f in locks):
            raise SaveFormatError("%s: unknown lock in %r" % (what, locks))
        look = rec.get("look")
        return {
            "id": _integer(rec["id"], what + " id"),
            "name": name,
            "kind": kind,
            "material": material,
            "mass": mass,
            "radius": radius,
            "pos": _pair(rec["pos"], what + " pos"),
            "vel": _pair(rec["vel"], what + " vel"),
            "temperature": temperature,
            "born_day": _real(rec["born_day"], what + " born_day"),
            "event_id": _integer(rec["event_id"], what + " event_id"),
            "no_collide_until": _real(rec["no_collide_until"], what + " no_collide_until"),
            "seed": _integer(rec["seed"], what + " seed"),
            "rings": _flag(rec["rings"], what + " rings"),
            "spin": _in_range(rec["spin"], 0.0, units.MAX_SPIN, what + " spin"),
            "disk": _in_range(rec["disk"], 0.0, 1.0, what + " disk"),
            "look": None if look is None else _text(look, what + " look"),
            "locked_fields": frozenset(locks),
            "fuel_dv": _in_range(rec["fuel_dv"], 0.0, math.inf, what + " fuel_dv"),
            "plan": _parse_plan(rec["plan"]),
        }
    except SaveFormatError:
        raise
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise SaveFormatError("bad body record: %s" % exc) from exc


def _parse_session(s):
    try:
        if not isinstance(s, dict):
            raise SaveFormatError("session is not a record")
        time_index = _integer(s["time_index"], "time_index")
        if time_index < 0:
            raise SaveFormatError("time_index is negative: %r" % (time_index,))
        return Session(
            scenario=_text(s["scenario"], "scenario"),
            time_index=time_index,
            paused=_flag(s["paused"], "paused"),
            show_trails=_flag(s["show_trails"], "show_trails"),
            real_size=_flag(s["real_size"], "real_size"),
            show_labels=_flag(s["show_labels"], "show_labels"),
            explain_enabled=_flag(s["explain_enabled"], "explain_enabled"),
            show_body_list=_flag(s["show_body_list"], "show_body_list"),
            selected_id=_opt_id(s["selected_id"], "selected_id"),
            centre=_pair(s["centre"], "centre"),
            follow_id=_opt_id(s["follow_id"], "follow_id"),
            au_across=_positive(s["au_across"], "au_across"),
        )
    except SaveFormatError:
        raise
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise SaveFormatError("bad session: %s" % exc) from exc


def from_data(data, world):
    """Replace ``world``'s contents from ``data`` and return the Session.

    Validates first, mutates second: on any SaveFormatError the world is
    exactly as it was.  Does not settle temperature and does not refresh
    the integrator -- the caller owns ``Simulation.refresh()``.
    """
    if not isinstance(data, dict) or data.get("version") != VERSION:
        raise SaveFormatError("not a version %d save" % VERSION)
    try:
        w = data["world"]
        records = w["bodies"]
        time = _real(w["time"], "world time")
        next_id = _integer(w["next_id"], "next_id")
        session_data = data["session"]
        if not isinstance(records, list):
            raise SaveFormatError("bodies is not a list")
    except SaveFormatError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise SaveFormatError("bad save: %s" % exc) from exc
    if len(records) > world.capacity:
        raise SaveFormatError("%d bodies, capacity %d" % (len(records), world.capacity))
    parsed = [_parse_body(rec) for rec in records]
    ids = [p["id"] for p in parsed]
    if len(set(ids)) != len(ids):
        raise SaveFormatError("duplicate body id")
    session = _parse_session(session_data)

    world.clear()
    world.time = time
    for p in parsed:
        # World.add's kinds.assign keeps the validated kind and re-derives a
        # star's or hole's temperature (and a hole's horizon) from its mass.
        body = world.add(p["name"], p["material"], p["mass"], p["radius"],
                         p["pos"], p["vel"], kind=p["kind"], seed=p["seed"],
                         temperature=p["temperature"])
        body.id = p["id"]
        body.born_day = p["born_day"]
        body.event_id = p["event_id"]
        body.no_collide_until = p["no_collide_until"]
        body.rings = p["rings"]
        body.spin = p["spin"]
        body.disk = p["disk"]
        body.look = p["look"]
        body.locked_fields = p["locked_fields"]
        body.fuel_dv = p["fuel_dv"]
        body.plan = p["plan"]
    world.rekey(next_id)

    present = set(ids)
    return replace(session,
                   selected_id=session.selected_id if session.selected_id in present else None,
                   follow_id=session.follow_id if session.follow_id in present else None)
