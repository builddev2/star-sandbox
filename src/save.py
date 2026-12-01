"""A world and a session as plain data, and back again.

The physics layer's half of saving: numpy arrays and Body objects in, a dict
of lists, floats, strings and bools out, and the reverse.  Nothing here
touches a file -- ``app/saves.py`` does that -- and nothing here imports
pygame; ``tests/test_layering.py`` asserts it.

**``from_data`` validates everything before it touches the world.**  A load
that fails halfway would leave the child with half a solar system, so every
record is parsed into a checked tuple first and the world is only cleared
once all of them are good.  Numbers have to be finite, mass and radius
positive, and a star or a black hole has to carry the temperature its own
physics pins it to.  An unknown material or lock name is refused, not
rewritten, and a session flag has to be a real bool — ``bool("false")`` is
``True``.

**Kind is loaded as saved, never re-derived from mass.**  A black hole and a
craft are one-way kinds (``edits._refresh_kind``) that mass alone cannot
reproduce.  It does have to be *possible*: an Earth-mass star is not a kind
this build will load.

**Temperature is loaded as saved and not settled.**  It is state, and a
planet he heated on purpose must still be hot when he comes back.  A star
or a hole whose saved temperature is not the pinned one is refused rather
than quietly corrected.  The load then calls ``edits.adopt_kind``, which
rewrites a star or a hole to that pinned value and leaves every other
temperature untouched.
"""

import math
from dataclasses import asdict, dataclass, replace
from datetime import datetime

from . import materials, units
from .body import KIND_BLACK_HOLE, KIND_CRAFT, KIND_DEBRIS, KIND_PLANET, KIND_STAR
from .edits import (BLACK_HOLE_EDIT_FIELDS, PLANET_EDIT_FIELDS, STAR_EDIT_FIELDS,
                    adopt_kind)
from .maneuver import Maneuver

#: Bump when the file layout changes.  A file with any other version is
#: refused rather than guessed at.
VERSION = 1

KINDS = frozenset((KIND_PLANET, KIND_STAR, KIND_DEBRIS, KIND_BLACK_HOLE, KIND_CRAFT))
#: The names a lock may use: every field any kind offers in the editor.  A
#: lock on a field the current kind does not offer is inert, and still valid.
LOCK_FIELDS = (frozenset(PLANET_EDIT_FIELDS) | frozenset(STAR_EDIT_FIELDS)
               | frozenset(BLACK_HOLE_EDIT_FIELDS))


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

def _number(value, label):
    """A finite int or float.  ``bool`` is an int subclass and is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SaveFormatError("%s is not a number" % label)
    number = float(value)
    if not math.isfinite(number):
        raise SaveFormatError("%s is not finite" % label)
    return number


def _positive(value, label):
    number = _number(value, label)
    if number <= 0.0:
        raise SaveFormatError("%s must be positive" % label)
    return number


def _integer(value, label):
    if isinstance(value, bool) or not isinstance(value, int):
        raise SaveFormatError("%s is not an int" % label)
    return value


def _opt_int(value, label):
    return None if value is None else _integer(value, label)


def _flag(value, label):
    """A real bool.  ``bool("false")`` is True, so a string is not accepted."""
    if not isinstance(value, bool):
        raise SaveFormatError("%s is not a bool" % label)
    return value


def _pair(value, label):
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) \
            or len(value) != 2:
        raise SaveFormatError("%s must be a pair of numbers" % label)
    return (_number(value[0], label), _number(value[1], label))


def _check_kind(kind, mass, temperature):
    """Kind, mass and temperature have to describe one possible body.

    A star below the ignition threshold, or one whose temperature is not the
    fusion temperature, would come back as something the editor can never
    make.  Same for a hole that is not at its Hawking temperature.  A planet
    or a piece of debris at stellar mass is the other direction of the same
    disagreement.  A craft is exempt: it never ignites, whatever it weighs.
    """
    if kind == KIND_STAR:
        if not (units.STAR_MASS_THRESHOLD <= mass < units.COLLAPSE_MASS_THRESHOLD):
            raise SaveFormatError("star mass %r is outside the stellar range" % (mass,))
        expected = units.star_temperature(mass)
    elif kind == KIND_BLACK_HOLE:
        expected = units.hawking_temperature_k(mass)
    elif kind in (KIND_PLANET, KIND_DEBRIS):
        if mass >= units.STAR_MASS_THRESHOLD:
            raise SaveFormatError("%s mass %r is stellar" % (kind, mass))
        expected = None
    elif kind == KIND_CRAFT:
        expected = None
    else:
        raise SaveFormatError("unknown kind %r" % (kind,))
    if temperature <= 0.0:
        raise SaveFormatError("temperature %r is not positive" % (temperature,))
    if expected is not None and not math.isclose(
            temperature, expected, rel_tol=1e-6, abs_tol=0.0):
        raise SaveFormatError(
            "%s temperature %r is not the pinned %r" % (kind, temperature, expected))


def _parse_body(rec):
    """One record into a checked dict of the exact types ``World.add`` and
    ``Body`` want.  Raises SaveFormatError on anything off."""
    try:
        if not isinstance(rec, dict):
            raise SaveFormatError("bad body record")
        kind = rec["kind"]
        if kind not in KINDS:
            raise SaveFormatError("unknown kind %r" % (kind,))
        key = rec["material"]
        if not isinstance(key, str) or key not in materials.BY_KEY:
            raise SaveFormatError("unknown material %r" % (key,))
        material = materials.BY_KEY[key]
        mass = _positive(rec["mass"], "mass")
        radius = _positive(rec["radius"], "radius")
        temperature = _number(rec["temperature"], "temperature")
        _check_kind(kind, mass, temperature)
        locks = rec["locked_fields"]
        if not isinstance(locks, (list, tuple)):
            raise SaveFormatError("locked_fields is not a list")
        for name in locks:
            if not isinstance(name, str) or name not in LOCK_FIELDS:
                raise SaveFormatError("unknown lock %r" % (name,))
        plan = rec["plan"]
        if not isinstance(plan, list):
            raise SaveFormatError("plan is not a list")
        nodes = tuple(
            Maneuver(_number(n["due_time"], "due_time"),
                     _number(n["prograde"], "prograde"),
                     _number(n["radial"], "radial"))
            for n in plan)
        return {
            "id": _integer(rec["id"], "id"),
            "name": str(rec["name"]),
            "kind": kind,
            "material": material,
            "mass": mass,
            "radius": radius,
            "pos": _pair(rec["pos"], "pos"),
            "vel": _pair(rec["vel"], "vel"),
            "temperature": temperature,
            "born_day": _number(rec["born_day"], "born_day"),
            "event_id": _integer(rec["event_id"], "event_id"),
            "no_collide_until": _number(rec["no_collide_until"], "no_collide_until"),
            "seed": _integer(rec["seed"], "seed"),
            "rings": _flag(rec["rings"], "rings"),
            "spin": _number(rec["spin"], "spin"),
            "disk": _number(rec["disk"], "disk"),
            "look": None if rec.get("look") is None else str(rec["look"]),
            "locked_fields": frozenset(locks),
            "fuel_dv": _number(rec["fuel_dv"], "fuel_dv"),
            "plan": nodes,
        }
    except SaveFormatError:
        raise
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise SaveFormatError("bad body record: %s" % exc) from exc


def _parse_session(s):
    try:
        if not isinstance(s, dict):
            raise SaveFormatError("bad session")
        return Session(
            scenario=str(s["scenario"]),
            time_index=_integer(s["time_index"], "time_index"),
            paused=_flag(s["paused"], "paused"),
            show_trails=_flag(s["show_trails"], "show_trails"),
            real_size=_flag(s["real_size"], "real_size"),
            show_labels=_flag(s["show_labels"], "show_labels"),
            explain_enabled=_flag(s["explain_enabled"], "explain_enabled"),
            show_body_list=_flag(s["show_body_list"], "show_body_list"),
            selected_id=_opt_int(s["selected_id"], "selected_id"),
            centre=_pair(s["centre"], "centre"),
            follow_id=_opt_int(s["follow_id"], "follow_id"),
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
        time = _number(w["time"], "time")
        next_id = _integer(w["next_id"], "next_id")
        session_data = data["session"]
        if not isinstance(records, list):
            raise SaveFormatError("bodies is not a list")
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
        # A star or a hole does not keep the temperature it is added with.
        # adopt_kind writes the pinned one, which validation has already
        # required the file to hold.  Passing the background here means a
        # load that skips that call comes back at 2.7 K.  A planet, a craft
        # and a piece of debris keep the saved temperature.
        temperature = p["temperature"]
        if p["kind"] in (KIND_STAR, KIND_BLACK_HOLE):
            temperature = None
        body = world.add(p["name"], p["material"], p["mass"], p["radius"],
                         p["pos"], p["vel"], kind=p["kind"], seed=p["seed"],
                         temperature=temperature)
        # Captured before the id is rewritten.  index_of still knows the id
        # add() just minted, and rekey has not run yet.
        index = world.n - 1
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
        # Kind was stored as saved.  This is the same owner every other kind
        # write uses: for a valid file the pinned temperature it rewrites is
        # the one the file already held, and contact_radius catches up to the
        # loaded radius.  A planet's temperature is left alone.
        adopt_kind(world, index, p["kind"])
    world.rekey(next_id)

    present = set(ids)
    return replace(session,
                   selected_id=session.selected_id if session.selected_id in present else None,
                   follow_id=session.follow_id if session.follow_id in present else None)
