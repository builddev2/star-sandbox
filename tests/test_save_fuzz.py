"""A save file is either refused or loads a world that is physically sound.

Fuzzes ``save.from_data`` with mutated ``save.to_data`` output of real worlds
(a settled solar system, the black-hole scenario after it has run, and a world
holding a craft with a flight plan and locked fields): NaN, infinities,
negative and zero numbers, wrong types and unknown enum values.  Every case
must either raise ``SaveFormatError`` or load a world that passes
``invariants.check_world`` and a session whose fields have the types the
application reads them as.
"""

import copy
import json
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from src import materials, save, scenarios, units
from src.body import KIND_CRAFT
from src.invariants import check_world
from src.maneuver import Maneuver
from src.sim import Simulation
from src.world import World


def _session(**over):
    base = dict(scenario="solar_system", time_index=5, paused=False,
                show_trails=True, real_size=False, show_labels=True,
                explain_enabled=True, show_body_list=True, selected_id=None,
                centre=(0.25, -1.5), follow_id=None, au_across=13.0)
    base.update(over)
    return save.Session(**base)


def _solar():
    return Simulation().world


def _black_hole():
    sim = Simulation(scenarios.black_hole())
    for _ in range(5):
        sim.advance(0.5, budget_s=math.inf)
    return sim.world


def _with_craft():
    world = Simulation().world
    earth = next(i for i, b in enumerate(world.bodies) if b.name == "Earth")
    world.bodies[earth].locked_fields = frozenset({"mass", "temp", "material"})
    craft = world.add("Shuttle", materials.SPACECRAFT, units.EARTH_MASS * 1e-18,
                      units.CRAFT_RADIUS, world.pos[earth] + (0.01, 0.0),
                      world.vel[earth] + (0.0, 0.001), kind=KIND_CRAFT,
                      temperature=250.0)
    craft.fuel_dv = 0.0123
    craft.plan = (Maneuver(10.0, prograde=0.001), Maneuver(20.0, radial=-0.0005))
    return world


def _saved(world, **session):
    return json.loads(json.dumps(save.to_data(world, _session(**session), "Fuzz", "x")))


SOURCES = [_saved(_solar()), _saved(_black_hole(), paused=True),
           _saved(_with_craft(), selected_id=4, follow_id=4)]

BODY_FIELDS = ("id", "name", "kind", "material", "mass", "radius", "pos", "vel",
               "temperature", "born_day", "event_id", "no_collide_until", "seed",
               "rings", "spin", "disk", "look", "locked_fields", "fuel_dv", "plan")
SESSION_FIELDS = ("scenario", "time_index", "paused", "show_trails", "real_size",
                  "show_labels", "explain_enabled", "show_body_list", "selected_id",
                  "centre", "follow_id", "au_across")
WORLD_FIELDS = ("time", "next_id")

#: What a hand-edited or corrupted file might hold in place of a value.
BAD_SCALARS = [math.nan, math.inf, -math.inf, -1.0, 0.0, -0.0, 1e300, -1e300,
               1, -7, True, False, None, "", "1.0", "false", "bogus", [], {},
               [1.0], [math.nan, 0.0]]
#: Values that are valid somewhere, so wrong only in context.
ENUM_VALUES = ["planet", "star", "debris", "black hole", "craft", "teapot",
               "rock", "iron", "singularity", "spacecraft", "unobtainium",
               "mass", "temp", "spin", "bogus"]
VALUES = st.sampled_from(BAD_SCALARS + ENUM_VALUES) | st.floats(allow_nan=True,
                                                                 allow_infinity=True)


@st.composite
def mutations(draw):
    """One (path, value) edit of the saved document."""
    where = draw(st.sampled_from(["body", "body", "body", "session", "world"]))
    value = draw(VALUES)
    if where == "body":
        field = draw(st.sampled_from(BODY_FIELDS))
        index = draw(st.integers(0, 40))
        shape = draw(st.sampled_from(["whole", "item"]))
        return ("body", index, field, shape, value,
                draw(st.integers(0, 2)))
    if where == "session":
        return ("session", draw(st.sampled_from(SESSION_FIELDS)), value)
    return ("world", draw(st.sampled_from(WORLD_FIELDS)), value)


def _apply(data, mutation):
    if mutation[0] == "body":
        _, index, field, shape, value, item = mutation
        bodies = data["world"]["bodies"]
        rec = bodies[index % len(bodies)]
        current = rec[field]
        if shape == "item" and isinstance(current, list) and current:
            current = list(current)
            slot = current[item % len(current)]
            if isinstance(slot, dict) and slot:           # a plan node
                node = dict(slot)
                key = sorted(node)[item % len(node)]
                node[key] = value
                current[item % len(current)] = node
            else:
                current[item % len(current)] = value
            rec[field] = current
        elif shape == "item" and field == "locked_fields":
            rec[field] = [value]
        else:
            rec[field] = value
    elif mutation[0] == "session":
        _, field, value = mutation
        data["session"][field] = value
    else:
        _, field, value = mutation
        data["world"][field] = value


def _check_session(sess):
    for name in ("paused", "show_trails", "real_size", "show_labels",
                 "explain_enabled", "show_body_list"):
        assert type(getattr(sess, name)) is bool, name
    assert type(sess.time_index) is int and sess.time_index >= 0
    assert isinstance(sess.scenario, str)
    assert all(math.isfinite(c) for c in sess.centre)
    assert math.isfinite(sess.au_across) and sess.au_across > 0.0
    for name in ("selected_id", "follow_id"):
        value = getattr(sess, name)
        assert value is None or type(value) is int


def test_every_source_world_is_sound_and_loads():
    for data in SOURCES:
        world = World()
        _check_session(save.from_data(copy.deepcopy(data), world))
        check_world(world)


@settings(derandomize=True, max_examples=400, deadline=None,
          suppress_health_check=[HealthCheck.too_slow])
@given(source=st.integers(0, len(SOURCES) - 1),
       edits=st.lists(mutations(), min_size=1, max_size=3))
def test_a_mutated_save_is_refused_or_loads_a_sound_world(source, edits):
    data = copy.deepcopy(SOURCES[source])
    for mutation in edits:
        _apply(data, mutation)
    world = World()
    try:
        sess = save.from_data(data, world)
    except save.SaveFormatError:
        event("refused")
        return
    event("loaded")
    check_world(world)
    _check_session(sess)


def _earth(data):
    return next(r for r in data["world"]["bodies"] if r["name"] == "Earth")


@pytest.mark.parametrize("field, value", [
    ("mass", math.nan), ("mass", math.inf), ("mass", -1.0), ("mass", 0.0),
    ("radius", -1e-5), ("radius", 0.0), ("radius", math.nan),
    ("temperature", math.nan), ("temperature", -5.0),
    ("pos", [math.nan, 0.0]), ("vel", [0.0, math.inf]),
    ("kind", "star"),                    # an Earth-mass star
    ("material", "unobtainium"),
    ("locked_fields", ["bogus"]),
    ("rings", "false"), ("mass", "3e-6"), ("mass", True), ("id", 1.5),
])
def test_a_bad_body_value_is_refused(field, value):
    data = copy.deepcopy(SOURCES[0])
    _earth(data)[field] = value
    target = scenarios.solar_system()
    n, before = target.n, target.pos[:target.n].copy()
    with pytest.raises(save.SaveFormatError):
        save.from_data(data, target)
    assert target.n == n and np.array_equal(target.pos[:n], before)


@pytest.mark.parametrize("field, value", [
    ("paused", "false"), ("show_trails", 1), ("time_index", 2.5),
    ("au_across", 0.0), ("au_across", math.nan), ("centre", [math.inf, 0.0]),
    ("selected_id", "3"),
])
def test_a_bad_session_value_is_refused(field, value):
    data = copy.deepcopy(SOURCES[0])
    data["session"][field] = value
    with pytest.raises(save.SaveFormatError):
        save.from_data(data, World())


@pytest.mark.parametrize("where, field, value, refusal", [
    ("body", "radius", True, "not a number"),
    ("body", "temperature", False, "not a number"),
    ("body", "mass", True, "not a number"),
    ("body", "rings", 1, "not true or false"),
    ("session", "show_trails", 0, "not true or false"),
])
def test_a_bool_is_not_a_number_and_a_number_is_not_a_bool(where, field, value,
                                                           refusal):
    """Python's bool is an int, so an isinstance check alone takes True as
    1.0 and 1 as true.  Checked by the reason given, so a refusal for some
    other cause (a mass band, a range) cannot pass for this one."""
    data = copy.deepcopy(SOURCES[0])
    (_earth(data) if where == "body" else data["session"])[field] = value
    try:
        save.from_data(data, scenarios.solar_system())
        got = "it loaded"
    except save.SaveFormatError as exc:
        got = str(exc)
    assert refusal in got, (
        "%s %s=%r: expected a refusal saying %r, got %r. save.from_data must "
        "type-check every value: a bool is not accepted as a number (_real "
        "rejects bool before int/float) and a number is not accepted as a bool "
        "(_flag wants a real bool), or a hand-edited save loads as something "
        "nobody wrote" % (where, field, value, refusal, got))


def test_a_nan_world_time_is_refused():
    data = copy.deepcopy(SOURCES[0])
    data["world"]["time"] = math.nan
    with pytest.raises(save.SaveFormatError):
        save.from_data(data, World())


def test_a_star_loads_at_its_own_temperature():
    """A star's temperature is fixed by its mass, not state: whatever the
    file says, it loads pinned (a star saved by an older build at a planet's
    temperature is repaired, not refused)."""
    data = copy.deepcopy(SOURCES[0])
    sun = data["world"]["bodies"][0]
    assert sun["kind"] == "star"
    sun["temperature"] = 300.0
    world = World()
    save.from_data(data, world)
    assert world.temperature[0] == units.star_temperature(world.mass[0])
