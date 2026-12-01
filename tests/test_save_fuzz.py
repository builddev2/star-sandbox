"""A mutated save either is refused or comes back as a consistent world.

``from_data`` is the boundary.  A NaN mass, a negative radius, an Earth-mass
star, an unknown material or lock, or a session flag that is the string
``"false"`` must not load.  Anything that does load has to pass
``check_world``.
"""

import copy

from hypothesis import example, given, settings, strategies as st

from src import materials, save, units
from src.body import KIND_BLACK_HOLE, KIND_CRAFT, KIND_STAR
from src.maneuver import Maneuver
from src.world import World
from tests.invariants import LOCK_FIELDS, check_world

SESSION_BOOLS = ("paused", "show_trails", "real_size", "show_labels",
                 "explain_enabled", "show_body_list")


def _session():
    return save.Session(
        scenario="solar_system", time_index=5, paused=False, show_trails=True,
        real_size=False, show_labels=True, explain_enabled=True,
        show_body_list=True, selected_id=None, centre=(0.25, -1.5),
        follow_id=None, au_across=13.0)


def _baseline():
    """One of each ordinary kind, already satisfying ``check_world``."""
    world = World()
    world.add("Rock", materials.ROCK, units.EARTH_MASS, units.EARTH_RADIUS,
              (1.0, 0.2), (0.0, 0.01), temperature=280.0)
    world.bodies[0].locked_fields = frozenset(("mass", "temp"))
    world.add("Sun", materials.get("hydrogen"), 1.0, units.SUN_RADIUS,
              (0.0, 0.0), (0.0, 0.0), kind=KIND_STAR,
              temperature=units.star_temperature(1.0))
    world.add("Hole", materials.SINGULARITY, 10.0,
              units.schwarzschild_radius(10.0), (5.0, 0.0), (0.0, 0.02),
              kind=KIND_BLACK_HOLE,
              temperature=units.hawking_temperature_k(10.0))
    world.bodies[2].spin = 0.7
    world.bodies[2].disk = 0.6
    craft = world.add("Shuttle", materials.SPACECRAFT, units.EARTH_MASS * 1e-18,
                      units.CRAFT_RADIUS, (2.0, 0.0), (0.0, 0.001),
                      kind=KIND_CRAFT, temperature=250.0)
    craft.fuel_dv = 0.01
    craft.plan = (Maneuver(10.0, prograde=0.001),)
    world.time = 12.5
    check_world(world)
    return save.to_data(world, _session(), "Baseline", "Baseline")


BASE = _baseline()


def _body(data, kind):
    for rec in data["world"]["bodies"]:
        if rec["kind"] == kind:
            return rec
    raise AssertionError(kind)


def _nan_mass():
    data = copy.deepcopy(BASE)
    _body(data, "planet")["mass"] = float("nan")
    return data


def _edited(kind, field, value):
    data = copy.deepcopy(BASE)
    _body(data, kind)[field] = value
    return data


def _paused_string():
    data = copy.deepcopy(BASE)
    data["session"]["paused"] = "false"
    return data


@st.composite
def mutated_saves(draw):
    """Copy a valid save and apply a handful of edits, some of them nonsense."""
    data = copy.deepcopy(BASE)
    for _ in range(draw(st.integers(min_value=0, max_value=3))):
        _mutate(draw, data)
    return data


def _mutate(draw, data):
    op = draw(st.sampled_from((
        "nan_mass", "inf_radius", "neg_radius", "zero_mass", "nan_pos",
        "nan_vel", "nan_temp", "nan_time", "earth_mass_star", "stellar_planet",
        "star_wrong_temp", "hole_wrong_temp", "unknown_material", "unknown_lock",
        "paused_string", "paused_int", "rings_string", "benign_name",
        "benign_position", "benign_planet_temp", "benign_planet_mass",
        "benign_bool",
    )))
    planet = _body(data, "planet")
    star = _body(data, "star")
    hole = _body(data, "black hole")
    if op == "nan_mass":
        planet["mass"] = float("nan")
    elif op == "inf_radius":
        planet["radius"] = float("inf")
    elif op == "neg_radius":
        planet["radius"] = -units.EARTH_RADIUS
    elif op == "zero_mass":
        planet["mass"] = 0.0
    elif op == "nan_pos":
        planet["pos"] = [float("nan"), 0.0]
    elif op == "nan_vel":
        planet["vel"] = [0.0, float("nan")]
    elif op == "nan_temp":
        planet["temperature"] = float("nan")
    elif op == "nan_time":
        data["world"]["time"] = float("nan")
    elif op == "earth_mass_star":
        star["mass"] = units.EARTH_MASS
    elif op == "stellar_planet":
        planet["mass"] = 1.0
    elif op == "star_wrong_temp":
        star["temperature"] = 300.0
    elif op == "hole_wrong_temp":
        hole["temperature"] = 300.0
    elif op == "unknown_material":
        planet["material"] = "unobtainium"
    elif op == "unknown_lock":
        planet["locked_fields"] = ["mass", "not-a-field"]
    elif op == "paused_string":
        data["session"]["paused"] = "false"
    elif op == "paused_int":
        data["session"]["paused"] = 0
    elif op == "rings_string":
        planet["rings"] = "false"
    elif op == "benign_name":
        planet["name"] = draw(st.text(min_size=1, max_size=12,
                                      alphabet="abcdefghij"))
    elif op == "benign_position":
        planet["pos"] = [draw(st.floats(min_value=-20, max_value=20,
                                        allow_nan=False, allow_infinity=False)),
                         draw(st.floats(min_value=-20, max_value=20,
                                        allow_nan=False, allow_infinity=False))]
    elif op == "benign_planet_temp":
        planet["temperature"] = draw(st.floats(min_value=3.0, max_value=2000.0,
                                               allow_nan=False, allow_infinity=False))
    elif op == "benign_planet_mass":
        planet["mass"] = draw(st.floats(min_value=1e-10, max_value=0.01,
                                        allow_nan=False, allow_infinity=False))
    elif op == "benign_bool":
        flag = draw(st.sampled_from(SESSION_BOOLS))
        data["session"][flag] = draw(st.booleans())


@given(data=mutated_saves())
@example(_nan_mass())
@example(_edited("planet", "radius", -units.EARTH_RADIUS))
@example(_edited("star", "mass", units.EARTH_MASS))
@example(_edited("planet", "material", "unobtainium"))
@example(_edited("planet", "locked_fields", ["mass", "not-a-field"]))
@example(_edited("planet", "rings", "false"))
@example(_paused_string())
@settings(max_examples=80, deadline=None, database=None, derandomize=True)
def test_a_mutated_save_is_refused_or_consistent(data):
    world = World()
    try:
        loaded = save.from_data(data, world)
    except save.SaveFormatError:
        return
    check_world(world)
    for flag in SESSION_BOOLS:
        assert getattr(loaded, flag) is data["session"][flag], flag
    for rec, body in zip(data["world"]["bodies"], world.bodies):
        assert body.kind == rec["kind"]
        assert body.material.key == rec["material"]
        assert body.rings is rec["rings"]
        assert set(body.locked_fields) <= LOCK_FIELDS
        assert set(body.locked_fields) == set(rec["locked_fields"])
