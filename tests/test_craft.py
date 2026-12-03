"""A craft is a one-way kind, like a black hole."""

import pytest

from src import edits, materials, units
from src.body import KIND_CRAFT
from src.world import World


def _craft(world):
    return world.add("Shuttle", materials.SPACECRAFT, units.EARTH_MASS * 1e-18,
                     units.CRAFT_RADIUS, [1.0, 0.0], [0.0, 0.0],
                     kind=KIND_CRAFT)


def test_a_craft_never_ignites_however_heavy_it_gets():
    world = World()
    body = _craft(world)
    edits.set_mass(world, 0, 5.0)          # five solar masses
    assert body.kind == KIND_CRAFT


def test_metres_per_second_round_trips():
    assert abs(units.to_ms(units.from_ms(7800.0)) - 7800.0) < 1e-6
    # The round trip is x*k/k, which passes for any nonzero k -- including
    # the plausible slip of reaching for AUD_TO_KMS.  So pin the factor
    # against something outside itself: one AU per day, in metres per second,
    # is the AU in metres over the seconds in a day.
    assert abs(units.AUD_TO_MS - units.AU_M / units.SEC_PER_DAY) < 1e-9
    assert abs(units.to_ms(1.0) - 1731456.8368) < 1.0


def test_earth_orbital_speed_is_about_30_km_per_second():
    speed = (units.G / 1.0) ** 0.5
    assert 29000.0 < units.to_ms(speed) < 30000.0


def test_the_spacecraft_material_is_not_reachable_by_cycling():
    assert materials.SPACECRAFT not in materials.MATERIALS
    assert materials.get("spacecraft") is materials.SPACECRAFT


@pytest.mark.parametrize("key", ["singularity", "spacecraft"])
def test_key_only_materials_are_never_cycled_or_density_searched(key):
    """The Throw preset, collapse and the Launch tool ask for these by name;
    the Edit tool cycles MATERIALS and nearest_by_density searches it."""
    why = ("%s must be reachable by key (materials.BY_KEY) but never listed in "
           "materials.MATERIALS, which the Edit tool's material cycle and "
           "nearest_by_density both walk: a rock edited to this density must not "
           "turn into a %s" % (key, key))
    assert key in materials.BY_KEY, why
    material = materials.get(key)
    assert all(m.key != key for m in materials.MATERIALS), why
    assert materials.nearest_by_density(material.density) is not material, why


def test_a_craft_starts_with_an_empty_plan_and_an_empty_tank():
    world = World()
    body = _craft(world)
    assert body.plan == ()
    assert body.fuel_dv == 0.0          # World.add does not fuel; the tool does


def test_the_drawn_stand_in_radius_is_far_larger_than_the_true_hull():
    assert units.craft_apparent_radius() > units.CRAFT_RADIUS * 1000.0
