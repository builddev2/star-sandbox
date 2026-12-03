"""Black hole physics: formulas, collapse, collisions and tides.

Pure numpy -- no pygame anywhere in this file, so it exercises the same
layer tests/test_layering.py protects.
"""

import math

import pytest

from src import units


def test_speed_of_light_in_simulation_units():
    """c is derived from the conversion factors, never written down twice."""
    assert units.C == pytest.approx(173.1446326742, abs=1e-9)


def test_schwarzschild_radius_matches_the_textbook_value():
    """2GM/c^2 for one solar mass is 2.953 km."""
    r_s = units.schwarzschild_radius(1.0)
    assert units.to_km(r_s) == pytest.approx(2.95325, rel=1e-5)


def test_schwarzschild_radius_is_linear_in_mass():
    assert units.schwarzschild_radius(10.0) == pytest.approx(
        10.0 * units.schwarzschild_radius(1.0))


def test_escape_velocity_at_the_horizon_is_exactly_c():
    """Falls out of the existing formula with no special case, which is a
    consistency check on the whole unit system."""
    for mass in (1.0, 10.0, 150.0):
        r_s = units.schwarzschild_radius(mass)
        assert units.escape_velocity(mass, r_s) == pytest.approx(units.C, rel=1e-12)


def test_density_scales_as_inverse_mass_squared():
    """Bigger black holes are less dense -- the counterintuitive fact."""
    light = units.density_from_mass_radius(1.0, units.schwarzschild_radius(1.0))
    heavy = units.density_from_mass_radius(100.0, units.schwarzschild_radius(100.0))
    assert heavy / light == pytest.approx(1.0 / 100.0 ** 2, rel=1e-9)


def test_shadow_is_larger_than_the_horizon():
    r_s = units.schwarzschild_radius(10.0)
    assert units.shadow_radius(10.0) == pytest.approx(math.sqrt(27.0) / 2.0 * r_s)
    assert units.shadow_radius(10.0) > r_s


@pytest.mark.parametrize("spin,gm_c2", [
    (0.0, 6.0000),
    (0.5, 4.2330),
    (0.9, 2.3209),
    (0.998, 1.2370),
])
def test_isco_matches_bardeen_press_teukolsky(spin, gm_c2):
    """Prograde Kerr ISCO, in units of GM/c^2 -- which is half of r_s."""
    mass = 7.0
    expected = gm_c2 * 0.5 * units.schwarzschild_radius(mass)
    assert units.isco_radius(mass, spin) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("spin,efficiency", [
    (0.0, 0.0572),
    (0.998, 0.3210),
])
def test_accretion_efficiency_rises_with_spin(spin, efficiency):
    assert units.accretion_efficiency(spin) == pytest.approx(efficiency, abs=5e-4)


def test_hawking_temperature_is_absurdly_cold_for_a_stellar_hole():
    """6e-8 K -- colder than the CMB, so such a hole grows rather than evaporates."""
    assert units.hawking_temperature_k(1.0) == pytest.approx(6.169e-8, rel=1e-3)
    assert units.hawking_temperature_k(10.0) == pytest.approx(6.169e-9, rel=1e-3)


def test_apparent_radius_is_big_enough_to_draw():
    """The horizon is invisible; the apparent radius stands in for the disk.

    A 10 solar mass hole must read at least as large as the Sun does, or it
    draws smaller than a fragment of ejecta.
    """
    assert units.apparent_radius(10.0) > units.SUN_RADIUS
    assert units.apparent_radius(3.0) > units.SUN_RADIUS


def test_black_hole_kind_exists_and_bodies_report_it():
    from src.body import KIND_BLACK_HOLE, Body
    from src import materials
    b = Body(1, "Hole", materials.SINGULARITY, kind=KIND_BLACK_HOLE)
    assert b.kind == KIND_BLACK_HOLE


def test_new_bodies_start_with_no_spin_and_no_disk():
    from src.body import Body
    from src import materials
    b = Body(1, "Earth", materials.get("rock"))
    assert b.spin == 0.0
    assert b.disk == 0.0


def test_singularity_is_reachable_by_key_but_not_cycleable():
    """It must not appear in MATERIALS, or the Edit tool's material cycle and
    nearest_by_density could both land on it."""
    from src import materials
    assert materials.get("singularity") is materials.SINGULARITY
    assert materials.SINGULARITY not in materials.MATERIALS
    assert all(m.key != "singularity" for m in materials.MATERIALS)


def test_nearest_by_density_can_never_return_the_singularity():
    from src import materials
    for density_gcm3 in (0.01, 1.0, 25.0, 1e12):
        chosen = materials.nearest_by_density(units.from_gcm3(density_gcm3))
        assert chosen.key != "singularity"


def test_singularity_never_boils_and_never_shatters():
    from src import materials
    assert materials.SINGULARITY.vapour_temperature_k == math.inf
    assert materials.SINGULARITY.toughness > 1e6


@pytest.fixture
def world_with_sun():
    from src import materials, units as u
    from src.body import KIND_STAR
    from src.world import World
    import numpy as np
    w = World()
    w.add("Sun", materials.get("hydrogen"), 1.0, u.SUN_RADIUS,
          np.zeros(2), np.zeros(2), kind=KIND_STAR)
    return w


def test_collapse_turns_a_star_into_a_black_hole(world_with_sun):
    from src import edits
    from src.body import KIND_BLACK_HOLE
    edits.collapse(world_with_sun, 0)
    body = world_with_sun.bodies[0]
    assert body.kind == KIND_BLACK_HOLE
    assert body.material.key == "singularity"
    assert body.disk > 0.0


def test_collapse_conserves_mass_exactly(world_with_sun):
    """Collapsing the Sun gives a 1 solar mass hole, which nature could not
    make -- but inventing two extra solar masses to respect the TOV limit is
    worse than allowing it."""
    from src import edits
    edits.collapse(world_with_sun, 0)
    assert float(world_with_sun.mass[0]) == pytest.approx(1.0)


def test_collapse_sets_the_radius_to_the_horizon(world_with_sun):
    from src import edits
    edits.collapse(world_with_sun, 0)
    assert float(world_with_sun.radius[0]) == pytest.approx(
        units.schwarzschild_radius(1.0))
    assert float(world_with_sun.contact_radius[0]) == pytest.approx(
        float(world_with_sun.radius[0]))


def test_collapse_clears_the_trail_and_the_rings(world_with_sun):
    from src import edits
    world_with_sun.bodies[0].rings = True
    world_with_sun.bodies[0].trail.maybe_append((1.0, 2.0), None)
    edits.collapse(world_with_sun, 0)
    assert not world_with_sun.bodies[0].rings
    assert world_with_sun.bodies[0].trail.count == 0


def test_collapse_is_idempotent(world_with_sun):
    from src import edits
    edits.collapse(world_with_sun, 0)
    world_with_sun.bodies[0].spin = 0.1
    edits.collapse(world_with_sun, 0)
    assert world_with_sun.bodies[0].spin == 0.1


def test_a_star_scrubbed_past_the_threshold_collapses(world_with_sun):
    from src import edits
    from src.body import KIND_BLACK_HOLE
    edits.set_mass(world_with_sun, 0, units.COLLAPSE_MASS_THRESHOLD)
    assert world_with_sun.bodies[0].kind == KIND_BLACK_HOLE


def test_a_star_below_the_threshold_stays_a_star(world_with_sun):
    from src import edits
    from src.body import KIND_STAR
    edits.set_mass(world_with_sun, 0, units.COLLAPSE_MASS_THRESHOLD * 0.99)
    assert world_with_sun.bodies[0].kind == KIND_STAR


def test_collapse_is_one_way(world_with_sun):
    """Losing mass leaves a smaller black hole, never a star again."""
    from src import edits
    from src.body import KIND_BLACK_HOLE
    edits.collapse(world_with_sun, 0)
    edits.set_mass(world_with_sun, 0, 1e-6)
    assert world_with_sun.bodies[0].kind == KIND_BLACK_HOLE


def test_black_hole_radius_follows_the_horizon_not_the_density(world_with_sun):
    from src import edits
    edits.collapse(world_with_sun, 0)
    edits.set_mass(world_with_sun, 0, 20.0)
    assert float(world_with_sun.radius[0]) == pytest.approx(
        units.schwarzschild_radius(20.0))
    assert float(world_with_sun.contact_radius[0]) == pytest.approx(
        float(world_with_sun.radius[0]))


def test_max_mass_is_the_collapse_threshold():
    from src import edits
    assert edits.MAX_MASS == units.COLLAPSE_MASS_THRESHOLD


def test_spin_scrub_is_clamped_to_the_thorne_limit():
    from src import edits
    assert edits.scrub_spin(0.99, +100) == pytest.approx(units.MAX_SPIN)
    assert edits.scrub_spin(0.01, -100) == 0.0


def test_disk_scrub_is_clamped_to_zero_and_one():
    from src import edits
    assert edits.scrub_disk(0.9, +100) == 1.0
    assert edits.scrub_disk(0.1, -100) == 0.0


def test_edit_fields_depend_on_the_kind(world_with_sun):
    from src import edits
    star = world_with_sun.bodies[0]
    assert edits.edit_fields(star) == ("mass", "density", "material")
    edits.collapse(world_with_sun, 0)
    assert edits.edit_fields(star) == ("mass", "spin", "disk")


def test_cycle_material_refuses_to_touch_a_black_hole(world_with_sun):
    """SINGULARITY is not in MATERIALS, so cycling would raise ValueError."""
    from src import edits
    edits.collapse(world_with_sun, 0)
    edits.cycle_material(world_with_sun, 0, 1)
    assert world_with_sun.bodies[0].material.key == "singularity"


def _pair(hole_mass, other_mass, other_radius, separation, speed):
    """A black hole and one other body, closing head-on."""
    import numpy as np
    from src import edits, materials
    from src.body import KIND_STAR
    from src.world import World
    w = World()
    w.add("Hole", materials.get("hydrogen"), hole_mass, units.SUN_RADIUS,
          np.zeros(2), np.zeros(2), kind=KIND_STAR)
    edits.collapse(w, 0)
    w.add("Other", materials.get("rock"), other_mass, other_radius,
          np.array([separation, 0.0]), np.array([-speed, 0.0]))
    w.contact_radius[:w.n] = w.radius[:w.n]
    return w


def test_a_light_black_hole_takes_the_target_slot_against_a_heavy_star():
    """Without this a 3 solar mass hole is absorbed *by* a 10 solar mass star,
    because find_collisions sorts the pair by mass."""
    import numpy as np
    from src import collisions, edits, materials
    from src.body import KIND_BLACK_HOLE, KIND_STAR
    from src.world import World
    w = World()
    w.add("Hole", materials.get("hydrogen"), 3.0, units.SUN_RADIUS,
          np.zeros(2), np.zeros(2), kind=KIND_STAR)
    edits.collapse(w, 0)
    w.add("Star", materials.get("hydrogen"), 10.0, units.SUN_RADIUS,
          np.array([1e-3, 0.0]), np.zeros(2), kind=KIND_STAR)
    w.contact_radius[:w.n] = np.array([1e-2, 1e-2])
    prev = w.pos.copy()
    hits = collisions.find_collisions(w, prev)
    assert hits, "the pair must be detected as touching"
    assert w.bodies[hits[0].i].kind == KIND_BLACK_HOLE, (
        "find_collisions put the %s in the target slot: a black hole must always "
        "be Collision.i whatever the masses say, or a light hole striking a heavy "
        "star is absorbed by the star" % w.bodies[hits[0].i].kind)


def test_two_black_holes_are_still_ordered_by_mass():
    import numpy as np
    from src import collisions, edits, materials
    from src.body import KIND_STAR
    from src.world import World
    w = World()
    for k, mass in enumerate((3.0, 12.0)):
        w.add("Hole%d" % k, materials.get("hydrogen"), mass, units.SUN_RADIUS,
              np.array([k * 1e-3, 0.0]), np.zeros(2), kind=KIND_STAR)
        edits.collapse(w, k)
    w.contact_radius[:w.n] = np.array([1e-2, 1e-2])
    hits = collisions.find_collisions(w, w.pos.copy())
    assert hits
    assert float(w.mass[hits[0].i]) == pytest.approx(12.0)


def test_impact_speed_never_exceeds_the_speed_of_light():
    """A hole's radius is near zero, so the mutual escape velocity in
    find_collisions runs away and ImpactEvent.energy with it.  A point-like
    projectile already closing at c/2 at the horizon: uncapped, the contact
    speed would be well past c."""
    from src import collisions
    w = _pair(hole_mass=100.0, other_mass=1e-9, other_radius=1e-12,
              separation=1e-6, speed=0.5 * units.C)
    w.contact_radius[:w.n] = 1e-5
    sep = float(w.radius[0] + w.radius[1])
    v_esc = math.sqrt(2.0 * units.G * float(w.mass[0] + w.mass[1]) / sep)
    assert math.hypot(0.5 * units.C, v_esc) > units.C, \
        "test setup: the uncapped contact speed must exceed c"
    hits = collisions.find_collisions(w, w.pos.copy())
    assert hits
    assert hits[0].v_impact <= units.C, (
        "v_impact %.3g exceeds units.C %.3g: find_collisions must clamp the "
        "contact speed to c, or a hole's near-zero horizon sends v_esc and "
        "impact_energy to infinity" % (hits[0].v_impact, units.C))


@pytest.mark.parametrize("b", [0.0, 0.95])
def test_a_black_hole_always_accretes_never_grazes_or_shatters(b):
    """A heavy (mass ratio 0.1), fast hit: against an ordinary star of the
    same mass at b=0.95 this is a graze, so only the horizon rule can make it
    an accretion."""
    from src import collisions
    from src.body import KIND_STAR
    w = _pair(hole_mass=10.0, other_mass=1.0, other_radius=units.SUN_RADIUS,
              separation=1e-3, speed=0.0)
    assert w.mass[1] / w.mass[0] >= collisions.GRAZE_MIN_MASS_RATIO
    c = collisions.Collision(0, 1, 0.5, 0.1 * units.C,
                             v_impact=0.1 * units.C, b=b)
    outcome = collisions.classify(w, c)
    assert outcome == collisions.ACCRETE, (
        "a black hole was classified %s: anything touching a hole must ACCRETE "
        "-- nothing comes back out of a horizon, so no graze and no fragments "
        "(keep the horizon check at the top of collisions.classify)" % outcome)

    if b > 0.9:
        import numpy as np
        from src import materials
        from src.world import World
        star = World()
        star.add("Star", materials.get("hydrogen"), 10.0, units.SUN_RADIUS,
                 np.zeros(2), np.zeros(2), kind=KIND_STAR)
        star.add("Other", materials.get("rock"), 1.0, units.SUN_RADIUS,
                 np.array([1e-3, 0.0]), np.zeros(2))
        assert collisions.classify(star, c) == collisions.GRAZE, \
            "test setup: an ordinary target must graze this hit"


def test_an_energetic_merge_that_collapses_into_a_hole_throws_no_ejecta():
    """100 + 80 M_sun at 1% of c is energetic enough (q_ratio ~0.24, past
    EJECTA_MIN_RATIO) that an ordinary survivor would throw off a crater's
    worth of ejecta; the merged body is a hole, so nothing may leave it."""
    from src import collisions
    from src.body import KIND_BLACK_HOLE
    w = _star_pair(100.0, 80.0)
    c = collisions.Collision(0, 1, 0.5, 0.0, v_impact=0.01 * units.C)
    q_ratio = (collisions.specific_impact_energy(w, c)
               / collisions.threshold_of_target(w, c))
    assert q_ratio >= collisions.EJECTA_MIN_RATIO, \
        "test setup: the impact must be energetic enough to excavate ejecta"
    idx = collisions.CollisionResolver(seed=1).accrete(w, c)
    assert w.bodies[idx].kind == KIND_BLACK_HOLE
    assert w.n == 1, (
        "a merge that collapsed into a black hole threw off %d ejecta: a "
        "horizon excavates no crater -- accrete must return before the ejecta "
        "step when the survivor is a hole" % (w.n - 1))


def test_swallowing_grows_the_horizon(world_with_sun):
    from src import collisions, edits
    from src.integrator import Integrator
    import numpy as np
    w = world_with_sun
    edits.collapse(w, 0)
    w.add("Rock", __import__("src.materials", fromlist=["x"]).get("rock"),
          1.0, units.EARTH_RADIUS, np.array([1e-6, 0.0]), np.zeros(2))
    w.contact_radius[:w.n] = 1e-4
    resolver = collisions.CollisionResolver(seed=1)
    count, event = resolver.resolve(w, Integrator(w.capacity), w.pos.copy())
    assert count == 1
    assert w.n == 1
    assert float(w.radius[0]) == pytest.approx(units.schwarzschild_radius(2.0))
    assert float(w.contact_radius[0]) == pytest.approx(float(w.radius[0]))
    assert event.outcome == collisions.SWALLOW


def test_a_black_hole_stays_a_black_hole_after_eating(world_with_sun):
    from src import collisions, edits, materials
    from src.body import KIND_BLACK_HOLE
    from src.integrator import Integrator
    import numpy as np
    w = world_with_sun
    edits.collapse(w, 0)
    w.add("Rock", materials.get("rock"), 1e-6, units.EARTH_RADIUS,
          np.array([1e-6, 0.0]), np.zeros(2))
    w.contact_radius[:w.n] = 1e-4
    collisions.CollisionResolver(1).resolve(w, Integrator(w.capacity), w.pos.copy())
    assert w.bodies[0].kind == KIND_BLACK_HOLE


def _hole_and_victim(hole_mass, distance, victim_kind=None):
    import numpy as np
    from src import edits, materials
    from src.body import KIND_STAR
    from src.world import World
    w = World()
    w.add("Hole", materials.get("hydrogen"), hole_mass, units.SUN_RADIUS,
          np.zeros(2), np.zeros(2), kind=KIND_STAR)
    edits.collapse(w, 0)
    kwargs = {"kind": victim_kind} if victim_kind else {}
    w.add("Victim", materials.get("rock"), units.EARTH_MASS, units.EARTH_RADIUS,
          np.array([distance, 0.0]), np.zeros(2), **kwargs)
    w.contact_radius[:w.n] = w.radius[:w.n]
    return w


def test_a_black_hole_shreds_a_planet_that_comes_close():
    """Earth's tidal radius from a 10 solar mass hole is 0.00636 AU, some
    32,000 horizon radii out -- a big, slow, visible event."""
    from src import collisions, destruction
    w = _hole_and_victim(10.0, distance=0.003)
    count, event = destruction.apply(w, collisions.CollisionResolver(1), 0.01)
    assert count == 1
    assert event.outcome == "tidal"
    assert w.n > 2


def test_a_planet_safely_outside_the_tidal_radius_survives():
    from src import collisions, destruction
    w = _hole_and_victim(10.0, distance=0.5)
    count, _ = destruction.apply(w, collisions.CollisionResolver(1), 0.01)
    assert count == 0
    assert w.n == 2


def test_a_black_hole_boils_nothing():
    """Hawking radiation from a stellar hole is 6 nanokelvin -- colder than
    the microwave background.  Only the tide destroys anything."""
    from src import collisions, destruction
    w = _hole_and_victim(10.0, distance=0.5)
    before = float(w.mass[1])
    destruction.apply(w, collisions.CollisionResolver(1), 10.0)
    assert float(w.mass[1]) == pytest.approx(before)


def test_a_star_is_shredded_by_a_black_hole():
    """A tidal disruption event -- the most spectacular thing a hole does."""
    import numpy as np
    from src import collisions, destruction, edits, materials
    from src.body import KIND_STAR
    from src.world import World
    w = World()
    w.add("Hole", materials.get("hydrogen"), 50.0, units.SUN_RADIUS,
          np.zeros(2), np.zeros(2), kind=KIND_STAR)
    edits.collapse(w, 0)
    w.add("Star", materials.get("hydrogen"), 1.0, units.SUN_RADIUS,
          np.array([0.005, 0.0]), np.zeros(2), kind=KIND_STAR)
    w.contact_radius[:w.n] = w.radius[:w.n]
    count, event = destruction.apply(w, collisions.CollisionResolver(1), 0.01)
    assert count == 1
    assert event.outcome == "tidal"


def test_a_star_is_not_shredded_by_another_star():
    """Guarded: two ordinary stars would have to be almost touching, and
    letting them shred each other would break every binary scenario."""
    import numpy as np
    from src import collisions, destruction, materials
    from src.body import KIND_STAR
    from src.world import World
    w = World()
    for k in range(2):
        w.add("S%d" % k, materials.get("hydrogen"), 1.0, units.SUN_RADIUS,
              np.array([k * 0.01, 0.0]), np.zeros(2), kind=KIND_STAR)
    w.contact_radius[:w.n] = w.radius[:w.n]
    count, _ = destruction.apply(w, collisions.CollisionResolver(1), 0.01)
    assert count == 0


def test_a_black_hole_is_never_a_victim():
    """Nothing tears a horizon apart -- and the exclusion is in the victim
    list, not merely in the arithmetic.

    A hole's own surface gravity is the largest possible, so the tide on one
    never approaches its strength at any separation (1.7e-15 here).  A purely
    dynamical assertion would therefore pass even with the exclusion deleted,
    which is why this checks the list itself.
    """
    import numpy as np
    from src import collisions, destruction, edits, materials
    from src.body import KIND_STAR
    from src.world import World
    w = World()
    w.add("Big", materials.get("hydrogen"), 100.0, units.SUN_RADIUS,
          np.zeros(2), np.zeros(2), kind=KIND_STAR)
    w.add("Hole", materials.get("hydrogen"), 3.0, units.SUN_RADIUS,
          np.array([0.02, 0.0]), np.zeros(2), kind=KIND_STAR)
    edits.collapse(w, 1)
    w.contact_radius[:w.n] = w.radius[:w.n]

    victims, attractors = destruction._bodies_and_attractors(w)
    assert 1 not in victims, "a black hole must never be a victim"
    assert 1 in attractors, "but it must still raise tides"

    # Radiating nothing is thermal.py's business now, not destruction.py's: a
    # hole is pinned to its Hawking temperature, which for three solar masses
    # is twenty billionths of a kelvin -- colder than the background it sits in.
    from src import thermal
    assert thermal.pinned_temperature(w, 1) < units.CMB_TEMPERATURE_K

    count, _ = destruction.apply(w, collisions.CollisionResolver(1), 0.01)
    assert count == 0
    assert w.n == 2


def _star_pair(m1, m2):
    """Two ordinary stars, dense enough to merge without triggering a graze
    or a shatter classification -- the test only cares what merge() does."""
    import numpy as np
    from src import materials
    from src.body import KIND_STAR
    from src.world import World
    w = World()
    r1 = units.SUN_RADIUS * (m1 / 1.0) ** (1.0 / 3.0)
    r2 = units.SUN_RADIUS * (m2 / 1.0) ** (1.0 / 3.0)
    w.add("A", materials.get("hydrogen"), m1, r1, np.zeros(2), np.zeros(2),
          kind=KIND_STAR)
    w.add("B", materials.get("hydrogen"), m2, r2, np.array([r1 + r2, 0.0]),
          np.zeros(2), kind=KIND_STAR)
    return w


def test_merging_past_the_collapse_threshold_makes_a_black_hole_not_a_star():
    """merge(100 + 80 Msun) must collapse, not ignite a 180 Msun star --
    nature has no such thing, and kinds.assign already enforces this
    on the mass-scrub path.  Fails red against current collisions.py, which
    only checks STAR_MASS_THRESHOLD and produces kind == KIND_STAR."""
    from src import collisions
    from src.body import KIND_BLACK_HOLE
    world = _star_pair(100.0, 80.0)
    total = world.mass[0] + world.mass[1]
    idx = collisions.merge(world, collisions.Collision(0, 1, 0.5, 0.0))
    assert world.bodies[idx].kind == KIND_BLACK_HOLE
    assert float(world.radius[idx]) == pytest.approx(
        units.schwarzschild_radius(float(total)))
    assert float(world.contact_radius[idx]) == pytest.approx(float(world.radius[idx]))


def test_merge_below_the_collapse_threshold_still_makes_a_star():
    """A merge that crosses STAR_MASS_THRESHOLD but stays under
    COLLAPSE_MASS_THRESHOLD must still ignite an ordinary star -- guards
    against an over-broad fix that routes every merge through collapse."""
    from src import collisions
    from src.body import KIND_STAR
    world = _star_pair(60.0, 60.0)
    idx = collisions.merge(world, collisions.Collision(0, 1, 0.5, 0.0))
    assert world.mass[idx] == pytest.approx(120.0)
    assert world.mass[idx] < units.COLLAPSE_MASS_THRESHOLD
    assert world.bodies[idx].kind == KIND_STAR


def test_collapsing_merge_conserves_mass_exactly():
    from src import collisions
    world = _star_pair(100.0, 80.0)
    m0 = world.masses.sum()
    idx = collisions.merge(world, collisions.Collision(0, 1, 0.5, 0.0))
    assert world.n == 1
    assert world.mass[idx] == pytest.approx(180.0, rel=1e-15)
    assert world.masses.sum() == pytest.approx(m0, rel=1e-15)
