import numpy as np
import pytest

from src import scenarios, units
from src.integrator import DT_BASE, Integrator


def _run(world, days, integrator=None):
    integrator = integrator or Integrator(world.capacity)
    integrator.refresh(world)
    done = 0.0
    while done < days:
        integrator.choose_k(world)
        dt = min(integrator.dt, days - done)
        integrator.step(world, dt)
        done += dt
    return integrator


def test_two_body_conserves_energy_over_100_orbits():
    """Velocity Verlet exists to stop planets spiralling in.  This is that test."""
    world = scenarios.two_body(separation=1.0, secondary_mass=units.EARTH_MASS)
    integrator = Integrator(world.capacity)
    integrator.refresh(world)
    e0 = world.total_energy()
    _run(world, 100 * units.DAYS_PER_YEAR, integrator)
    drift = abs((world.total_energy() - e0) / e0)
    assert drift < 1e-6, "energy drift %.3g" % drift


def test_earth_returns_to_its_start_after_one_year():
    world = scenarios.solar_system(moons=False)
    names = [b.name for b in world.bodies]
    earth = names.index("Earth")
    start = world.pos[earth].copy()
    _run(world, units.DAYS_PER_YEAR)
    offset = np.linalg.norm(world.pos[earth] - start)
    # 0.5% of the orbit's circumference.
    assert offset < 0.005 * 2 * np.pi, "Earth missed its start by %.4f AU" % offset


def test_neptune_year_is_165_years():
    from src import orbits
    world = scenarios.solar_system(moons=False)
    names = [b.name for b in world.bodies]
    nep = names.index("Neptune")
    sun = names.index("Sun")
    mu = units.G * (world.mass[sun] + world.mass[nep])
    el = orbits.elements_from_state(
        mu, world.pos[nep] - world.pos[sun], world.vel[nep] - world.vel[sun])
    years = el["period"] / units.DAYS_PER_YEAR
    assert years == pytest.approx(164.8, rel=0.005)


def test_choose_k_refines_at_once_and_coarsens_one_notch_at_a_time():
    """Refining is never rate-limited (a too-long step lets a tight pair leap
    through itself); coarsening is, so the level cannot chatter."""
    world = scenarios.solar_system(moons=True)
    integrator = Integrator(world.capacity)
    integrator.refresh(world)
    fine = integrator.choose_k(world)
    assert fine > 3 + 1, (
        "choose_k reached only k=%d in one call: refinement must jump straight to "
        "the level the tightest pair needs (never rate-limited), or a step longer "
        "than its dynamical time lets the pair leap through itself" % fine)
    assert integrator.choose_k(world) == fine, "the first call already reached the level the moons want"

    planets = scenarios.solar_system(moons=False)
    previous = fine
    for _ in range(20):
        k = integrator.choose_k(planets)
        assert previous - 1 <= k <= previous, (
            "choose_k coarsened from %d to %d: coarsening moves one notch per call "
            "so the level cannot chatter" % (previous, k))
        previous = k
    assert previous < fine - 1, "the planets alone must want a coarser step"
    assert integrator.choose_k(planets) == previous, "and it settles there"


def test_cached_dynamical_time_matches_a_fresh_computation():
    """accelerations() caches the minimum pair t^2 so dynamical_time need not
    rebuild the r^2 matrix; the cached value must be the one dynamical_time
    would compute (unsoftened r^2), and a cache from other positions must be
    ignored."""
    world = scenarios.solar_system(moons=True)
    integrator = Integrator(world.capacity)
    integrator.refresh(world)
    assert integrator._t2_cache is not None, "test setup: refresh must fill the cache"
    cached = integrator.dynamical_time(world)
    fresh = Integrator(world.capacity).dynamical_time(world)
    assert cached == pytest.approx(fresh, rel=1e-12), (
        "cached dynamical time %.9g != recomputed %.9g: accelerations() must "
        "cache t^2 = r^3 / (G (m_i + m_j)) from the unsoftened r^2, exactly as "
        "dynamical_time computes it" % (cached, fresh))

    tightest = int(np.argmin(world.mass[:world.n]))
    world.pos[tightest] = world.pos[0] + np.array([0.0, 1e-3])
    moved = integrator.dynamical_time(world)
    fresh = Integrator(world.capacity).dynamical_time(world)
    assert moved == pytest.approx(fresh, rel=1e-12), (
        "dynamical time %.9g after a body moved, recomputed %.9g: dynamical_time "
        "must validate the cache by value (positions and masses) and never "
        "trust one built from other positions" % (moved, fresh))


def test_timestep_is_always_a_power_of_two_fraction():
    world = scenarios.solar_system()
    integrator = Integrator(world.capacity)
    integrator.refresh(world)
    integrator.choose_k(world)
    ratio = DT_BASE / integrator.dt
    assert ratio == pytest.approx(round(ratio))
    assert (round(ratio) & (round(ratio) - 1)) == 0


def test_momentum_is_conserved_by_stepping():
    world = scenarios.solar_system(moons=False)
    p0 = world.total_momentum().copy()
    _run(world, 500.0)
    assert np.allclose(world.total_momentum(), p0, atol=1e-14)
