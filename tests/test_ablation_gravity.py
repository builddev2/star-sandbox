"""Ablation changes a body's mass, and gravity must hear about it at once.

While a body boils, the vapour leaves at the body's own velocity, so the only
momentum the world may lose is what the vapour carries away, ``dm * v``.
Gravity itself exchanges momentum, never creates it.  That holds only if the
accelerations the next step kicks with were computed from the masses the
bodies now have: ablation used to change mass without the refresh every
other change of mass gets, so the star was pulled by the planet's old mass
while the planet's momentum counted its new one, and the pair's total
momentum drifted on every substep the planet boiled.

Property tests (Hypothesis, derandomised so the suite is deterministic).
"""

import math

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src import materials, units
from src.body import KIND_STAR
from src.sim import Simulation
from src.world import World

PROPERTY = settings(derandomize=True, max_examples=25, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])

#: Every substance that boils within half an AU of the Sun.
VOLATILE = ["ice", "water", "gas", "hydrogen"]


def _boiling_world(material, mass, distance):
    world = World(8)
    world.add("Sun", materials.get("hydrogen"), 1.0, units.SUN_RADIUS,
              np.zeros(2), np.zeros(2), kind=KIND_STAR)
    speed = math.sqrt(units.G * (1.0 + mass) / distance)
    world.add("Boiler", materials.get(material), mass,
              units.radius_from_mass_density(mass, materials.get(material).density),
              np.array([distance, 0.0]), np.array([0.0, speed]))
    world.zero_net_momentum()
    return world


def _momentum_leaks(sim, days, calls):
    """Per call: momentum gained beyond what the vapour carried away, over
    the momentum scale of the world; and how much mass boiled in total."""
    world = sim.world
    leaks, boiled = [], 0.0
    for _ in range(calls):
        p0 = world.total_momentum().copy()
        m0 = world.mass[:world.n].copy()
        sim.advance(days, budget_s=math.inf)
        lost = m0 - world.mass[:world.n]
        boiled += float(lost.sum())
        vapour = (lost[:, None] * world.vel[:world.n]).sum(axis=0)
        scale = float((world.mass[:world.n, None] * np.abs(world.vel[:world.n])).sum())
        leaks.append(float(np.hypot(*(world.total_momentum() + vapour - p0))) / scale)
    return leaks, boiled


@PROPERTY
@given(material=st.sampled_from(VOLATILE), mass=st.floats(-9.0, -5.0).map(lambda x: 10 ** x),
       distance=st.floats(0.1, 0.5), days=st.floats(0.002, 0.05))
def test_gravity_conserves_momentum_while_a_body_boils(material, mass, distance, days):
    sim = Simulation(_boiling_world(material, mass, distance))
    leaks, boiled = _momentum_leaks(sim, days, calls=8)
    assert boiled > 0.0, "the test needs a body that actually boils"
    assert max(leaks) < 1e-12, "momentum leaked: %s" % ["%.2g" % x for x in leaks]


def test_a_boiling_ice_world_keeps_the_pair_momentum_balanced():
    """The measured case, one fixed world."""
    sim = Simulation(_boiling_world("ice", 1e-6, 0.2))
    leaks, boiled = _momentum_leaks(sim, 0.01, calls=20)
    assert boiled > 0.0
    assert max(leaks) < 1e-12, "momentum leaked: %s" % ["%.2g" % x for x in leaks]
