"""The black-hole scenario over a fixed span, against a recorded event sequence.

The sequence below was produced by the pure-numpy physics (``main`` at
50dc9c3, before the compiled substep loop existed) with an unlimited budget,
so it pins down what the scenario does independently of machine speed.  Any
faster path -- vectorised, compiled, or the fallback the app uses while the
compiled kernels load -- must reproduce it: the same outcomes, in the same
half-day chunk, leaving the same number of bodies.

35 days covers tidal break-up of the planets, fragment grazes, a fragment
accreted by the hole, and the climb to 48 bodies; at 40 days the pure-numpy
run takes over 10 s, so the span stops here.
"""

import math

import numpy as np

from src import invariants, scenarios
from src.sim import Simulation

CHUNK_DAYS = 0.5
CHUNKS = 70

#: (half-day chunk index, outcome, bodies at the end of that chunk)
REFERENCE = [
    (19, 'tidal', 9), (40, 'tidal', 14), (48, 'tidal', 19), (59, 'tidal', 29),
    (59, 'tidal', 29), (59, 'graze', 29), (59, 'graze', 29), (60, 'graze', 29),
    (60, 'graze', 29), (60, 'graze', 29), (61, 'graze', 29), (61, 'graze', 29),
    (61, 'graze', 29), (62, 'graze', 34), (62, 'graze', 34), (62, 'graze', 34),
    (62, 'tidal', 34), (62, 'graze', 34), (63, 'graze', 39), (63, 'tidal', 39),
    (63, 'graze', 39), (63, 'graze', 39), (64, 'accrete', 38), (65, 'graze', 38),
    (66, 'graze', 43), (66, 'tidal', 43), (66, 'graze', 43), (66, 'graze', 43),
    (67, 'tidal', 48), (67, 'graze', 48), (67, 'graze', 48), (68, 'graze', 48),
]
FINAL_BODIES = 48


def run_black_hole():
    """(event sequence, simulation) for the black-hole scenario over 35 days."""
    sim = Simulation(world=scenarios.black_hole())
    seq = []
    for c in range(CHUNKS):
        assert sim.advance(CHUNK_DAYS, budget_s=math.inf) == CHUNK_DAYS
        seq += [(c, e.outcome, sim.world.n) for e in sim.impacts]
    return seq, sim


def test_black_hole_event_sequence_matches_numpy_reference():
    seq, sim = run_black_hole()
    w = sim.world
    n = w.n
    assert w.time == CHUNKS * CHUNK_DAYS
    assert np.all(np.isfinite(w.pos[:n])) and np.all(np.isfinite(w.vel[:n]))
    assert np.all(np.isfinite(w.mass[:n])) and np.all(np.isfinite(w.temperature[:n]))
    invariants.check_world(w)
    assert seq == REFERENCE
    assert n == FINAL_BODIES
