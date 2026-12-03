"""Production detection code against slow, obviously-correct references.

``find_collisions``, ``orbits.dominant_attractor`` and the tidal worst-pair
search in ``destruction.apply`` each have a fast form (vectorised numpy, and a
compiled form when numba is present).  The references below are written as
plain Python loops over pairs, straight from each function's docstring, and
compared over many seeded random worlds plus the edge cases that break
vectorised code: touching bodies, coincident positions, n = 1 and 2, and
masses spanning a pebble to a black hole.
"""

import math

import numpy as np
import pytest

from src import collisions, destruction, fastkernels, materials, orbits, units
from src.body import KIND_BLACK_HOLE, KIND_STAR
from src.world import World



@pytest.fixture(autouse=True, params=["compiled", "numpy"])
def kernel_path(request, monkeypatch):
    """Every test here runs against both paths ``fastkernels`` can take."""
    if request.param == "compiled" and not fastkernels.ACTIVE:
        pytest.skip("compiled kernels not loaded")
    if request.param == "numpy":
        monkeypatch.setattr(fastkernels, "ACTIVE", False)
    return request.param


MATS = [m for m in materials.MATERIALS
        if m.key in ("iron", "rock", "rock_ice", "water", "ice", "gas")]


def _random_world(rng, n=None, spread=None, heavy=False):
    """A world of ``n`` bodies with masses spanning many decades.  ``heavy``
    mixes in stars and holes (the mass band decides the kind)."""
    w = World()
    n = int(rng.integers(1, 40)) if n is None else n
    spread = 10 ** rng.uniform(-4, 1) if spread is None else spread
    for _ in range(n):
        mat = MATS[int(rng.integers(len(MATS)))]
        if heavy and rng.random() < 0.3:
            m = 10 ** rng.uniform(-1.5, 2.5)          # stars and holes
        else:
            m = 10 ** rng.uniform(-15, -3)            # pebble to Jupiter
        r = units.radius_from_mass_density(m, mat.density)
        w.add("b", mat, m, r, rng.normal(0, spread, 2), rng.normal(0, 0.02, 2))
    return w


def _ref_collisions(world, prev):
    """Pure-Python swept closest approach over every pair, as the docstring
    of find_collisions describes it.  Returns {(big, small): (s, v_rel, v_impact, b)}."""
    n = world.n
    out = {}
    for i in range(n):
        for j in range(i + 1, n):
            rx = float(prev[j, 0]) - float(prev[i, 0])
            ry = float(prev[j, 1]) - float(prev[i, 1])
            dx = (float(world.pos[j, 0]) - float(prev[j, 0])) \
                - (float(world.pos[i, 0]) - float(prev[i, 0]))
            dy = (float(world.pos[j, 1]) - float(prev[j, 1])) \
                - (float(world.pos[i, 1]) - float(prev[i, 1]))
            dd = dx * dx + dy * dy
            s = -(rx * dx + ry * dy) / dd if dd > 0.0 else 0.0
            s = min(max(s, 0.0), 1.0)
            cx, cy = rx + s * dx, ry + s * dy
            touch = float(world.contact_radius[i]) + float(world.contact_radius[j])
            if not cx * cx + cy * cy < touch * touch:
                continue
            bi, bj = world.bodies[i], world.bodies[j]
            if bi.event_id and bi.event_id == bj.event_id and world.time < bi.no_collide_until:
                continue
            ih, jh = bi.kind == KIND_BLACK_HOLE, bj.kind == KIND_BLACK_HOLE
            if ih != jh:
                big, small = (i, j) if ih else (j, i)
            else:
                big, small = (i, j) if world.mass[i] >= world.mass[j] else (j, i)
            vx = float(world.vel[small, 0] - world.vel[big, 0])
            vy = float(world.vel[small, 1] - world.vel[big, 1])
            v_rel = math.hypot(vx, vy)
            sep = float(world.radius[big]) + float(world.radius[small])
            m = float(world.mass[big]) + float(world.mass[small])
            v_esc = math.sqrt(2.0 * units.G * m / sep) if sep > 0.0 else 0.0
            v_imp = min(math.hypot(v_rel, v_esc), units.C)
            offset = abs(rx * dy - ry * dx) / math.sqrt(dd) if dd > 0.0 else 0.0
            b = min(offset / sep, 1.0) if sep > 0.0 else 0.0
            out[(big, small)] = (s, v_rel, v_imp, b)
    return out


def _check_collisions(world, prev):
    got = collisions.find_collisions(world, prev)
    ref = _ref_collisions(world, prev)
    assert {(c.i, c.j) for c in got} == set(ref)
    assert len(got) == len(ref)
    for c in got:
        want = ref[(c.i, c.j)]
        assert c.s == pytest.approx(want[0], rel=1e-9, abs=1e-12)
        assert c.v_rel == pytest.approx(want[1], rel=1e-9, abs=1e-300)
        assert c.v_impact == pytest.approx(want[2], rel=1e-9)
        assert c.b == pytest.approx(want[3], rel=1e-9, abs=1e-9)
    assert [c.s for c in got] == sorted(c.s for c in got)


@pytest.mark.parametrize("seed", range(20))
def test_find_collisions_matches_pairwise_reference(seed):
    rng = np.random.default_rng(1000 + seed)
    hits = 0
    for _ in range(15):
        w = _random_world(rng, heavy=seed % 3 == 0)
        n = w.n
        # Inflate contact radii so a fair share of pairs actually touch.
        w.contact_radius[:n] = w.radius[:n] * 10 ** rng.uniform(0, 4, n)
        for b in w.bodies:
            if rng.random() < 0.2:                # fragments of one event
                b.event_id = 7
                b.no_collide_until = float(rng.choice([0.0, 1.0]))
        prev = w.pos.copy()
        w.pos[:n] += rng.normal(0, 0.3 * float(np.std(w.pos[:n]) + 1e-6), (n, 2))
        if rng.random() < 0.2:
            w.pos[:n // 2] = prev[:n // 2]
        _check_collisions(w, prev)
        hits += len(_ref_collisions(w, prev))
    assert seed % 3 == 0 or hits > 0


def _pair(p0a, p0b, p1a, p1b, ra=1.0, rb=1.0, ma=1e-6, mb=1e-6):
    w = World()
    rock = materials.get("rock")
    w.add("a", rock, ma, ra, p0a, (0.0, 0.0))
    w.add("b", rock, mb, rb, p0b, (0.0, 0.0))
    prev = w.pos.copy()
    w.pos[0] = p1a
    w.pos[1] = p1b
    return w, prev


@pytest.mark.parametrize("case", [
    # exactly touching (distance == sum of contact radii): not a hit (strict <)
    ((0.0, 0.0), (2.0, 0.0), (0.0, 0.0), (2.0, 0.0)),
    # a hair inside touching
    ((0.0, 0.0), (1.9375, 0.0), (0.0, 0.0), (1.9375, 0.0)),
    # coincident, not moving (dd == 0)
    ((1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (1.0, 1.0)),
    # coincident, moving together (dd == 0)
    ((1.0, 1.0), (1.0, 1.0), (3.0, 1.0), (3.0, 1.0)),
    # pass through each other inside the step (closest approach mid-step)
    ((-8.0, 0.5), (8.0, -0.5), (8.0, 0.5), (-8.0, -0.5)),
    # tunnelling past at speed, miss by more than the radii
    ((-8.0, 4.0), (8.0, -4.0), (8.0, 4.0), (-8.0, -4.0)),
    # closing but still apart at the end of the step (s clipped to 1)
    ((0.0, 0.0), (10.0, 0.0), (0.0, 0.0), (3.0, 0.0)),
])
def test_find_collisions_edge_cases(case):
    w, prev = _pair(*case)
    _check_collisions(w, prev)


def test_find_collisions_one_and_no_body():
    w = World()
    assert collisions.find_collisions(w, w.pos.copy()) == []
    w.add("a", materials.get("rock"), 1e-6, 1e-3, (0.0, 0.0), (0.0, 0.0))
    assert collisions.find_collisions(w, w.pos.copy()) == []


def test_find_collisions_hole_is_always_the_target():
    w, prev = _pair((0.0, 0.0), (0.5, 0.0), (0.0, 0.0), (0.5, 0.0),
                    ma=1.0, mb=200.0)          # b collapses to a hole
    w.contact_radius[:2] = 1.0
    assert w.bodies[1].kind == KIND_BLACK_HOLE
    _check_collisions(w, prev)
    assert collisions.find_collisions(w, prev)[0].i == 1


def _ref_dominant(world, index):
    n = world.n
    if n < 2:
        return None
    mass = [float(m) for m in world.mass[:n]]
    heaviest = max(range(n), key=lambda k: (mass[k], -k))
    if heaviest == index:
        return None
    px, py = world.pos[heaviest]
    best, best_hill = None, math.inf
    for j in range(n):
        if j in (index, heaviest) or not mass[j] > mass[index]:
            continue
        dx = float(world.pos[j, 0] - world.pos[index, 0])
        dy = float(world.pos[j, 1] - world.pos[index, 1])
        r = math.sqrt(dx * dx + dy * dy)
        if r <= 0.0:
            r = math.inf
        a = math.hypot(float(world.pos[j, 0] - px), float(world.pos[j, 1] - py))
        hill = a * (mass[j] / (3.0 * mass[heaviest])) ** (1.0 / 3.0)
        if not r < hill:
            continue
        vx = float(world.vel[j, 0] - world.vel[index, 0])
        vy = float(world.vel[j, 1] - world.vel[index, 1])
        if not 0.5 * (vx * vx + vy * vy) - units.G * (mass[j] + mass[index]) / r < 0.0:
            continue
        if hill < best_hill:
            best, best_hill = j, hill
    return heaviest if best is None else best


def _hierarchical_world(rng):
    """A primary, planets, and moons on bound orbits, so the Hill-sphere and
    boundness branches are actually exercised (a random cloud mostly falls
    back to the heaviest body)."""
    w = World()
    rock = materials.get("rock")
    w.add("sun", materials.get("hydrogen"), 1.0, 0.00465, (0.0, 0.0), (0.0, 0.0))
    for _ in range(int(rng.integers(1, 6))):
        a = 10 ** rng.uniform(-0.5, 1.2)
        th = rng.uniform(0, 2 * math.pi)
        mp = 10 ** rng.uniform(-7, -3)
        p = np.array([a * math.cos(th), a * math.sin(th)])
        v = math.sqrt(units.G / a) * np.array([-math.sin(th), math.cos(th)])
        w.add("p", rock, mp, units.radius_from_mass_density(mp, rock.density), p, v)
        hill = a * (mp / 3.0) ** (1 / 3)
        for _ in range(int(rng.integers(0, 4))):
            am = hill * rng.uniform(0.05, 1.3)
            phi = rng.uniform(0, 2 * math.pi)
            mm = mp * 10 ** rng.uniform(-4, -0.5)
            vm = math.sqrt(units.G * mp / am) * rng.uniform(0.5, 2.0)
            w.add("m", rock, mm, units.radius_from_mass_density(mm, rock.density),
                  p + am * np.array([math.cos(phi), math.sin(phi)]),
                  v + vm * np.array([-math.sin(phi), math.cos(phi)]))
    return w


@pytest.mark.parametrize("seed", range(20))
def test_dominant_attractor_matches_pairwise_reference(seed):
    rng = np.random.default_rng(2000 + seed)
    non_trivial = 0
    for t in range(15):
        w = _hierarchical_world(rng) if t % 2 else _random_world(rng, heavy=True)
        heaviest = int(np.argmax(w.mass[:w.n]))
        for i in range(w.n):
            want = _ref_dominant(w, i)
            assert orbits.dominant_attractor(w, i) == want
            non_trivial += want not in (None, heaviest)
        batch = orbits.dominant_attractors(w)
        single = [orbits.dominant_attractor(w, i) for i in range(w.n)]
        assert batch == single, (
            "dominant_attractors gave %r but dominant_attractor(i) gives %r: the "
            "batch's [i, j] entry must be candidate j seen from body i exactly as "
            "dominant_attractor(i) sees it, on the numpy and compiled paths"
            % (batch, single))
    assert non_trivial > 0


def test_dominant_attractor_edge_cases():
    rock = materials.get("rock")
    w = World()
    w.add("a", rock, 1e-6, 1e-5, (0.0, 0.0), (0.0, 0.0))
    assert orbits.dominant_attractor(w, 0) is None
    w.add("b", rock, 1e-3, 1e-4, (0.0, 0.0), (0.0, 0.0))
    w.add("c", rock, 1e-5, 1e-5, (0.0, 0.0), (0.0, 0.0))
    w.add("d", rock, 1e-4, 1e-5, (1.0, 0.0), (0.0, 0.0))
    for i in range(w.n):
        try:
            with np.errstate(all="raise"):
                got = orbits.dominant_attractor(w, i)
        except FloatingPointError as err:
            raise AssertionError(
                "dominant_attractor(%d) divided by a zero separation (%s): bodies "
                "sitting on each other must have r set to inf before the "
                "Hill/boundness maths, so no numpy warning reaches the log"
                % (i, err)) from None
        assert got == _ref_dominant(w, i)
    assert orbits.dominant_attractors(w) == [_ref_dominant(w, i) for i in range(w.n)]


class _Recorder:
    """A resolver that records which pair destruction.apply chose to shred."""

    def __init__(self):
        self.calls = []

    def tidal_disrupt(self, world, i, k):
        self.calls.append((i, k))


def _ref_worst_tide(world):
    n = world.n
    victims = [i for i in range(n) if world.bodies[i].kind != KIND_BLACK_HOLE]
    attractors = [k for k in range(n)
                  if world.bodies[k].kind in (KIND_STAR, KIND_BLACK_HOLE)]
    worst, wi, wk = 0.0, None, None
    for i in victims:
        if world.time < world.bodies[i].no_collide_until:
            continue
        for k in attractors:
            if k == i:
                continue
            if world.bodies[i].kind == KIND_STAR and world.bodies[k].kind != KIND_BLACK_HOLE:
                continue
            dx = float(world.pos[i, 0] - world.pos[k, 0])
            dy = float(world.pos[i, 1] - world.pos[k, 1])
            d = math.hypot(dx, dy)
            r = float(world.radius[i])
            if d <= 0.0:
                ratio = math.inf
            elif r <= 0.0:
                ratio = 0.0
            else:
                tide = 2.0 * units.G * float(world.mass[k]) * r / d ** 3
                g_self = units.G * float(world.mass[i]) / (r * r)
                r_m = max(r * units.AU_M, 1.0e-3)
                strength = (world.bodies[i].material.toughness * units.QD_STRENGTH_SI
                            * r_m ** units.QD_STRENGTH_EXP / r_m / units.AUD2_TO_MS2)
                holding = g_self + strength
                ratio = tide / holding if holding > 0.0 else math.inf
            if ratio > worst:
                worst, wi, wk = ratio, i, k
    return worst, wi, wk


def _check_tide(world):
    worst, wi, wk = _ref_worst_tide(world)
    rec = _Recorder()
    count, event = destruction.apply(world, rec, 0.0)
    if worst >= 1.0:
        assert rec.calls == [(wi, wk)]
        assert count == 1 and event.outcome == "tidal"
        return True
    assert rec.calls == []
    return False


@pytest.mark.parametrize("seed", range(20))
def test_tidal_worst_pair_matches_pairwise_reference(seed):
    rng = np.random.default_rng(3000 + seed)
    broke = 0
    for _ in range(20):
        # Tight clusters around stars and holes, so tides often win.
        w = _random_world(rng, spread=10 ** rng.uniform(-5, -1), heavy=True)
        for b in w.bodies:
            if rng.random() < 0.15:
                b.no_collide_until = 1.0          # immune fragment
        broke += _check_tide(w)
    assert broke > 0


def test_tidal_worst_pair_edge_cases():
    rock = materials.get("rock")
    w = World()
    w.add("star", materials.get("hydrogen"), 1.0, 0.00465, (0.0, 0.0), (0.0, 0.0))
    assert not _check_tide(w)
    w.add("a", rock, 1e-9, 1e-6, (0.0, 0.0), (0.0, 0.0))
    w.add("b", rock, 1e-9, 1e-6, (0.0, 0.0), (0.0, 0.0))
    assert _check_tide(w)
    w2 = World()
    w2.add("s1", materials.get("hydrogen"), 1.0, 0.00465, (0.0, 0.0), (0.0, 0.0))
    w2.add("s2", materials.get("hydrogen"), 1.0, 0.00465, (0.01, 0.0), (0.0, 0.0))
    assert not _check_tide(w2)
    w2.add("hole", materials.get("rock"), 200.0, 1e-5, (0.0105, 0.0), (0.0, 0.0))
    assert w2.bodies[2].kind == KIND_BLACK_HOLE
    _check_tide(w2)
    # Very different masses: a pebble far from a hole.
    w3 = World()
    w3.add("hole", rock, 200.0, 1e-5, (0.0, 0.0), (0.0, 0.0))
    w3.add("p", rock, 1e-15, 1e-9, (1e-3, 0.0), (0.0, 0.0))
    _check_tide(w3)
