"""Compiled inner kernels for the per-substep physics (numba).

Imported only by ``fastkernels``, from its warm-up thread: importing this
module imports numba, which costs more than the whole physics layer, and
the first call of each kernel compiles it (or loads it from numba's on-disk
cache, ``cache=True``).  Nothing else may import it -- callers go through
``fastkernels.call``, which keeps the numpy path whenever these kernels are
not loaded yet, missing, or have failed.

Each kernel computes exactly what the numpy code it replaces computes, pair by
pair in the same order where order decides anything (the first pair to reach a
maximum, the row-major order of a hit list).  Floating-point sums can differ in
the last bit from numpy's pairwise summation; nothing else does.

Imports numpy and numba, never pygame.
"""

import math

import numpy as np
from numba import njit


def _jit(fn):
    return njit(cache=True, nogil=True)(fn)


@_jit
def gravity(pos, mass, n, out, eps2, g):
    """Fill out[:n] with accelerations; return min over pairs of
    r^3 / (G (m_i + m_j)) from the unsoftened separation (inf if n < 2)."""
    t2min = np.inf
    for i in range(n):
        out[i, 0] = 0.0
        out[i, 1] = 0.0
    for i in range(n):
        xi = pos[i, 0]
        yi = pos[i, 1]
        mi = mass[i]
        ax = 0.0
        ay = 0.0
        for j in range(i + 1, n):
            dx = pos[j, 0] - xi
            dy = pos[j, 1] - yi
            r2raw = dx * dx + dy * dy
            r2 = r2raw + eps2
            inv = 1.0 / (r2 * math.sqrt(r2))
            mj = mass[j]
            ax += mj * inv * dx
            ay += mj * inv * dy
            out[j, 0] -= mi * inv * dx
            out[j, 1] -= mi * inv * dy
            t2 = r2raw * math.sqrt(r2raw) / (g * (mi + mj))
            if t2 < t2min:
                t2min = t2
        out[i, 0] += ax
        out[i, 1] += ay
    for i in range(n):
        out[i, 0] *= g
        out[i, 1] *= g
    return t2min


@_jit
def min_pair_t2(pos, mass, n, g):
    t2min = np.inf
    for i in range(n):
        for j in range(i + 1, n):
            dx = pos[j, 0] - pos[i, 0]
            dy = pos[j, 1] - pos[i, 1]
            rr = dx * dx + dy * dy
            t2 = rr * math.sqrt(rr) / (g * (mass[i] + mass[j]))
            if t2 < t2min:
                t2min = t2
    return t2min


@_jit
def swept_hits(p0, p1, contact, n):
    """Every pair (i < j, row-major) whose swept paths came within the sum of
    contact radii.  Returns (rows, cols, s, dd, rx, ry, dx, dy)."""
    cap = 16
    rows = np.empty(cap, np.int64)
    cols = np.empty(cap, np.int64)
    vals = np.empty((cap, 6), np.float64)
    k = 0
    sx = np.empty(n)
    sy = np.empty(n)
    for i in range(n):
        sx[i] = p1[i, 0] - p0[i, 0]
        sy[i] = p1[i, 1] - p0[i, 1]
    for i in range(n):
        for j in range(i + 1, n):
            rx = p0[j, 0] - p0[i, 0]
            ry = p0[j, 1] - p0[i, 1]
            dx = sx[j] - sx[i]
            dy = sy[j] - sy[i]
            dd = dx * dx + dy * dy
            rd = rx * dx + ry * dy
            s = -rd / dd if dd > 0.0 else 0.0
            if s < 0.0:
                s = 0.0
            elif s > 1.0:
                s = 1.0
            cx = rx + s * dx
            cy = ry + s * dy
            t = contact[i] + contact[j]
            if cx * cx + cy * cy < t * t:
                if k == cap:
                    cap *= 2
                    r2_ = np.empty(cap, np.int64)
                    c2_ = np.empty(cap, np.int64)
                    v2_ = np.empty((cap, 6), np.float64)
                    r2_[:k] = rows[:k]
                    c2_[:k] = cols[:k]
                    v2_[:k] = vals[:k]
                    rows, cols, vals = r2_, c2_, v2_
                rows[k] = i
                cols[k] = j
                vals[k, 0] = s
                vals[k, 1] = dd
                vals[k, 2] = rx
                vals[k, 3] = ry
                vals[k, 4] = dx
                vals[k, 5] = dy
                k += 1
    return rows[:k], cols[:k], vals[:k]


@_jit
def worst_tide(pos, radius, mass, tough, vic, star_victim, att, hole_attr,
               g, au_m, qd_si, qd_exp, aud2):
    """The double loop of destruction.apply, compiled: (ratio, a, b) indexing
    vic/att, or (0.0, -1, -1)."""
    worst = 0.0
    wa = -1
    wb = -1
    for a in range(vic.shape[0]):
        i = vic[a]
        r = radius[i]
        holding = 0.0
        if r > 0.0:
            g_self = g * mass[i] / (r * r)
            r_m = max(r * au_m, 1.0e-3)
            strength = tough[a] * qd_si * r_m ** qd_exp / r_m / aud2
            holding = g_self + strength
        for b in range(att.shape[0]):
            k = att[b]
            if k == i:
                continue
            if star_victim[a] and not hole_attr[b]:
                continue
            rx = pos[i, 0] - pos[k, 0]
            ry = pos[i, 1] - pos[k, 1]
            d = math.hypot(rx, ry)
            if d <= 0.0:
                ratio = np.inf
            elif r <= 0.0:
                ratio = 0.0
            else:
                tide = 2.0 * g * mass[k] * r / d ** 3
                ratio = tide / holding if holding > 0.0 else np.inf
            if ratio > worst:
                worst = ratio
                wa = a
                wb = b
    return worst, wa, wb


@_jit
def nearest_distance(pos, n):
    out = np.full(n, np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            dx = pos[i, 0] - pos[j, 0]
            dy = pos[i, 1] - pos[j, 1]
            d = math.sqrt(dx * dx + dy * dy)
            if d < out[i]:
                out[i] = d
            if d < out[j]:
                out[j] = d
    return out


# --- the whole substep loop ----------------------------------------------------------
#: Exit codes of run_substeps.  EXIT_DONE: reached ``days`` or ``max_steps``.
#: The others mean the last step taken needs Python to finish it -- a burn is
#: due, a non-immune pair touched, or a tide reached its victim's strength --
#: and ``done`` does not yet include that step's dt.
EXIT_DONE = 0
EXIT_BURN = 1
EXIT_HIT = 2
EXIT_TIDE = 3


@_jit
def _any_hit(p0, p1, contact, n, eid, ncu, now, box):
    """True if any non-immune pair's swept paths came within the sum of their
    contact radii.  A swept box per body (grown by its contact radius) rejects
    almost every pair with four comparisons; the exact test is the one
    find_collisions runs."""
    for i in range(n):
        c = contact[i]
        box[i, 0] = min(p0[i, 0], p1[i, 0]) - c
        box[i, 1] = max(p0[i, 0], p1[i, 0]) + c
        box[i, 2] = min(p0[i, 1], p1[i, 1]) - c
        box[i, 3] = max(p0[i, 1], p1[i, 1]) + c
    for i in range(n):
        sxi = p1[i, 0] - p0[i, 0]
        syi = p1[i, 1] - p0[i, 1]
        for j in range(i + 1, n):
            if (box[j, 0] > box[i, 1] or box[i, 0] > box[j, 1]
                    or box[j, 2] > box[i, 3] or box[i, 2] > box[j, 3]):
                continue
            rx = p0[j, 0] - p0[i, 0]
            ry = p0[j, 1] - p0[i, 1]
            dx = (p1[j, 0] - p0[j, 0]) - sxi
            dy = (p1[j, 1] - p0[j, 1]) - syi
            dd = dx * dx + dy * dy
            s = -(rx * dx + ry * dy) / dd if dd > 0.0 else 0.0
            if s < 0.0:
                s = 0.0
            elif s > 1.0:
                s = 1.0
            cx = rx + s * dx
            cy = ry + s * dy
            t = contact[i] + contact[j]
            if cx * cx + cy * cy < t * t:
                if eid[i] != 0 and eid[i] == eid[j] and now < ncu[i]:
                    continue
                return True
    return False


@_jit
def _tide_breaks(pos, radius, mass, tough, vic, star_victim, att, hole_attr,
                 ncu, now, g, au_m, qd_si, qd_exp, aud2):
    """True when destruction.apply would find a ratio >= 1 this substep."""
    for a in range(vic.shape[0]):
        i = vic[a]
        if now < ncu[i]:
            continue
        r = radius[i]
        holding = 0.0
        if r > 0.0:
            g_self = g * mass[i] / (r * r)
            r_m = max(r * au_m, 1.0e-3)
            holding = g_self + tough[a] * qd_si * r_m ** qd_exp / r_m / aud2
        for b in range(att.shape[0]):
            k = att[b]
            if k == i:
                continue
            if star_victim[a] and not hole_attr[b]:
                continue
            rx = pos[i, 0] - pos[k, 0]
            ry = pos[i, 1] - pos[k, 1]
            d = math.hypot(rx, ry)
            if d <= 0.0:
                return True
            if r <= 0.0:
                continue
            if holding <= 0.0:
                return True
            if 2.0 * g * mass[k] * r / d ** 3 / holding >= 1.0:
                return True
    return False


@_jit
def run_substeps(pos, vel, acc, mass, radius, contact, n, now, k, done, days,
                 next_burn, max_steps, prev, t2, eid, ncu, tough, vic, star_victim,
                 att, hole_attr, eps2, g, dt_base, max_k, eta,
                 au_m, qd_si, qd_exp, aud2):
    """Velocity Verlet substeps exactly as Simulation.advance takes them --
    choose_k, step, then the burn / collision / tide checks -- until ``days``
    is reached, ``max_steps`` are taken, or a step needs Python to finish it.

    ``t2`` is the pair minimum at the current positions as the previous call
    returned it, or negative to recompute.

    Returns (steps, now, k, done, exit_code, dt_of_last_step, t2).
    """
    steps = 0
    dt = 0.0
    code = EXIT_DONE
    if t2 < 0.0:
        t2 = min_pair_t2(pos, mass, n, g)
    box = np.empty((n, 4))
    floor = dt_base / 2.0 ** max_k
    while done < days and steps < max_steps:
        # Integrator.choose_k
        dyn = math.sqrt(t2) if n >= 2 else dt_base
        target = max(eta * dyn, floor)
        wanted = int(math.ceil(math.log2(dt_base / target))) if target < dt_base else 0
        wanted = min(max(wanted, 0), max_k)
        if wanted > k:
            k = wanted
        elif wanted < k:
            k = max(wanted, k - 1)
        dt = min(dt_base / 2.0 ** k, days - done)
        for i in range(n):
            prev[i, 0] = pos[i, 0]
            prev[i, 1] = pos[i, 1]
        # Integrator.step
        half = 0.5 * dt
        for i in range(n):
            vel[i, 0] += half * acc[i, 0]
            vel[i, 1] += half * acc[i, 1]
            pos[i, 0] += dt * vel[i, 0]
            pos[i, 1] += dt * vel[i, 1]
        t2 = gravity(pos, mass, n, acc, eps2, g)
        for i in range(n):
            vel[i, 0] += half * acc[i, 0]
            vel[i, 1] += half * acc[i, 1]
        now += dt
        steps += 1
        if now >= next_burn:
            code = EXIT_BURN
            break
        if _any_hit(prev, pos, contact, n, eid, ncu, now, box):
            code = EXIT_HIT
            break
        if vic.shape[0] > 0 and att.shape[0] > 0 and _tide_breaks(
                pos, radius, mass, tough, vic, star_victim, att, hole_attr,
                ncu, now, g, au_m, qd_si, qd_exp, aud2):
            code = EXIT_TIDE
            break
        done += dt
    return steps, now, k, done, code, dt, t2


@_jit
def absorbed_flux(pos, power, n):
    """sum_j power_j / d_ij^2 over j != i with d_ij > 0 -- the flux sum of
    thermal.equilibrium_temperatures, with power_j = T_j^4 R_j^2."""
    out = np.zeros(n)
    for i in range(n):
        acc = 0.0
        for j in range(n):
            if j == i:
                continue
            dx = pos[i, 0] - pos[j, 0]
            dy = pos[i, 1] - pos[j, 1]
            d2 = dx * dx + dy * dy
            if d2 > 0.0:
                acc += power[j] / d2
        out[i] = acc
    return out


@_jit
def dominant_attractors(pos, vel, mass, hill, heaviest, n, g):
    """orbits.dominant_attractor for every body: index, or -1 for None."""
    out = np.empty(n, np.int64)
    for i in range(n):
        if i == heaviest:
            out[i] = -1
            continue
        best = -1
        best_hill = np.inf
        for j in range(n):
            if j == i or j == heaviest or not mass[j] > mass[i]:
                continue
            dx = pos[j, 0] - pos[i, 0]
            dy = pos[j, 1] - pos[i, 1]
            r = math.sqrt(dx * dx + dy * dy)
            if r <= 0.0:
                r = np.inf
            if not r < hill[j]:
                continue
            vx = vel[j, 0] - vel[i, 0]
            vy = vel[j, 1] - vel[i, 1]
            if not (0.5 * (vx * vx + vy * vy) - g * (mass[j] + mass[i]) / r) < 0.0:
                continue
            if hill[j] < best_hill:
                best_hill = hill[j]
                best = j
        out[i] = best if best >= 0 else heaviest
    return out


def warm(should_stop=lambda: False):
    """Compile (or load from cache) every kernel by calling it once on a tiny
    world, with arguments of exactly the types the call sites pass -- so the
    first real call never compiles on the main thread.

    ``should_stop`` is asked before each kernel; when it says so, warm-up
    returns False at once (``fastkernels`` stopping for interpreter exit).
    ``tests/test_fastkernels.py`` checks no kernel gains a second signature.
    """
    cap = 4
    pos = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    vel = np.array([[0.0, 0.0], [0.0, 0.01], [0.0, 0.0], [0.0, 0.0]])
    acc = np.zeros((cap, 2))
    mass = np.array([1.0, 1e-6, 0.0, 0.0])
    radius = np.array([1e-3, 1e-5, 0.0, 0.0])
    contact = radius.copy()
    prev = np.zeros((cap, 2))
    n = 2
    gravity(pos, mass, n, acc, 1e-12, 3e-4)
    if should_stop():
        return False
    min_pair_t2(pos, mass, n, 3e-4)
    if should_stop():
        return False
    swept_hits(prev[:n], pos[:n], contact[:n], n)
    vic = np.array([1], dtype=np.int64)
    att = np.array([0], dtype=np.int64)
    flags = np.array([False], dtype=np.bool_)
    if should_stop():
        return False
    worst_tide(pos, radius, mass, np.array([1.0]), vic, flags, att, flags,
               3e-4, 1.5e11, 1.0, -0.36, 1.0)
    if should_stop():
        return False
    nearest_distance(pos, n)
    if should_stop():
        return False
    absorbed_flux(pos, np.array([1.0, 0.0]), n)
    if should_stop():
        return False
    dominant_attractors(pos, vel, mass, np.array([0.0, 0.1]), 0, n, 3e-4)
    eid = np.zeros(n, dtype=np.int64)
    ncu = np.zeros(n)
    if should_stop():
        return False
    run_substeps(pos, vel, acc, mass, radius, contact, n, 0.0, 3, 0.0, 1e-3,
                 np.inf, 1, prev, -1.0, eid, ncu, np.array([1.0]), vic, flags,
                 att, flags, 1e-12, 3e-4, 0.125, 12, 0.02,
                 1.5e11, 1.0, -0.36, 1.0)
    return True


KERNELS = ("gravity", "swept_hits", "worst_tide", "nearest_distance",
           "run_substeps", "absorbed_flux", "dominant_attractors")
