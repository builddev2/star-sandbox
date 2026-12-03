"""Cut screen-space lines to the view without bending them.

A projected orbit at high zoom has vertices millions of pixels off screen.
Clamping x and y separately moves such a vertex off its line, so the segment
is drawn at the wrong angle, often as a stray diagonal across the view.
Clipping each segment where it crosses the view keeps the angle, drops
segments that never come near, and keeps every coordinate small enough for
``astype(int)`` (which wraps past 2**63) and pygame (which refuses Python ints
past 64 bits, and in pygame-ce 2.5.8 spends up to 1.6 s in ``draw.line`` on
coordinates from 1e9 up).

A box is ``(xmin, ymin, xmax, ymax)`` in pixels.
"""

import numpy as np
import pygame

#: Pixels past the surface edge a clipped line runs, so the antialiased end of
#: a line leaving the view lands outside it, not on the edge row.
PAD = 2


def view(surface, pad=PAD):
    """The surface's box, grown by ``pad`` pixels on every side."""
    width, height = surface.get_size()
    return (-pad, -pad, width + pad, height + pad)


def _clip(starts, ends, box):
    """Liang-Barsky over arrays of segments.

    Returns ``(keep, t0, t1)``: which segments touch the box, and the
    parameters along each where the visible part starts and stops.
    """
    xmin, ymin, xmax, ymax = box
    d = ends - starts
    p = np.stack([-d[:, 0], d[:, 0], -d[:, 1], d[:, 1]])
    q = np.stack([starts[:, 0] - xmin, xmax - starts[:, 0],
                  starts[:, 1] - ymin, ymax - starts[:, 1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = q / p
    parallel = p == 0
    keep = (np.isfinite(starts).all(axis=1) & np.isfinite(ends).all(axis=1)
            & ~(parallel & (q < 0)).any(axis=0))
    t0 = np.where(~parallel & (p < 0), r, 0.0).max(axis=0)
    t1 = np.where(~parallel & (p > 0), r, 1.0).min(axis=0)
    keep &= t0 <= t1
    return keep, t0, t1


def polyline(points, box, closed=False):
    """The visible pieces of a polyline, as ``(k, 2)`` float arrays, k >= 2.

    Each piece is an open polyline on the original path.  A closed polyline
    gets its last-to-first segment clipped like any other, and when it is cut
    the pieces start at a cut, so the seam never splits a piece in two.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return []
    if closed:
        points = np.vstack([points, points[:1]])
    (left, top), (right, bottom) = points.min(axis=0), points.max(axis=0)
    if left >= box[0] and top >= box[1] and right <= box[2] and bottom <= box[3]:
        return [points]
    if right < box[0] or bottom < box[1] or left > box[2] or top > box[3]:
        return []
    starts, ends = points[:-1], points[1:]
    keep, t0, t1 = _clip(starts, ends, box)
    joined = keep & np.roll(keep, 1) & (t0 == 0.0) & (np.roll(t1, 1) == 1.0)
    first = int(np.argmin(joined)) if closed else 0
    order = np.roll(np.arange(len(starts)), -first)
    d = ends - starts
    with np.errstate(invalid="ignore"):
        entry = starts + t0[:, None] * d
        exit_ = np.where((t1 == 1.0)[:, None], ends, starts + t1[:, None] * d)
    kept = order[keep[order]]
    heads = ~joined[kept]
    heads[:1] = True
    cuts = np.flatnonzero(heads)
    stops = np.append(cuts[1:], len(kept))
    return [np.vstack([entry[kept[a]], exit_[kept[a:b]]])
            for a, b in zip(cuts, stops)]


def segment(a, b, box):
    """The visible part of the segment ``a``-``b`` as two (x, y) tuples, or None."""
    runs = polyline([a, b], box)
    if not runs:
        return None
    (ax, ay), (bx, by) = runs[0].tolist()
    return (ax, ay), (bx, by)


def point(p, box):
    """``p`` as integer pixels if it lies in ``box``, else None.

    A marker off screen is omitted, never moved to the edge, where it would
    point at a place the thing is not.
    """
    x, y = float(p[0]), float(p[1])
    if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
        return int(x), int(y)
    return None


def draw_polyline(surface, colour, points, closed=False):
    """``pygame.draw.aalines`` of the visible pieces of ``points``."""
    for run in polyline(points, view(surface), closed):
        pygame.draw.aalines(surface, colour, False, run.astype(int).tolist())


def draw_segment(surface, colour, a, b):
    """``pygame.draw.aaline`` of the visible part of ``a``-``b``; True if drawn."""
    found = segment(a, b, view(surface))
    if found is None:
        return False
    (ax, ay), (bx, by) = found
    pygame.draw.aaline(surface, colour, (int(ax), int(ay)), (int(bx), int(by)))
    return True
