import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.render import clip

BOX = (0.0, 0.0, 200.0, 200.0)


@pytest.fixture(scope="module", autouse=True)
def _pygame():
    pygame.init()
    yield
    pygame.quit()


def _cross(a, b, p):
    """Distance from ``p`` to the infinite line through ``a`` and ``b``."""
    (ax, ay), (bx, by), (px, py) = a, b, p
    length = np.hypot(bx - ax, by - ay)
    return abs((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / length


def _inside(p, box=BOX, slack=1e-6):
    return (box[0] - slack <= p[0] <= box[2] + slack
            and box[1] - slack <= p[1] <= box[3] + slack)


def _on_edge(p, box=BOX, slack=1e-6):
    return _inside(p, box, slack) and min(abs(p[0] - box[0]), abs(p[0] - box[2]),
                                          abs(p[1] - box[1]), abs(p[1] - box[3])) <= slack


@pytest.mark.parametrize("a, b, exit_at", [
    ((100.0, 100.0), (50000.0, 100000.0), (150.0, 200.0)),
    ((100.0, 100.0), (100000.0, 3000.0), (200.0, 102.9)),
    ((100.0, 100.0), (-1500.0, -90000.0), (98.2, 0.0)),
])
def test_segment_leaving_the_view_keeps_its_angle(a, b, exit_at):
    found = clip.segment(a, b, BOX)
    assert found is not None
    start, end = found
    assert start == pytest.approx(a)
    assert _cross(a, b, end) < 1e-6, "clipped end left the original line"
    assert _on_edge(end)
    assert end == pytest.approx(exit_at, abs=0.1)


def test_slope_two_segment_does_not_bend_toward_the_corner():
    """The per-axis clamp turned (100,100)->(50000,100000) into a 45 degree
    line aimed at (200,200); the true line leaves through the bottom edge."""
    _start, end = clip.segment((100.0, 100.0), (50000.0, 100000.0), BOX)
    assert end[1] == pytest.approx(200.0)
    assert end[0] == pytest.approx(150.0, abs=0.1)


def test_segment_entering_from_far_off_screen_is_cut_at_the_edge():
    a, b = (-1e9, 100.0), (100.0, 100.0)
    start, end = clip.segment(a, b, BOX)
    assert start == pytest.approx((0.0, 100.0))
    assert end == pytest.approx(b)


def test_segment_crossing_the_view_with_both_ends_off_screen():
    a, b = (-1e6, -1e6 + 50.0), (1e6, 1e6 + 50.0)
    start, end = clip.segment(a, b, BOX)
    for p in (start, end):
        assert _on_edge(p)
        assert _cross(a, b, p) < 1e-3
    assert start == pytest.approx((0.0, 50.0), abs=1e-3)
    assert end == pytest.approx((150.0, 200.0), abs=1e-3)


@pytest.mark.parametrize("a, b", [
    ((-5000.0, 100.0), (-300.0, 120.0)),
    ((300.0, -40000.0), (90000.0, 50.0)),
    ((-1e12, -1e12), (-1e12, 1e12)),
])
def test_segment_wholly_outside_is_dropped(a, b):
    assert clip.segment(a, b, BOX) is None


def test_segment_inside_is_unchanged():
    a, b = (10.5, 20.25), (190.0, 180.0)
    assert clip.segment(a, b, BOX) == (pytest.approx(a), pytest.approx(b))


def test_non_finite_segment_is_dropped():
    assert clip.segment((100.0, 100.0), (np.inf, np.nan), BOX) is None


def test_polyline_inside_is_one_unchanged_run():
    """Bit for bit: 76.97 + (2.3 - 76.97) is not 2.3, and an endpoint one ulp
    under an integer would truncate to the pixel next to it."""
    points = np.array([[76.97, 10.0], [2.3, 190.0], [190.0, 100.0]])
    runs = clip.polyline(points, BOX)
    assert len(runs) == 1
    np.testing.assert_array_equal(runs[0], points)


def test_polyline_cut_keeps_its_visible_vertices_bit_for_bit():
    points = np.array([[76.97, 10.0], [2.3, 190.0], [190.0, 100.0],
                       [50000.0, 100000.0]])
    runs = clip.polyline(points, BOX)
    assert len(runs) == 1
    np.testing.assert_array_equal(runs[0][:3], points[:3])
    assert _on_edge(runs[0][-1])


def test_segment_parallel_to_an_edge_beside_the_view_is_dropped():
    """Upright segment at x = -50: within the box's height, outside its width.
    The polyline as a whole reaches the view, so only the clipper can drop it."""
    points = np.array([[-50.0, 100.0], [-50.0, 150.0], [100.0, 150.0]])
    runs = clip.polyline(points, BOX)
    assert len(runs) == 1
    np.testing.assert_allclose(runs[0], [[0.0, 150.0], [100.0, 150.0]])


def test_polyline_wholly_outside_draws_nothing():
    points = np.array([[-5e4, -5e4], [-4e4, 3e5], [-1e3, 9e4]])
    assert clip.polyline(points, BOX) == []
    assert clip.polyline(points, BOX, closed=True) == []


def _assert_runs_on_original(points, runs, closed):
    """Every drawn segment lies on some original segment and inside the box."""
    points = np.asarray(points, dtype=np.float64)
    segments = list(zip(points[:-1], points[1:]))
    if closed:
        segments.append((points[-1], points[0]))
    for run in runs:
        assert len(run) >= 2
        for p in run:
            assert _inside(p)
        for p, q in zip(run[:-1], run[1:]):
            mid = (p + q) / 2
            assert any(_cross(a, b, p) < 1e-6 and _cross(a, b, q) < 1e-6
                       and _cross(a, b, mid) < 1e-6
                       and min(a[0], b[0]) - 1e-6 <= mid[0] <= max(a[0], b[0]) + 1e-6
                       and min(a[1], b[1]) - 1e-6 <= mid[1] <= max(a[1], b[1]) + 1e-6
                       for a, b in segments), "run segment %s-%s is off the polyline" % (p, q)


def test_polyline_with_unequal_off_screen_vertex_keeps_both_angles():
    points = np.array([[20.0, 100.0], [100.0, 100.0], [50000.0, 100000.0],
                       [180.0, 120.0]])
    runs = clip.polyline(points, BOX)
    _assert_runs_on_original(points, runs, closed=False)
    assert len(runs) == 2
    assert runs[0][-1] == pytest.approx((150.0, 200.0), abs=0.1)
    assert _on_edge(runs[1][0])
    np.testing.assert_allclose(runs[1][-1], points[-1])


def test_closed_polyline_clips_its_closing_segment():
    """The last-to-first segment is part of a closed orbit and must be clipped
    too, not drawn by pygame from a clamped vertex."""
    points = np.array([[50000.0, 100000.0], [100.0, 100.0], [150.0, 60.0]])
    runs = clip.polyline(points, BOX, closed=True)
    _assert_runs_on_original(points, runs, closed=True)
    assert len(runs) == 1, "a closed path broken once is one run across the seam"
    run = runs[0]
    assert _on_edge(run[0]) and _on_edge(run[-1])
    assert any(tuple(p) == pytest.approx((150.0, 200.0), abs=0.1)
               for p in (run[0], run[-1]))


def test_closed_polyline_cut_away_from_its_seam_is_one_piece():
    points = np.array([[100.0, 100.0], [50000.0, 100000.0], [150.0, 60.0]])
    runs = clip.polyline(points, BOX, closed=True)
    _assert_runs_on_original(points, runs, closed=True)
    assert len(runs) == 1
    assert _on_edge(runs[0][0]) and _on_edge(runs[0][-1])
    assert any(np.array_equal(p, points[0]) for p in runs[0][1:-1])


def test_closed_polyline_inside_returns_to_its_start():
    points = np.array([[10.0, 10.0], [190.0, 10.0], [100.0, 190.0]])
    runs = clip.polyline(points, BOX, closed=True)
    assert len(runs) == 1
    np.testing.assert_array_equal(runs[0], np.vstack([points, points[:1]]))


def test_orbit_through_the_view_lies_on_its_samples():
    theta = np.linspace(0.0, 2 * np.pi, 160, endpoint=False)
    points = np.column_stack([100.0 + 3000.0 * np.cos(theta),
                              3050.0 + 3000.0 * np.sin(theta)])
    runs = clip.polyline(points, BOX, closed=True)
    assert len(runs) == 1
    assert _on_edge(runs[0][0]) and _on_edge(runs[0][-1])
    _assert_runs_on_original(points, runs, closed=True)


_coord = st.one_of(st.floats(-300.0, 500.0), st.floats(-1e9, 1e9))


@settings(derandomize=True, max_examples=300, deadline=None)
@given(st.tuples(_coord, _coord), st.tuples(_coord, _coord))
def test_clipped_segment_is_exactly_the_part_inside(a, b):
    """Dense samples along a-b: every one inside the box (with a hair of
    margin) lies between the clipped ends, and the clipped ends are on a-b."""
    if np.hypot(b[0] - a[0], b[1] - a[1]) < 1e-6:
        return
    found = clip.segment(a, b, BOX)
    t = np.linspace(0.0, 1.0, 4001)
    samples = np.array(a) + t[:, None] * (np.array(b) - np.array(a))
    inner = ((samples[:, 0] > BOX[0] + 1e-3) & (samples[:, 0] < BOX[2] - 1e-3)
             & (samples[:, 1] > BOX[1] + 1e-3) & (samples[:, 1] < BOX[3] - 1e-3))
    if found is None:
        assert not inner.any()
        return
    start, end = np.array(found[0]), np.array(found[1])
    assert _inside(start, slack=1e-6) and _inside(end, slack=1e-6)
    scale = max(1.0, abs(a[0]), abs(a[1]), abs(b[0]), abs(b[1]))
    assert _cross(a, b, start) <= 1e-9 * scale
    assert _cross(a, b, end) <= 1e-9 * scale
    direction = np.array(b) - np.array(a)
    lo, hi = sorted(((start - a) @ direction, (end - a) @ direction))
    along = (samples[inner] - a) @ direction
    slack = 1e-9 * scale * np.hypot(*direction)
    assert ((along >= lo - slack) & (along <= hi + slack)).all()


def test_far_point_is_omitted_not_moved_to_the_edge():
    assert clip.point((5e6, 100.0), BOX) is None
    assert clip.point((-40000.0, -40000.0), BOX) is None
    assert clip.point((1e300, np.nan), BOX) is None


def test_point_inside_is_kept():
    assert clip.point((42.7, 199.0), BOX) == (42, 199)


def test_short_arrow_from_far_origin_is_dropped():
    origin = (-1000.0, 100.0)
    tip = (origin[0] + 46.0, origin[1] - 10.0)
    assert clip.segment(origin, tip, BOX) is None


def test_arrow_entering_the_view_is_cut_on_its_true_line():
    origin = (-30.0, 100.0)
    tip = (16.0, 150.0)
    start, end = clip.segment(origin, tip, BOX)
    assert _on_edge(start)
    assert start[0] == pytest.approx(0.0)
    assert _cross(origin, tip, start) < 1e-9
    assert end == pytest.approx(tip)


def test_view_pads_the_surface():
    surface = pygame.Surface((320, 180))
    assert clip.view(surface, pad=3) == (-3, -3, 323, 183)


def _ink_at(surface, x, y, radius=1):
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            if surface.get_at((x + dx, y + dy))[:3] != (0, 0, 0):
                return True
    return False


class _Projector:
    def __init__(self, points):
        self.points = np.asarray(points, dtype=np.float64)

    def world_to_screen_array(self, _points):
        return self.points.copy()


def test_fly_stroke_draws_the_true_angle():
    """End to end through the planned-orbit stroke: ink along the real line out
    of the bottom edge, none along the 45 degree line the clamp produced."""
    from src.app.tools import FlyTool
    surface = pygame.Surface((200, 200))
    camera = _Projector([[100.0, 100.0], [50000.0, 100000.0]])
    FlyTool._stroke(surface, camera, np.zeros((2, 2)), np.zeros(2), False,
                    (255, 255, 255))
    assert _ink_at(surface, 125, 150)
    assert _ink_at(surface, 148, 196)
    assert not _ink_at(surface, 170, 170)
    assert not _ink_at(surface, 195, 195)


NEAR = (400.0, 100.0)
FAR = (NEAR[0] + 49900.0, NEAR[1] + 99900.0)
TRUE_LINE = ((450, 200), (500, 300))
CLAMPED_LINE = ((550, 251), (600, 302))


def _app(tool):
    from src import scenarios
    from src.app.state import AppState
    from src.render.camera import Camera
    from src.render.draw import ViewSettings
    from src.sim import Simulation
    st = AppState(Simulation(world=scenarios.two_body()), Camera(640, 360),
                  ViewSettings())
    st.show_body_list = False
    st.set_tool(tool)
    return st


def _assert_true_angle(surface):
    """Ink where the line from NEAR to FAR really runs, none where the per-axis
    clamp to +-32000 would have aimed it (45 degrees, toward the corner)."""
    for x, y in TRUE_LINE:
        assert _ink_at(surface, x, y), "no ink on the true line at %s" % ((x, y),)
    for x, y in CLAMPED_LINE:
        assert not _ink_at(surface, x, y), "ink on the clamped line at %s" % ((x, y),)


def test_measure_ruler_to_a_far_body_keeps_its_angle():
    from src.app.tools import MeasureTool
    from src.render.pixelfont import PixelFont
    st = _app(MeasureTool)
    world = st.sim.world
    world.pos[1] = st.camera.screen_to_world(*NEAR)
    world.pos[0] = st.camera.screen_to_world(*FAR)
    st.select(world.bodies[1].id)
    st.tool.target_id = world.bodies[0].id
    surface = pygame.Surface((640, 360))
    st.tool.draw_overlay(surface, st, PixelFont(12))
    _assert_true_angle(surface)


def test_launch_aim_preview_leaving_the_view_keeps_its_angle(monkeypatch):
    from src.app import tools
    from src.render.pixelfont import PixelFont
    st = _app(tools.LaunchTool)
    world = st.sim.world
    tool = st.tool
    tool._origin = st.camera.screen_to_world(100.0, 300.0)
    tool._cursor = (60, 330)
    centre = world.pos[tools.LaunchTool._nearest_attractor(world, tool._origin)]
    path = np.array([st.camera.screen_to_world(*NEAR),
                     st.camera.screen_to_world(*FAR)]) - centre
    monkeypatch.setattr(tools.orbits, "conic_points",
                        lambda *args, **kwargs: (path, False))
    surface = pygame.Surface((640, 360))
    tool.draw_overlay(surface, st, PixelFont(12))
    _assert_true_angle(surface)
