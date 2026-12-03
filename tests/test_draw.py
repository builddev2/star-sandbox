import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest


def _ink(surface, background):
    """Count pixels that are not the background.

    average_color is useless here: a few hundred thin trail pixels across a
    640x400 surface move the mean by less than one unit and round away.
    """
    width, height = surface.get_size()
    return sum(1
               for x in range(width)
               for y in range(height)
               if surface.get_at((x, y))[:3] != background[:3])


def _stars(surface):
    """Count pixels bright enough to be a star, not the Milky Way haze.

    The haze tops out at ~36 per channel (``HAZE_BRIGHTNESS``); gating at 60
    excludes it, so this only counts pixels a star actually touched -- unlike
    ``_ink`` against ``palette.SPACE``, which the haze alone can satisfy.
    """
    width, height = surface.get_size()
    return sum(1
               for x in range(width)
               for y in range(height)
               if max(surface.get_at((x, y))[:3]) > 60)


@pytest.fixture(scope="module", autouse=True)
def _pygame():
    pygame.init()
    pygame.display.set_mode((320, 200))
    yield
    pygame.quit()


@pytest.fixture
def parts():
    from src.render.camera import Camera
    from src.render.draw import ViewSettings, WorldRenderer
    from src.render.pixelfont import PixelFont
    from src.render.sprites import SpriteCache
    from src.sim import Simulation
    surface = pygame.Surface((640, 400))
    return {
        "surface": surface,
        "sim": Simulation(),
        "camera": Camera(640, 400),
        "renderer": WorldRenderer(SpriteCache(limit=256), PixelFont(14)),
        "view": ViewSettings(),
    }


def test_lighting_points_from_the_sun():
    """Bodies shade away from the star, so the angle must point sunward."""
    from src.render.draw import nearest_star_angle
    from src.sim import Simulation
    sim = Simulation()
    world = sim.world
    names = [b.name for b in world.bodies]
    sun, earth = names.index("Sun"), names.index("Earth")
    angle = nearest_star_angle(world, earth)
    rel = world.pos[sun] - world.pos[earth]
    assert angle == pytest.approx(math.atan2(rel[1], rel[0]))


def test_lighting_of_a_lone_body_does_not_crash():
    from src import materials, units
    from src.render.draw import nearest_star_angle
    from src.world import World
    world = World()
    world.add("lonely", materials.get("rock"), units.EARTH_MASS,
              units.EARTH_RADIUS, np.zeros(2), np.zeros(2))
    assert isinstance(nearest_star_angle(world, 0), float)


def test_drawing_the_solar_system_marks_the_surface(parts):
    from src.render import palette
    parts["surface"].fill(palette.SPACE)
    parts["renderer"].draw(parts["surface"], parts["sim"], parts["camera"],
                           parts["view"])
    # Pixel count, not average colour: a dozen small discs on a 640x400 surface
    # move the mean by less than one unit and round straight back to the
    # background, which is how this test passed a solid-white blown-out Sun.
    assert _ink(parts["surface"], palette.SPACE) > 500


def test_drawing_an_empty_world_does_not_crash(parts):
    parts["sim"].world.clear()
    parts["renderer"].draw(parts["surface"], parts["sim"], parts["camera"],
                           parts["view"])


def test_bodies_far_off_screen_are_skipped(parts):
    """Culling is what keeps a 200-body world cheap when zoomed in."""
    parts["camera"].centre = np.array([1e6, 1e6])
    before = len(parts["renderer"].cache)
    parts["renderer"].draw(parts["surface"], parts["sim"], parts["camera"],
                           parts["view"])
    assert len(parts["renderer"].cache) == before, "off-screen bodies were rendered"


def test_trails_can_be_switched_off(parts):
    """Turning trails off removes their ink.  150 simulated days, unbudgeted,
    so there is always a trail to remove however slow the machine is."""
    from src.render import palette
    for _ in range(30):
        parts["sim"].advance(5.0, budget_s=math.inf)
        parts["sim"].update_trails()

    def ink_with(show):
        parts["view"].show_trails = show
        parts["surface"].fill(palette.SPACE)
        parts["renderer"].draw(parts["surface"], parts["sim"], parts["camera"],
                               parts["view"])
        return _ink(parts["surface"], palette.SPACE)

    assert ink_with(True) > ink_with(False)


def test_selection_ring_changes_the_picture(parts):
    from src.render import palette
    earth = next(b for b in parts["sim"].world.bodies if b.name == "Earth")
    parts["surface"].fill(palette.SPACE)
    parts["renderer"].draw(parts["surface"], parts["sim"], parts["camera"],
                           parts["view"])
    plain = pygame.image.tostring(parts["surface"], "RGB")

    parts["surface"].fill(palette.SPACE)
    parts["renderer"].draw(parts["surface"], parts["sim"], parts["camera"],
                           parts["view"], selected_id=earth.id)
    selected = pygame.image.tostring(parts["surface"], "RGB")

    assert plain != selected


def test_selecting_a_dead_body_id_is_harmless(parts):
    parts["renderer"].draw(parts["surface"], parts["sim"], parts["camera"],
                           parts["view"], selected_id=999999)


def test_real_size_mode_draws_far_less_ink(parts):
    """Collapsing everything to dots must visibly empty the screen."""
    from src.render import palette

    def ink():
        parts["surface"].fill(palette.SPACE)
        parts["renderer"].draw(parts["surface"], parts["sim"], parts["camera"],
                               parts["view"])
        return _ink(parts["surface"], palette.SPACE)

    parts["view"].show_trails = False
    parts["view"].show_labels = False
    full = ink()
    parts["view"].real_size = True
    dots = ink()
    assert dots < full


def test_starfield_draws_stars():
    from src.render import palette
    from src.render.camera import Camera
    from src.render.starfield import Starfield
    surface = pygame.Surface((320, 200))
    surface.fill(palette.SPACE)
    Starfield(320, 200, count=200).draw(surface, Camera(320, 200))
    assert _stars(surface) > 150


def test_starfield_wraps_seamlessly_when_panning():
    """The sky tiles modulo the screen, so panning any distance keeps the same
    number of stars visible rather than sliding them off the edge, and the
    visible pixels must be the sky rolled by the parallax shift -- not merely
    some other blit of it."""
    from src.render import palette
    from src.render.camera import Camera
    from src.render.starfield import PARALLAX, Starfield
    field = Starfield(320, 200, count=200)
    counts = []
    cam = Camera(320, 200)
    for pan in ((0, 0), (500, 0), (0, 700), (5000, -3000), (50000, 12345)):
        cam.centre[0], cam.centre[1] = pan
        surface = pygame.Surface((320, 200))
        surface.fill(palette.SPACE)
        field.draw(surface, cam)
        counts.append(_stars(surface))

        shift = cam.centre * cam.zoom * PARALLAX
        expected = np.roll(np.roll(pygame.surfarray.array3d(field.sky), -int(shift[0]), axis=0),
                           int(shift[1]), axis=1)
        assert np.array_equal(pygame.surfarray.array3d(surface), expected)
    assert min(counts) > 150, counts


def test_the_haze_has_no_seam_where_it_wraps():
    """The haze's own left/right and top/bottom edges must match, not merely
    the roll mechanics ``test_starfield_wraps_seamlessly_when_panning``
    pins.  That test rolls the *same* texture and compares ``draw()``
    against its own roll, so it would pass even if the texture's own edges
    did not agree -- which is exactly what a linear "distance from a
    diagonal line" haze produces: real bug, caught by eye at a normal
    zoomed-in camera position (e.g. framing a planet), confirmed here by
    reading the sky surface directly rather than through the roll it is
    always compared against.

    ``count=0`` isolates the haze from the stars: a lone star near one edge
    with no mirror at the other is expected statistical noise, not a seam,
    and would otherwise swamp the tight tolerance a real haze mismatch needs."""
    from src.render.starfield import Starfield
    sky = Starfield(640, 360, count=0).sky
    arr = pygame.surfarray.array3d(sky).astype(int)
    left, right = arr[0, :, :], arr[-1, :, :]
    top, bottom = arr[:, 0, :], arr[:, -1, :]
    assert np.abs(left - right).max() <= 2, "left edge does not match right edge"
    assert np.abs(top - bottom).max() <= 2, "top edge does not match bottom edge"


def test_starfield_is_deterministic():
    from src.render.camera import Camera
    from src.render.starfield import Starfield
    a, b = pygame.Surface((320, 200)), pygame.Surface((320, 200))
    cam = Camera(320, 200)
    Starfield(320, 200, seed=42).draw(a, cam)
    Starfield(320, 200, seed=42).draw(b, cam)
    assert pygame.image.tostring(a, "RGB") == pygame.image.tostring(b, "RGB")


def test_the_sky_is_prerendered_at_the_buffer_size():
    from src.render.starfield import Starfield
    field = Starfield(640, 360)
    assert field.sky.get_size() == (640, 360)


def test_the_star_count_scales_with_the_area_between_a_floor_and_a_cap():
    from src.render.starfield import MAX_STARS, MIN_STARS, star_count
    assert star_count(640, 360) == 300
    assert star_count(1280, 720) == 1200
    assert star_count(64, 36) == MIN_STARS
    assert star_count(6000, 4000) == MAX_STARS


def test_stars_come_in_more_than_one_colour_and_brightness():
    from src.render import palette
    from src.render.camera import Camera
    from src.render.starfield import Starfield
    surface = pygame.Surface((320, 200))
    surface.fill(palette.SPACE)
    Starfield(320, 200, count=300).draw(surface, Camera(320, 200))
    colours = {surface.get_at((x, y))[:3] for x in range(320) for y in range(200)}
    bright = [c for c in colours if max(c) > 200]
    dim = [c for c in colours if 60 < max(c) < 150]
    warm = [c for c in colours if c[0] > c[2] + 20 and max(c) > 60]
    cool = [c for c in colours if c[2] > c[0] + 20 and max(c) > 60]
    assert bright, "no bright star"
    assert dim, "no dim star"
    assert warm and cool, "a real sky has both red and blue stars"


def test_the_haze_lifts_the_background_above_pure_space():
    """The Milky Way band: somewhere the sky is faintly lighter than SPACE
    without being a star."""
    from src.render import palette
    from src.render.starfield import Starfield
    sky = Starfield(320, 200).sky
    faint = sum(1 for x in range(0, 320, 2) for y in range(0, 200, 2)
                if palette.SPACE[0] < sky.get_at((x, y))[0] < palette.SPACE[0] + 30)
    assert faint > 500


def test_drawing_at_maximum_zoom_does_not_try_to_allocate_the_universe(parts):
    """Holding the scroll wheel reaches 1e12 px/AU, where the Sun's drawn radius
    is 4.6e9 pixels.  Allocating that sprite is an outright crash."""
    parts["camera"].zoom_by(400)
    assert parts["camera"].zoom > 1e10
    parts["renderer"].draw(parts["surface"], parts["sim"], parts["camera"],
                           parts["view"], selected_id=parts["sim"].world.bodies[0].id)


def test_drawing_at_minimum_zoom_is_also_safe(parts):
    parts["camera"].zoom_by(-400)
    parts["renderer"].draw(parts["surface"], parts["sim"], parts["camera"],
                           parts["view"])


def test_a_body_larger_than_the_screen_still_draws(parts):
    """Editing can make a planet enormous; that must not crash the renderer."""
    from src import edits, units
    world = parts["sim"].world
    edits.set_mass(world, 3, 40.0)
    edits.set_density(world, 3, units.from_gcm3(0.05))
    parts["renderer"].draw(parts["surface"], parts["sim"], parts["camera"],
                           parts["view"])


def _craft_world():
    from src import materials, units
    from src.body import KIND_CRAFT
    from src.world import World
    world = World()
    world.add("Sun", materials.get("hydrogen"), 1.0, units.SUN_RADIUS,
              np.zeros(2), np.zeros(2), kind="star")
    world.add("Shuttle", materials.SPACECRAFT, units.EARTH_MASS * 1e-18,
              units.CRAFT_RADIUS, np.array([1.0, 0.0]),
              np.array([0.0, 0.017]), kind=KIND_CRAFT)
    return world


def _craft_ink(height):
    """Opaque pixels a craft paints, rendered into a buffer `height` tall."""
    from src.render.camera import Camera
    from src.render.draw import ViewSettings, WorldRenderer
    from src.render.pixelfont import PixelFont
    from src.render.sprites import SpriteCache
    from src.sim import Simulation

    world = _craft_world()
    width = int(height * 16 / 9)
    camera = Camera(width, height, au_across=4.0)
    surface = pygame.Surface((width, height))
    surface.fill((0, 0, 0))
    renderer = WorldRenderer(SpriteCache(), PixelFont(12))
    view = ViewSettings(show_trails=False, show_labels=False)
    renderer.draw(surface, Simulation(world=world), camera, view)
    # Count only the craft's half of the frame, so the Sun is not included.
    craft_x, craft_y = camera.world_to_screen(world.pos[1])
    box = pygame.Rect(int(craft_x) - 60, int(craft_y) - 60, 120, 120)
    box = box.clip(surface.get_rect())
    return sum(1 for x in range(box.left, box.right)
               for y in range(box.top, box.bottom)
               if surface.get_at((x, y))[:3] != (0, 0, 0))


def _craft_colours(height):
    """Every exact colour painted where the craft is, at buffer `height`."""
    from src.render.camera import Camera
    from src.render.draw import ViewSettings, WorldRenderer
    from src.render.pixelfont import PixelFont
    from src.render.sprites import SpriteCache
    from src.sim import Simulation

    world = _craft_world()
    width = int(height * 16 / 9)
    camera = Camera(width, height, au_across=4.0)
    surface = pygame.Surface((width, height))
    surface.fill((0, 0, 0))
    renderer = WorldRenderer(SpriteCache(), PixelFont(12))
    view = ViewSettings(show_trails=False, show_labels=False)
    renderer.draw(surface, Simulation(world=world), camera, view)
    craft_x, craft_y = camera.world_to_screen(world.pos[1])
    box = pygame.Rect(int(craft_x) - 60, int(craft_y) - 60, 120, 120)
    box = box.clip(surface.get_rect())
    return {surface.get_at((x, y))[:3]
            for x in range(box.left, box.right)
            for y in range(box.top, box.bottom)}


def test_a_craft_is_drawn_as_a_shuttle_not_as_a_generic_sphere():
    """Deleting the craft branch in draw.py does not stop a craft being
    drawn -- it falls through to the ordinary material-sphere path, so
    counting pixels proves nothing.  The thermal tile does: it is a colour
    only the shuttle sprite paints."""
    from src.render.sprites import _CRAFT_TILE
    assert _craft_ink(360) > 0
    assert _CRAFT_TILE in _craft_colours(720)


def test_the_craft_render_floor_scales_with_the_buffer():
    """CRAFT_MIN_PX is a pixel constant, and every pixel constant in this
    project scales by internal_height / REF_HEIGHT.  A bare unscaled count
    used to pass, because nothing rendered a craft in a test at all."""
    small = _craft_ink(360)
    large = _craft_ink(1080)
    assert large > small * 2, "craft did not grow with the buffer (%d -> %d)" % (small, large)


def test_a_sub_pixel_body_is_a_sprite_not_a_set_at(parts):
    """The shader draws a soft dot at any size; the old single-pixel branch
    would leave the disc aliased at exactly the zoom where most bodies live."""
    renderer, camera, view = parts["renderer"], parts["camera"], parts["view"]
    renderer.cache.clear()
    camera.log_zoom = math.log(1e-3)      # everything is far under a pixel true size
    view.real_size = True                 # so the floor does not rescue them
    renderer.draw(parts["surface"], parts["sim"], camera, view)
    assert len(renderer.cache) > 0


def test_trails_are_antialiased(parts):
    """A diagonal trail must blend into the background, not merely step
    between flat fade-chunk colours.

    Isolated to one body: with ``TRAIL_CHUNKS`` flat colours the ceiling is
    eight, whatever the trail's shape, so a second body's own eight distinct
    colours cannot paper over a still-aliased line the way counting every
    body at once would.

    Eighty simulated days, unbudgeted: with the default 12 ms frame budget a
    slow or loaded machine recorded too few trail points for the line to
    show more than eight colours, and the test failed (8 > 8).
    """
    from src.render import palette
    surface, sim, camera = parts["surface"], parts["sim"], parts["camera"]
    for _ in range(40):
        sim.advance(2.0, budget_s=math.inf)
        sim.update_trails()
    earth = next(b for b in sim.world.bodies if b.name == "Earth")

    class _OneBodyWorld:
        n = 1
        bodies = [earth]

    surface.fill(palette.SPACE)
    parts["renderer"]._draw_trails(surface, _OneBodyWorld(), camera,
                                   surface.get_width(), surface.get_height())
    colours = {surface.get_at((x, y))[:3] for x in range(surface.get_width())
               for y in range(surface.get_height())}
    colours.discard(palette.SPACE)
    assert len(colours) > 8, "a flat aliased line gives at most the 8 fade-chunk colours"


def _craft_pixels(height, fill=(0, 0, 0), real_size=False):
    """Every pixel around the craft, drawn over ``fill`` at buffer ``height``."""
    from src.render.camera import Camera
    from src.render.draw import ViewSettings, WorldRenderer
    from src.render.pixelfont import PixelFont
    from src.render.sprites import SpriteCache
    from src.sim import Simulation

    world = _craft_world()
    width = int(height * 16 / 9)
    camera = Camera(width, height, au_across=4.0)
    surface = pygame.Surface((width, height))
    surface.fill(fill)
    view = ViewSettings(show_trails=False, show_labels=False, real_size=real_size)
    WorldRenderer(SpriteCache(), PixelFont(12)).draw(
        surface, Simulation(world=world), camera, view)
    craft_x, craft_y = camera.world_to_screen(world.pos[1])
    box = pygame.Rect(int(craft_x) - 60, int(craft_y) - 60, 120, 120)
    box = box.clip(surface.get_rect())
    return [surface.get_at((x, y))[:3]
            for x in range(box.left, box.right)
            for y in range(box.top, box.bottom)]


def test_real_size_mode_draws_the_craft_at_true_size():
    from src.render import scale
    height = 1080
    floored = sum(1 for c in _craft_pixels(height) if c != (0, 0, 0))
    real = sum(1 for c in _craft_pixels(height, real_size=True) if c != (0, 0, 0))
    floor_px = scale.craft_floor_px(height)
    assert floored > floor_px ** 2, \
        "the craft floor no longer shows outside real-size mode (%d px)" % floored
    assert real <= 9, (
        "real-size mode still drew the craft at its render floor (%d px lit, "
        "floor %.0f px): real-size mode exists so every body collapses to a dot "
        "at once, so draw.py must apply scale.craft_floor_px only when "
        "view.real_size is False" % (real, floor_px))


def test_a_craft_is_not_drawn_additively():
    fill = (200, 200, 200)
    pixels = _craft_pixels(720, fill=fill)
    darkest = min(pixels, key=sum)
    assert max(darkest) < 150, (
        "nothing in the craft is darker than the %r it was drawn over (darkest %r): "
        "the craft was blitted with BLEND_ADD, which can only brighten and so "
        "cannot draw its black thermal tiles; blit it normally, as the black "
        "hole is" % (fill, darkest))


def test_a_body_bigger_than_the_screen_is_a_circle_not_a_sprite(parts):
    """Past MAX_SPRITE_HEIGHTS screens a body is a plain filled circle: no
    sprite adds detail at that size, and allocating one zoomed all the way in
    is an outright crash.  Checked at twice the screen height, where a sprite
    would still be affordable, so breaking the rule fails here instead of
    exhausting memory."""
    from src import edits, materials, units
    from src.body import KIND_STAR
    from src.render import palette
    from src.render.draw import MAX_SPRITE_HEIGHTS
    from src.sim import Simulation
    from src.world import World

    surface, camera, view = parts["surface"], parts["camera"], parts["view"]
    renderer = parts["renderer"]
    height = surface.get_height()
    view.show_trails = view.show_labels = False
    camera.centre[:] = 0.0
    assert 2.0 > MAX_SPRITE_HEIGHTS

    planet = World()
    planet.add("Big", materials.get("rock"), units.EARTH_MASS,
               units.EARTH_RADIUS, np.zeros(2), np.zeros(2))
    camera.log_zoom = math.log(2.0 * height / units.EARTH_RADIUS)
    renderer.cache.clear()
    surface.fill(palette.SPACE)
    renderer.draw(surface, Simulation(world=planet), camera, view)
    assert len(renderer.cache) == 0, (
        "a body two screens tall allocated a sprite: draw.py must take the "
        "plain-circle branch above MAX_SPRITE_HEIGHTS screens, because the "
        "sprite adds nothing there and zoomed in it cannot be allocated")

    hole = World()
    hole.add("Hole", materials.get("hydrogen"), 10.0, units.SUN_RADIUS,
             np.zeros(2), np.zeros(2), kind=KIND_STAR)
    edits.collapse(hole, 0)
    camera.log_zoom = math.log(2.0 * height / float(hole.radius[0]))
    surface.fill(palette.SPACE)
    renderer.draw(surface, Simulation(world=hole), camera, view)
    centre = surface.get_at((surface.get_width() // 2, height // 2))[:3]
    assert centre == (0, 0, 0), (
        "a black hole bigger than the screen drew in %r: up close a hole fills "
        "the view with its own shadow, so its plain circle must be black, not "
        "a material tone" % (centre,))


def test_the_haze_alone_stays_below_the_star_threshold():
    """``_stars`` counts a pixel brighter than 60 as a star.  The Milky Way
    haze must never reach that on its own, whatever band the seed picks, or
    every star-count test in this file silently counts haze."""
    from src.render.starfield import Starfield
    for seed in range(8):
        sky = pygame.surfarray.array3d(Starfield(160, 90, count=0, seed=seed).sky)
        assert int(sky.max()) <= 60, (
            "the Milky Way haze alone reaches %d (seed %d), past the star-pixel "
            "threshold of 60 that _stars uses: lower starfield.HAZE_BRIGHTNESS, "
            "or the star-count tests count haze as stars" % (sky.max(), seed))
