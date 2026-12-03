import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest


@pytest.fixture(scope="module", autouse=True)
def _pygame():
    pygame.init()
    pygame.display.set_mode((320, 200))
    yield
    pygame.quit()


def _event(energy=1e-8, target_radius=4.26e-5, projectile_radius=4.26e-7,
          on_star=False, pos=(0.0, 0.0), vel=(0.01, 0.0)):
    from src.collisions import ACCRETE, ImpactEvent
    return ImpactEvent(
        pos=pos, vel=vel, energy=energy, outcome=ACCRETE,
        target_radius=target_radius, projectile_radius=projectile_radius,
        tones=((0x4A, 0x33, 0x20), (0xB0, 0x80, 0x50), (0xE0, 0xB4, 0x84)),
        on_star=on_star,
    )


def _camera():
    from src.render.camera import Camera
    return Camera(640, 400)


def test_an_impact_spawns_particles():
    from src.render.effects import EffectField
    field = EffectField(seed=1)
    assert field.count == 0
    field.spawn(_event())
    assert field.count > 0


def test_particles_expire_on_wall_clock_time_not_simulated_time():
    from src.render.effects import EffectField
    field = EffectField(seed=1)
    field.spawn(_event())
    assert field.count > 0
    # A generous number of real seconds -- everything has a life under 2s.
    field.update(5.0)
    assert field.count == 0


def test_the_particle_cap_holds_under_a_flood_of_impacts():
    from src.render.effects import EffectField, MAX_PARTICLES
    field = EffectField(seed=1)
    for _ in range(50):
        field.spawn(_event(energy=1.0))   # big, energetic: lots of sparks each
    assert field.count <= MAX_PARTICLES


def test_drawing_an_empty_field_is_a_no_op():
    from src.render.effects import EffectField
    surface = pygame.Surface((320, 200))
    before = surface.copy()
    field = EffectField(seed=1)
    field.draw(surface, _camera())
    assert bytes(surface.get_buffer()) == bytes(before.get_buffer())


def test_a_star_impact_spawns_a_flare_and_a_planet_impact_does_not():
    from src.render.effects import EffectField
    field = EffectField(seed=1)
    field.spawn(_event(on_star=True))
    assert any(p.kind == "flare" for p in field.particles)

    field2 = EffectField(seed=1)
    field2.spawn(_event(on_star=False))
    assert not any(p.kind == "flare" for p in field2.particles)


def test_a_hole_eating_a_body_is_drawn_collapsing_inward_not_exploding():
    """The real swallow path, end to end: collisions labels the event and
    effects switches on that label.  An explosion has a flash and rings that
    grow; a swallow has neither."""
    from src import collisions, edits, materials, units
    from src.body import KIND_STAR
    from src.integrator import Integrator
    from src.render.effects import EffectField
    from src.world import World
    w = World()
    w.add("Sun", materials.get("hydrogen"), 1.0, units.SUN_RADIUS,
          np.zeros(2), np.zeros(2), kind=KIND_STAR)
    edits.collapse(w, 0)
    w.add("Rock", materials.get("rock"), 1e-6, units.EARTH_RADIUS,
          np.array([1e-6, 0.0]), np.zeros(2))
    w.contact_radius[:w.n] = 1e-4
    _, event = collisions.CollisionResolver(seed=1).resolve(
        w, Integrator(w.capacity), w.pos.copy())
    assert event is not None, "test setup: the rock must reach the horizon"
    field = EffectField(seed=1)
    field.spawn(event)
    exploded = [p.kind for p in field.particles
                if p.kind == "flash" or (p.kind == "ring" and p.r1 > p.r0)]
    assert field.particles and not exploded, (
        "an ImpactEvent from a black hole (outcome %r) was drawn as an explosion: "
        "the hole path must label it collisions.SWALLOW and render/effects.py "
        "must switch on that same value -- add any new outcome to both, never a "
        "string only one side knows" % event.outcome)


def test_a_flash_stays_put_however_fast_the_impact():
    from src.render.effects import EffectField
    field = EffectField(seed=1)
    field.spawn(_event(pos=(0.0, 0.0), vel=(5.0, 0.0)))
    flash = next(p for p in field.particles if p.kind == "flash")
    field.update(0.2)
    assert flash.pos[0] == pytest.approx(0.0, abs=1e-9), \
        "the flash must stay put regardless of the impact's physics velocity"

    spark = next(p for p in field.particles if p.kind == "spark")
    start = spark.pos.copy()
    field.update(0.2)
    assert not np.allclose(spark.pos, start)


def test_update_and_draw_survive_an_empty_or_full_field_without_raising():
    from src.render.effects import EffectField
    surface = pygame.Surface((320, 200))
    field = EffectField(seed=1)
    field.update(0.016)
    field.draw(surface, _camera())
    for _ in range(30):
        field.spawn(_event(energy=1.0))
    field.update(0.016)
    field.draw(surface, _camera())


def test_a_soft_disc_fades_from_the_centre_to_nothing_and_is_cached():
    from src.render.effects import _soft_disc
    disc = _soft_disc(8, (255, 200, 100))
    assert disc.get_size() == (17, 17)
    assert disc.get_at((8, 8))[3] == 255
    assert disc.get_at((0, 0))[3] == 0
    assert 0 < disc.get_at((8, 3))[3] < 255
    assert _soft_disc(8, (255, 200, 100)) is disc


def test_a_flash_is_soft_not_a_hard_disc():
    """A flat ``BLEND_ADD`` blit ignores per-pixel alpha and floods the whole
    disc with one saturated colour; only a handful of screen pixels is not
    enough room for a gradient either, hence the large impactor here."""
    from src.render import palette
    from src.render.effects import EffectField
    field = EffectField()
    field.spawn(_event(energy=1e-4, target_radius=1.5e-3, projectile_radius=1.5e-5))
    surface = pygame.Surface((640, 400))
    surface.fill(palette.SPACE)
    field.draw(surface, _camera())
    colours = {surface.get_at((x, y))[:3] for x in range(280, 360) for y in range(160, 240)}
    assert len(colours) > 12, "a soft disc has a gradient; a hard one has two colours"


@pytest.mark.parametrize("on_star", (False, True))
@pytest.mark.parametrize("outcome", ["accrete", "swallow"])
def test_no_particle_velocity_depends_on_the_impact_speed(outcome, on_star):
    """The same impact at 0.01 and at 5 AU/day, heading the same way, must
    spawn exactly the same particles: event.vel is a physics velocity in
    simulated days, and particles live on real seconds."""
    from dataclasses import replace
    from src.render.effects import EffectField
    fields = []
    for speed in (0.01, 5.0):
        field = EffectField(seed=1)
        field.spawn(replace(_event(energy=1.0, on_star=on_star, vel=(speed, 0.0)),
                            outcome=outcome))
        fields.append(field.particles)
    slow, fast = fields
    assert [p.kind for p in slow] == [p.kind for p in fast], \
        "the impact speed changed which particles spawn"
    for a, b in zip(slow, fast):
        assert np.array_equal(a.vel, b.vel) and np.array_equal(a.pos, b.pos), (
            f"particle {a.kind!r} moves with the impact's physics velocity (AU/day): "
            "effects run on wall-clock time, so a fast impact would throw it off-screen "
            "in one frame and a gentle one would freeze it; give it a visual speed from "
            "SPARK/PLUME_TRAVEL_RADII and use event.vel only for direction (the flare's arc)")
    for p in slow:
        if p.kind in ("flash", "ring", "flare"):
            assert not np.any(p.vel), (
                f"a {p.kind} drifts at {p.vel}: it marks the fixed point of impact "
                "and must spawn with zero velocity")
