"""Boot the real application headless and run frames through it.

Unit tests cover each piece; this is the one that catches the wiring -- a bad
argument order in main.py, a tool that crashes on its first overlay, a HUD that
divides by zero when the last body is destroyed.
"""

import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pygame
import pytest


@pytest.fixture
def app(tmp_path):
    from src.app.main import App
    instance = App(fullscreen=False, saves_dir=str(tmp_path / "saves"))
    # The real app boots onto the start menu; most of these tests want a
    # running world, so press New.
    instance.state.start_new()
    yield instance
    instance.ctx.close()
    pygame.quit()


def test_the_app_boots_onto_the_start_menu(tmp_path):
    from src.app.main import App
    instance = App(fullscreen=False, saves_dir=str(tmp_path / "saves"))
    try:
        assert instance.state.dialog is not None
        assert instance.state.dialog.kind == "start"
        assert instance.state.sim.paused
        for _ in range(5):
            instance.step_once()
        assert instance.state.sim.world.time == 0.0
        assert {c.id for c in instance.ui.controls} == {"start.new", "start.load", "start.quit"}
    finally:
        instance.ctx.close()
        pygame.quit()


def test_the_app_does_not_initialise_the_mixer(tmp_path):
    """The sandbox has no sound, and the mixer's CoreAudio init can stall
    for fifteen seconds on a machine whose audio device is in a bad state."""
    from src.app.main import App
    instance = App(fullscreen=False, saves_dir=str(tmp_path / "saves"))
    try:
        assert not pygame.mixer.get_init()
    finally:
        instance.ctx.close()
        pygame.quit()


def test_new_from_the_menu_starts_time(app):
    app.state.open_start()
    app.step_once()
    app.ui.perform(next(c for c in app.ui.controls if c.id == "start.new"), app.state)
    for _ in range(5):
        app.step_once()
    assert app.state.sim.world.time > 0.0


def test_save_then_load_through_real_frames(app):
    state = app.state
    for _ in range(10):
        app.step_once()
    state.toggle_saves()
    app.step_once()
    assert state.sim.paused
    app.ui.perform(next(c for c in app.ui.controls
                        if c.id == "slot.save" and c.payload == 1), state)
    app.step_once()
    saved_time = state.sim.world.time
    state.close_dialog()
    for _ in range(10):
        app.step_once()
    assert state.sim.world.time > saved_time
    state.toggle_saves()
    app.step_once()
    app.ui.perform(next(c for c in app.ui.controls
                        if c.id == "slot.load" and c.payload == 1), state)
    assert state.dialog is None
    assert state.sim.world.time == saved_time
    for _ in range(5):
        app.step_once()
    assert state.sim.world.time > saved_time


def test_load_from_the_start_menu(app):
    state = app.state
    state.toggle_saves()
    app.step_once()
    state.save_slot(2)
    state.close_dialog()
    state.open_start()
    app.step_once()
    state.open_load()
    app.step_once()
    ids = {c.id for c in app.ui.controls}
    assert "slot.load" in ids and "slot.save" not in ids
    app.ui.perform(next(c for c in app.ui.controls
                        if c.id == "slot.load" and c.payload == 2), state)
    assert state.dialog is None
    for _ in range(5):
        app.step_once()


def test_frames_run_while_renaming(app):
    state = app.state
    state.toggle_saves()
    state.save_slot(3)
    state.begin_rename(3)
    for _ in range(5):
        app.step_once()
    assert state.dialog.renaming == 3


def test_a_hundred_frames_run_without_raising(app):
    for _ in range(100):
        app.step_once()
    assert app.state.sim.world.time > 0.0


def test_frames_run_with_every_tool_active(app):
    from src.app.tools import EditTool, LaunchTool, SelectTool
    for tool in (SelectTool, LaunchTool, EditTool):
        app.state.set_tool(tool)
        app.state.select(app.state.sim.world.bodies[3].id)
        for _ in range(10):
            app.step_once()


def test_frames_run_with_the_help_overlay_open(app):
    app.state.help_visible = True
    for _ in range(5):
        app.step_once()


def test_frames_run_in_real_size_mode(app):
    app.state.view.real_size = True
    for _ in range(5):
        app.step_once()


def test_frames_run_with_trails_and_labels_off(app):
    app.state.view.show_trails = False
    app.state.view.show_labels = False
    for _ in range(5):
        app.step_once()


def test_frames_run_after_everything_is_destroyed(app):
    app.state.sim.world.clear()
    for _ in range(5):
        app.step_once()


def test_frames_run_at_every_time_scale(app):
    from src.app.state import TIME_SCALES
    for index in range(len(TIME_SCALES)):
        app.state.time_index = index
        for _ in range(4):
            app.step_once()
    assert app.state.sim.world.time > 0


def test_frames_run_zoomed_all_the_way_in_and_out(app):
    for steps in (-200, 400):
        app.state.camera.zoom_by(steps)
        for _ in range(4):
            app.step_once()


def test_a_smashed_solar_system_keeps_rendering(app):
    """Throw a fast heavy body through the inner system and keep drawing."""
    from src import materials, units
    world = app.state.sim.world
    world.add("Bullet", materials.get("iron"), units.EARTH_MASS * 30,
              units.EARTH_RADIUS * 3,
              np.array([-1.4, 0.0]), np.array([0.35, 0.0]))
    app.state.sim.refresh()
    app.state.time_index = 3
    for _ in range(200):
        app.step_once()
    assert world.n > 0


def test_the_density_can_be_changed_live(app):
    for s in (1, 2, 1):
        app.ctx._pixels_per_point = 2
        app.ctx.set_grid(s)
        app.state.on_resize(app.ctx)
        app._build_render_stack()
        for _ in range(3):
            app.step_once()
        assert app.ctx.s == s
        assert app.camera.width == app.ctx.width
        assert app.ctx.surface.get_size() == (app.ctx.width, app.ctx.height)


def test_the_app_opens_with_the_default_view_at_native_density(tmp_path):
    """At 2 pixels per point the opening view is still DEFAULT_AU_ACROSS wide."""
    from src.app.main import App
    from src.render.camera import Camera
    instance = App(fullscreen=False, saves_dir=str(tmp_path / "saves"))
    try:
        instance.ctx._pixels_per_point = 2
        instance.ctx.set_grid(2)
        instance.state.on_resize(instance.ctx)
        instance._build_render_stack()
        instance.step_once()
        across = instance.camera.width / instance.camera.zoom
        assert across == pytest.approx(Camera.DEFAULT_AU_ACROSS)
    finally:
        instance.ctx.close()
        pygame.quit()


def test_a_frame_at_native_retina_density_agrees_with_itself(app):
    """The buffer, the texture and the camera must all be the window times two,
    or present() raises when the upload does not fit."""
    app.ctx._pixels_per_point = 2
    app.ctx.set_grid(2)
    app.state.on_resize(app.ctx)
    app._build_render_stack()
    for _ in range(3):
        app.step_once()
    w, h = app.ctx.window
    assert (app.ctx.width, app.ctx.height) == (2 * w, 2 * h)
    assert (app.ctx.texture.width, app.ctx.texture.height) == (2 * w, 2 * h)
    assert (app.camera.width, app.camera.height) == (2 * w, 2 * h)


def _press(pos):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=1)


def _release(pos):
    return pygame.event.Event(pygame.MOUSEBUTTONUP, pos=pos, button=1)


def test_the_buttons_are_laid_out_before_the_first_event(tmp_path):
    """A click in the opening frame has to land on something.

    The opening frame is now the start menu, not the game HUD, so this builds
    its own App rather than going through the ``app`` fixture -- that fixture
    presses New before yielding, which would make this test pass even if
    ``__init__`` never built anything, because the very next ``step_once`` (in
    the test body, or in any other test) rebuilds the interface regardless.
    """
    from src.app.main import App
    instance = App(fullscreen=False, saves_dir=str(tmp_path / "saves"))
    try:
        assert instance.ui.controls
        for cid in ("start.new", "start.load", "start.quit"):
            control = next(c for c in instance.ui.controls if c.id == cid)
            assert instance.ui.control_at(control.rect.center) is not None
    finally:
        pygame.quit()


def test_pressing_every_button_in_the_real_app_keeps_it_running(app):
    """Push each control through the whole frame loop, not just its action.

    This is the test that catches a button whose action leaves the app in a
    state the *renderer* cannot draw -- deleting the followed body, editing a
    world down to nothing -- which no unit test of the action alone would see.
    """
    from src.app.tools import EditTool, LaunchTool, SelectTool

    for tool in (SelectTool, LaunchTool, EditTool):
        app.state.set_tool(tool)
        if app.state.sim.world.n > 4:
            app.state.select(app.state.sim.world.bodies[4].id)
        app.step_once()

        for control in list(app.ui.controls):
            # Fullscreen has no meaning headless, and quit is what its own test
            # is for -- pressing it here would end the app mid-sweep.
            if not control.clickable or control.id in ("view.fullscreen", "app.quit"):
                continue
            pos = control.rect.center
            pygame.event.post(_press(pos))
            pygame.event.post(_release(pos))
            app.step_once()
            app.step_once()

    assert app.state.running


def test_a_click_on_empty_space_still_selects_a_body(app):
    """The interface must not have swallowed the world's own clicks."""
    for _ in range(3):
        app.step_once()
    world = app.state.sim.world
    index = next(i for i in range(world.n) if world.bodies[i].name == "Sun")
    sx, sy = app.state.camera.world_to_screen(world.pos[index])
    assert not app.ui.blocks((int(sx), int(sy)))

    pygame.event.post(_press((int(sx), int(sy))))
    pygame.event.post(_release((int(sx), int(sy))))
    app.step_once()
    assert app.state.selected_id == world.bodies[index].id


def test_the_quit_button_ends_the_program_on_the_second_press(app):
    """Driven through the real loop, because arming it changes the layout."""
    app.step_once()

    def quit_button():
        return next(c for c in app.ui.controls if c.id == "app.quit")

    pygame.event.post(_press(quit_button().rect.center))
    pygame.event.post(_release(quit_button().rect.center))
    app.step_once()
    assert app.state.quit_armed
    assert app.state.running

    # The button has grown into "Really quit?"; press wherever it is now.
    pygame.event.post(_press(quit_button().rect.center))
    pygame.event.post(_release(quit_button().rect.center))
    app.step_once()
    assert not app.state.running


def test_holding_the_mass_button_ignites_a_planet(app):
    """The whole point of hold-to-repeat, end to end through the real loop."""
    from src.app.tools import EditTool
    from src.body import KIND_STAR

    jupiter = next(b for b in app.state.sim.world.bodies if b.name == "Jupiter")
    app.state.select(jupiter.id)
    app.state.set_tool(EditTool)
    app.step_once()

    plus = next(c for c in app.ui.controls
                if c.id == "edit.step" and c.payload == ("mass", 3))
    pygame.event.post(_press(plus.rect.center))
    app.step_once()

    # Hold it for a simulated couple of seconds' worth of repeats -- long
    # enough to ignite (around k=20) but short of edits.MAX_MASS, which now
    # collapses the body into a black hole (around k=60) rather than capping
    # it as a star.
    now = pygame.time.get_ticks()
    for k in range(40):
        app.ui.update(app.state, app.ctx, now=now + 400 + k * 60)
        app.step_once()

    index = app.state.sim.world.index_of(jupiter.id)
    assert app.state.sim.world.bodies[index].kind == KIND_STAR


def test_the_app_survives_a_real_collision(app):
    """Drive two bodies into each other through the real frame loop and
    confirm the app does not raise, and that the effects layer actually
    receives and draws something for it."""
    from src import materials, units
    world = app.state.sim.world
    world.clear()
    rock = materials.get("rock")
    r = units.EARTH_RADIUS
    world.add("A", rock, units.EARTH_MASS, r, np.array([0.0, 0.0]),
             np.array([0.0, 0.0]))
    world.add("B", rock, units.EARTH_MASS, r, np.array([0.5 * r, 0.0]),
             np.array([0.0, 0.0]))
    app.state.sim.refresh()
    app.state.time_index = app.state.time_index_max

    hit = False
    for _ in range(60):
        app.step_once()
        if app.state.sim.impacts or app.state.effects.count > 0:
            hit = True
            break
    assert hit, "the collision must actually be detected and reach the effects layer"
    # The outcome itself (merge, or a cascade of further fragment-on-fragment
    # hits within the same wide-timescale frame) is not the point here -- the
    # frame loop surviving it, end to end, is.
    assert world.n >= 1


def _resize(size):
    return pygame.event.Event(pygame.WINDOWSIZECHANGED, {"x": size[0], "y": size[1]})


def test_resizing_the_window_carries_through_the_whole_frame_loop(app):
    """A drag on the window edge has to reach the camera, the starfield and the
    interface, not just the surface -- each of them is sized in pixels and each
    is rebuilt from a different place."""
    from src.app.config import clamp_window
    app.step_once()
    smaller = clamp_window((app.ctx.width - 160, app.ctx.height - 120))

    pygame.event.post(_resize(smaller))
    app.step_once()

    assert (app.ctx.width, app.ctx.height) == smaller
    assert app.ctx.surface.get_size() == smaller
    assert (app.camera.width, app.camera.height) == smaller
    assert (app.stars.width, app.stars.height) == smaller
    assert app.state.running

    screen = pygame.Rect(0, 0, *smaller)
    assert app.ui.controls
    assert all(screen.contains(c.rect) for c in app.ui.controls)


def test_the_window_cannot_be_dragged_smaller_than_the_interface(app):
    from src.app.config import MIN_WINDOW
    pygame.event.post(_resize((80, 60)))
    app.step_once()
    assert (app.ctx.width, app.ctx.height) == MIN_WINDOW
    app.step_once()
    assert app.state.running


def test_the_window_size_button_actually_resizes_the_window(app):
    """The bug this replaces: the button was there, and pressing it did nothing."""
    app.step_once()
    button = next(c for c in app.ui.controls if c.id == "view.window")
    before = app.ctx.window

    pygame.event.post(_press(button.rect.center))
    pygame.event.post(_release(button.rect.center))
    app.step_once()
    app.step_once()

    assert app.ctx.window != before
    assert (app.camera.width, app.camera.height) == (app.ctx.width, app.ctx.height)
    assert app.state.running


def test_a_resize_does_not_lose_the_simulation(app):
    for _ in range(5):
        app.step_once()
    before = app.state.sim.world.time
    names = [b.name for b in app.state.sim.world.bodies[:app.state.sim.world.n]]

    pygame.event.post(_resize((720, 540)))
    for _ in range(5):
        app.step_once()

    world = app.state.sim.world
    assert world.time > before
    assert [b.name for b in world.bodies[:world.n]] == names


def test_the_frame_loop_samples_the_orbit_timer(app):
    """Deleting state.sample_timer() from step_once makes this fail: the
    timer would never see the world move."""
    state = app.state
    earth = next(b for b in state.sim.world.bodies if b.name == "Earth")
    state.select(earth.id)
    assert state.start_timer()
    for _ in range(5):
        app.step_once()
    assert state.period_timer.swept != 0.0


def test_a_resize_with_no_event_still_reaches_the_frame_loop(app):
    """A maximise or a macOS tile can resize the window without an event we
    listen for; the frame loop must notice on its own."""
    app.step_once()
    bigger = (app.ctx.window[0] + 120, app.ctx.window[1] + 80)
    app.ctx._window.size = bigger
    pygame.event.pump()
    pygame.event.clear()                     # no WINDOWSIZECHANGED reaches handle_event
    app.step_once()
    assert app.ctx.window == bigger, (
        "a resize with no event never reached the frame loop: App.step_once must "
        "poll ctx.size_changed() every frame and adopt the new size, or a maximise "
        "leaves the interface laid out for the old window")
    assert (app.camera.width, app.camera.height) == (app.ctx.width, app.ctx.height), (
        "the camera kept the old size after an eventless resize: step_once must "
        "call state.on_resize after ctx.resize")
    assert (app.stars.width, app.stars.height) == (app.ctx.width, app.ctx.height), (
        "the starfield kept the old size after an eventless resize: step_once must "
        "rebuild the render stack when the buffer changes")


def test_the_contact_radius_is_refreshed_before_the_physics_runs(app, monkeypatch):
    """What a throw can hit is what the eye can see, so this frame's sim.advance
    must already see this frame's drawn contact radii, not last frame's."""
    world = app.state.sim.world
    world.contact_radius[:world.n] = world.radius[:world.n]     # stale: the true radii
    seen = []
    monkeypatch.setattr(app.state.sim, "advance",
                        lambda days: seen.append(world.contact_radius[:world.n].copy()))
    app.step_once()
    refreshed = world.contact_radius[:world.n]
    assert not np.allclose(refreshed, world.radius[:world.n]), \
        "precondition: the drawn radii should differ from the true radii at this zoom"
    assert np.array_equal(seen[0], refreshed), (
        "sim.advance ran with last frame's contact_radius: App.step_once must refresh "
        "world.contact_radius from the drawn radii before sim.advance, or collisions "
        "use a size nobody sees")


def test_impact_effects_age_on_real_seconds_at_every_time_scale(app, monkeypatch):
    """An impact must look the same at one day a second and at ten years a
    second: the frame loop ages particles by the frame's wall-clock seconds."""
    from src.collisions import ACCRETE, ImpactEvent
    state = app.state
    class FiftyMsClock:
        def tick(self, *_):
            return 50
    monkeypatch.setattr(app, "clock", FiftyMsClock())
    monkeypatch.setattr(state.sim, "advance", lambda days: None)    # physics is not the point
    for index in (0, state.time_index_max):
        state.time_index = index
        state.effects.clear()
        state.effects.spawn(ImpactEvent(
            pos=(0.0, 0.0), vel=(0.01, 0.0), energy=1e-8, outcome=ACCRETE,
            target_radius=4.26e-5, projectile_radius=4.26e-7,
            tones=((74, 51, 32), (176, 128, 80), (224, 180, 132)), on_star=False))
        spawned = state.effects.count
        app.step_once()
        aged = sorted({round(p.age, 6) for p in state.effects.particles})
        assert state.effects.count == spawned and aged == [0.05], (
            "at time index %d, %d of %d impact particles survived a 50 ms frame, "
            "aged %r s: App.step_once must pass state.effects.update the frame's "
            "wall-clock seconds (frame_dt), not simulated days, or an impact looks "
            "different at every time scale" % (index, state.effects.count, spawned, aged))


def test_the_interface_is_built_from_the_state_about_to_be_shown(app, monkeypatch):
    """A body destroyed during this frame's physics must not leave its
    inspector buttons behind for next frame's clicks."""
    state = app.state
    world = state.sim.world
    mars = next(b for b in world.bodies[:world.n] if b.name == "Mars")
    state.select(mars.id)
    app.step_once()
    assert any(c.id == "body.delete" for c in app.ui.controls), \
        "precondition: a selected body should have its inspector buttons"

    def destroy_mars(days):
        world.remove(world.index_of(mars.id))
        state.sim.refresh()
    monkeypatch.setattr(state.sim, "advance", destroy_mars)
    app.step_once()
    stale = sorted(c.id for c in app.ui.controls if c.id.startswith("body."))
    assert stale == [], (
        "ui.build ran before this frame's state changes, leaving %s for a body "
        "that is gone: App.step_once must build the interface last, from the state "
        "about to be shown, so next frame's clicks hit what is on screen" % stale)


def test_the_explain_report_waits_the_same_wall_clock_quiet_at_every_time_scale(app, monkeypatch):
    """SETTLE_MS is how long a child's hand rests, so the frame loop must settle
    the burst on pygame ticks, never on simulated time."""
    from src.app.state import SETTLE_MS
    from src.app.tools import EditTool
    state = app.state
    clock = {"ms": 10_000}
    monkeypatch.setattr(pygame.time, "get_ticks", lambda: clock["ms"])
    state.select(next(b for b in state.sim.world.bodies if b.name == "Mars").id)
    state.set_tool(EditTool)
    for index in (0, state.time_index_max):
        state.time_index = index
        state.explain.clear()
        clock["ms"] += 10_000
        state.tool._scrub(state, 3)                    # notes on the patched ticks
        clock["ms"] += SETTLE_MS - 1
        app.step_once()
        early = state.explain.report
        clock["ms"] += 1
        app.step_once()
        assert early is None and state.explain.report is not None, (
            "at time index %d the explain report %s after SETTLE_MS - 1 ms and %s "
            "after SETTLE_MS ms of quiet: App.step_once must pass "
            "state.explain.settle the wall-clock pygame ticks, not world.time, so "
            "one burst gets one report at every time scale"
            % (index, "was up" if early is not None else "was not up yet",
               "was up" if state.explain.report is not None else "never appeared"))
