"""The Fly tool: launching a craft and finding it again."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from src import scenarios, units
from src.app.state import AppState
from src.app.tools import FlyTool
from src.body import KIND_CRAFT
from src.render.camera import Camera
from src.render.draw import ViewSettings
from src.sim import Simulation

SIZE = (640, 360)


@pytest.fixture
def state():
    pygame.init()
    sim = Simulation(world=scenarios.solar_system(moons=False))
    camera = Camera(SIZE[0], SIZE[1])
    app = AppState(sim, camera, ViewSettings())
    app.set_tool(FlyTool)
    return app


def _earth_index(state):
    names = [b.name for b in state.sim.world.bodies]
    return names.index("Earth")


def test_the_tool_registers_under_key_four():
    from src.app.tools import TOOLS
    assert TOOLS[pygame.K_4] is FlyTool
    from src.app.tools import TOOL_BY_NAME
    assert TOOL_BY_NAME["fly"] is FlyTool


def test_launch_places_a_craft_in_solar_orbit(state):
    """Not a parking orbit around Earth: that would drive the block timestep
    to its ceiling and step the whole solar system in seconds."""
    from src import orbits
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    state.tool._launch(state)
    craft = state.selected_body
    assert craft.kind == KIND_CRAFT
    index = state.selected_index
    attractor = orbits.dominant_attractor(state.sim.world, index)
    assert state.sim.world.bodies[attractor].name == "Sun"


def test_a_launched_craft_has_a_full_tank(state):
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    state.tool._launch(state)
    fuel = units.to_ms(state.selected_body.fuel_dv)
    assert abs(fuel - units.DEFAULT_FUEL_MS) < 1.0


def test_a_launched_craft_starts_near_the_body_it_launched_from(state):
    earth = _earth_index(state)
    earth_pos = np.array(state.sim.world.pos[earth])
    state.select(state.sim.world.bodies[earth].id)
    state.tool._launch(state)
    gap = float(np.hypot(*(state.sim.world.pos[state.selected_index] - earth_pos)))
    assert 0.0 < gap < 0.2


def test_launching_with_nothing_selected_does_nothing(state):
    before = state.sim.world.n
    state.selected_id = None
    state.tool._launch(state)
    assert state.sim.world.n == before


def test_the_craft_is_whatever_craft_is_selected(state):
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    assert state.tool._craft(state) is None
    state.tool._launch(state)
    assert state.tool._craft(state) is state.selected_body


from src.app.ui import UiLayer
from src.render.hud import Hud
from src.render.pixelfont import PixelFont


@pytest.fixture
def ui():
    font = PixelFont(18)
    return UiLayer(font, Hud(font))


def _rows(state, ui):
    ui.build(state, SIZE)
    return [c for c in ui.controls if c.id.startswith("fly.")]


def test_the_panel_is_seven_rows_and_no_more(state, ui):
    """Was six until "Aim straight at it" needed its own row -- the two
    full-label buttons already on fly.hohmann's row would not also fit
    fly.direct at the window floor, so it took the seventh
    (tests/test_layout.py still enforces that seven fits)."""
    from src.app import config
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    rows = state.tool.controls(state, ui.hud.metrics(*config.min_internal(3)))
    assert len(rows) == 7


def test_every_control_exists_with_no_craft_selected(state, ui):
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    ids = {c.id for c in _rows(state, ui)}
    assert ids >= {"fly.launch", "fly.refuel", "fly.target", "fly.when",
                   "fly.prograde", "fly.radial", "fly.hohmann", "fly.clear"}


def test_node_controls_are_disabled_without_a_craft(state, ui):
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    by_id = {c.id: c for c in _rows(state, ui)}
    assert not by_id["fly.prograde"].enabled
    assert not by_id["fly.refuel"].enabled
    assert by_id["fly.launch"].enabled


def test_scrubbing_prograde_creates_a_node_and_spends_nothing_yet(state, ui):
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    state.tool._launch(state)
    fuel_before = state.selected_body.fuel_dv
    control = next(c for c in _rows(state, ui) if c.id == "fly.prograde")
    ui.perform(control, state)
    assert len(state.selected_body.plan) == 1
    assert state.selected_body.plan[0].prograde != 0.0
    assert state.selected_body.fuel_dv == fuel_before


def test_the_prograde_hotkey_does_nothing_without_a_craft(state):
    """A hotkey bypasses the enabled gate, so the key path re-checks."""
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT, mod=0)
    state.tool.field_index = 1
    state.tool.on_event(event, state)
    assert state.selected_body.plan == ()


def test_clearing_removes_the_node(state, ui):
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    state.tool._launch(state)
    ui.perform(next(c for c in _rows(state, ui) if c.id == "fly.prograde"), state)
    assert state.selected_body.plan
    ui.perform(next(c for c in _rows(state, ui) if c.id == "fly.clear"), state)
    assert state.selected_body.plan == ()


def test_refuel_fills_the_tank(state, ui):
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    craft = state.tool._launch(state)
    craft.fuel_dv = 0.0
    ui.perform(next(c for c in _rows(state, ui) if c.id == "fly.refuel"), state)
    assert abs(units.to_ms(craft.fuel_dv) - units.DEFAULT_FUEL_MS) < 1.0


def test_the_hohmann_button_plans_two_burns_to_the_target(state, ui):
    earth = _earth_index(state)
    names = [b.name for b in state.sim.world.bodies]
    state.select(state.sim.world.bodies[earth].id)
    craft = state.tool._launch(state)
    state.tool.target_id = state.sim.world.bodies[names.index("Mars")].id
    ui.perform(next(c for c in _rows(state, ui) if c.id == "fly.hohmann"), state)
    assert len(craft.plan) == 2
    assert craft.plan[0].due_time < craft.plan[1].due_time
    assert units.to_ms(craft.plan[0].prograde) > 2000.0


def _font():
    from src.render.pixelfont import PixelFont
    return PixelFont(18)


def _mars_id(state):
    names = [b.name for b in state.sim.world.bodies]
    return state.sim.world.bodies[names.index("Mars")].id


def _painted(surface):
    return pygame.image.tostring(surface, "RGB")


def test_the_overlay_draws_nothing_and_raises_nothing_without_a_craft(state):
    surface = pygame.Surface(SIZE)
    state.tool.draw_overlay(surface, state, _font())


def test_the_overlay_draws_the_predicted_orbit_of_a_planned_burn(state):
    from src import maneuver
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    craft = state.tool._launch(state)
    surface = pygame.Surface(SIZE)
    before = _painted(surface)
    craft.plan = (maneuver.Maneuver(state.sim.world.time + 40.0,
                                    units.from_ms(2900.0)),)
    state.tool.draw_overlay(surface, state, _font())
    assert _painted(surface) != before


def test_the_overlay_draws_a_craft_with_no_plan_at_all(state):
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    state.tool._launch(state)
    surface = pygame.Surface(SIZE)
    before = _painted(surface)
    state.tool.draw_overlay(surface, state, _font())
    assert _painted(surface) != before


def test_the_encounter_is_cached_between_identical_frames(state):
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    first = state.tool._encounter(state)
    again = state.tool._encounter(state)
    assert first is again


def test_the_encounter_cache_is_dropped_when_the_plan_changes(state):
    from src import maneuver
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    craft = state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    first = state.tool._encounter(state)
    craft.plan = (maneuver.Maneuver(state.sim.world.time + 10.0,
                                    units.from_ms(2900.0)),)
    assert state.tool._encounter(state) is not first



def test_the_encounter_cache_never_answers_for_another_target_or_craft(state, monkeypatch):
    """The cache's TTL only bounds world drift; a new target or a new craft
    is a different question and must be searched afresh, at once."""
    from src.app.tools import _closest_approach_for_plan
    monkeypatch.setattr(pygame.time, "get_ticks", lambda: 50_000)   # well inside the TTL
    world = state.sim.world
    names = [b.name for b in world.bodies]

    def fresh():
        index = world.index_of(state.tool.craft_id)
        target = world.index_of(state.tool.target_id)
        return _closest_approach_for_plan(world, index, target,
                                          world.bodies[index].plan)["distance"]

    state.select(world.bodies[_earth_index(state)].id)
    state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    state.tool._encounter(state)
    for change, apply in (
            ("the target", lambda: setattr(state.tool, "target_id",
                                           world.bodies[names.index("Jupiter")].id)),
            ("the craft", lambda: (state.select(world.bodies[names.index("Venus")].id),
                                   state.tool._launch(state)))):
        apply()
        got = state.tool._encounter(state)["distance"]
        assert got == pytest.approx(fresh()), (
            "after changing %s the encounter cache served %r instead of the fresh "
            "closest approach %r: _encounter_key must include everything the search "
            "reads (craft, target and plan); the TTL only covers world drift"
            % (change, got, fresh()))

def test_there_is_no_encounter_without_a_target(state):
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    state.tool._launch(state)
    state.tool.target_id = None
    assert state.tool._encounter(state) is None


def test_the_encounter_finds_mars_within_a_sensible_distance(state):
    """A craft co-orbital with Earth and a locked Mars: the search must return
    a real closest approach, not None and not nonsense."""
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    found = state.tool._encounter(state)
    assert found is not None
    assert 0.0 < found["distance"] < 3.0
    assert found["time"] >= 0.0


def test_the_overlay_survives_the_target_being_deleted(state):
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    state.tool._encounter(state)
    world = state.sim.world
    world.remove(world.index_of(state.tool.target_id))
    state.sim.refresh()
    surface = pygame.Surface(SIZE)
    state.tool.draw_overlay(surface, state, _font())
    assert state.tool.target_id is None


def test_the_transfer_aims_at_the_targets_mean_radius_not_where_it_happens_to_be():
    """Mars's orbit is eccentric (e = 0.093), so its distance from the Sun
    swings between 1.38 and 1.67 AU.  A transfer aimed at wherever it is
    standing today arrives at a radius Mars has already left -- so the
    solver must use the target's semi-major axis, which is the mean radius
    the circular-orbit Hohmann arithmetic assumes anyway.
    """
    import pygame as _pg
    from src import maneuver, orbits, scenarios as _sc
    from src.app.state import AppState as _AS
    from src.app.tools import FlyTool as _FT
    from src.render.camera import Camera as _Cam
    from src.render.draw import ViewSettings as _VS
    from src.sim import Simulation as _Sim

    _pg.init()
    sim = _Sim(world=_sc.solar_system(moons=False))
    app = _AS(sim, _Cam(640, 360), _VS())
    app.set_tool(_FT)
    names = [b.name for b in sim.world.bodies]

    app.select(sim.world.bodies[names.index("Earth")].id)
    craft = app.tool._launch(app)
    app.tool.target_id = sim.world.bodies[names.index("Mars")].id
    app.tool._plan_transfer(app)
    assert len(craft.plan) == 2

    while craft.plan and sim.world.time < 2000.0:
        sim.advance(5.0, budget_s=2.0)
    assert craft.plan == ()

    index = sim.world.index_of(craft.id)
    _att, mu, rel_pos, rel_vel = maneuver.craft_state(sim.world, index)
    a_final = orbits.elements_from_state(mu, rel_pos, rel_vel)["a"]

    mars = sim.world.index_of(sim.world.bodies[names.index("Mars")].id)
    mars_a = orbits.elements_from_state(
        mu, sim.world.pos[mars] - sim.world.pos[0],
        sim.world.vel[mars] - sim.world.vel[0])["a"]

    assert abs(a_final - mars_a) / mars_a < 0.05


def test_planning_a_transfer_from_a_degenerate_orbit_does_nothing_quietly(state):
    """hohmann returns None for a degenerate orbit; the tool must not then
    unpack it and take the frame down."""
    state.select(state.sim.world.bodies[_earth_index(state)].id)
    craft = state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    # Park the craft exactly on the Sun: r1 becomes zero.
    world = state.sim.world
    index = world.index_of(craft.id)
    world.pos[index] = world.pos[0]
    world.vel[index] = world.vel[0]
    state.sim.refresh()
    state.tool._plan_transfer(state)
    assert craft.plan == ()


def _click_body(state, name):
    """Click a body where it is drawn, the way a person does."""
    world = state.sim.world
    i = [b.name for b in world.bodies].index(name)
    x, y = state.camera.world_to_screen(world.pos[i])
    down = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(int(x), int(y)),
                              button=1, buttons=(1, 0, 0))
    up = pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(int(x), int(y)), button=1)
    state.tool.on_event(down, state)
    state.tool.on_event(up, state)


def test_clicking_a_planet_selects_it(state):
    """The reported bug: press 4, click a planet, nothing happens.  Every
    other tool that acts on a selection lets you click one -- Edit does it at
    tools.py:250 -- and Fly did not."""
    _click_body(state, "Earth")
    assert state.selected_body is not None, "clicking a planet in Fly did nothing"
    assert state.selected_body.name == "Earth"


def test_launch_is_enabled_once_a_planet_is_clicked(state, ui):
    _click_body(state, "Earth")
    ui.build(state, SIZE)
    launch = next(c for c in ui.controls if c.id == "fly.launch")
    assert launch.enabled


def test_the_launch_button_says_what_to_do_when_it_cannot_be_pressed(state, ui):
    """A greyed-out button with no explanation is a dead end.  It should name
    the thing standing in the way."""
    state.selected_id = None
    ui.build(state, SIZE)
    launch = next(c for c in ui.controls if c.id == "fly.launch")
    assert not launch.enabled
    assert "pick" in (launch.label or "").lower()


def test_dragging_pans_the_view(state):
    """Fly consumed no drags, so the camera could not be moved at all."""
    before = np.array(state.camera.centre)
    start = (300, 200)
    state.tool.on_event(pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, pos=start, button=1, buttons=(1, 0, 0)), state)
    state.tool.on_event(pygame.event.Event(
        pygame.MOUSEMOTION, pos=(360, 240), rel=(60, 40), buttons=(1, 0, 0)), state)
    assert not np.allclose(before, state.camera.centre), "drag did not pan"


def test_the_panel_survives_looking_at_another_body(state, ui):
    """Launch a craft, then click Mars to look at it: the tool must still know
    which craft it is flying, or the whole panel goes dead under the cursor."""
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    _click_body(state, "Mars")
    assert state.selected_body.name == "Mars"
    assert state.tool._craft(state) is craft, "the tool forgot the craft"
    ui.build(state, SIZE)
    assert next(c for c in ui.controls if c.id == "fly.refuel").enabled


def test_a_deleted_craft_is_forgotten(state):
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    world = state.sim.world
    world.remove(world.index_of(craft.id))
    state.sim.refresh()
    state.selected_id = None
    assert state.tool._craft(state) is None


def test_the_fly_readout_does_not_hide_behind_the_body_list(state, ui):
    """The list is open by default, and the readout was drawn underneath it --
    the fuel figure was simply invisible when the tool first opened."""
    from src.render import widgets as _w
    state.show_body_list = True
    _click_body(state, "Earth")
    state.tool._launch(state)
    ui.build(state, SIZE)
    m = ui.hud.metrics(*SIZE)
    list_right = m.pad + _w.body_list_width(m)
    assert state.tool.readout_x(state, m) >= list_right, (
        "readout starts at %d, inside a body list reaching %d"
        % (state.tool.readout_x(state, m), list_right))


def test_the_readout_returns_to_the_edge_when_the_list_is_closed(state, ui):
    from src.render import widgets as _w
    state.show_body_list = False
    ui.build(state, SIZE)
    m = ui.hud.metrics(*SIZE)
    assert state.tool.readout_x(state, m) < m.pad + _w.body_list_width(m)


def test_every_disabled_fly_button_says_what_is_missing(state, ui):
    """The whole panel opens greyed out.  Each button that cannot be pressed
    should name the thing standing in its way rather than sit there dead."""
    state.selected_id = None
    ui.build(state, SIZE)
    for control in ui.controls:
        if not control.id.startswith("fly.") or control.enabled:
            continue
        if control.readout or control.compact:
            continue          # readouts and icon-only buttons carry no label
        text = "%s %s" % (control.label or "", control.tooltip or "")
        assert any(w in text.lower() for w in ("pick", "first", "launch", "target")), \
            "%s is disabled and explains nothing: %r" % (control.id, control.label)


def test_clicking_empty_space_after_launching_does_not_crash(state):
    """The reported crash.  Clicking empty space deselects, and the overlay
    was still resolving the craft's row from the selection -- which is then
    None, and `pos[None]` quietly adds a numpy axis instead of failing."""
    _click_body(state, "Earth")
    state.tool._launch(state)
    empty = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(5, 5), button=1,
                               buttons=(1, 0, 0))
    state.tool.on_event(empty, state)
    state.tool.on_event(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(5, 5),
                                           button=1), state)
    assert state.selected_id is None
    surface = pygame.Surface(SIZE)
    state.tool.draw_overlay(surface, state, _font())


def test_the_transfer_is_computed_from_the_craft_not_from_the_selection(state):
    """Silently worse than the crash: with another body selected, the plan
    was worked out from *that* body's orbit and then written onto the craft."""
    from src import units as _u
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    state.tool.target_id = _mars_id(state)

    state.tool._plan_transfer(state)
    from_craft = [round(_u.to_ms(n.prograde)) for n in craft.plan]

    craft.plan = ()
    _click_body(state, "Jupiter")
    state.tool._plan_transfer(state)
    while_looking = [round(_u.to_ms(n.prograde)) for n in craft.plan]

    assert from_craft, "no plan was made at all"
    assert while_looking == from_craft, (
        "plan changed when the selection did: %s vs %s"
        % (from_craft, while_looking))


def test_the_node_readout_follows_the_craft_not_the_selection(state):
    from src import maneuver
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    craft.plan = (maneuver.Maneuver(state.sim.world.time + 30.0,
                                    units.from_ms(900.0)),)
    _click_body(state, "Jupiter")
    surface = pygame.Surface(SIZE)
    before = pygame.image.tostring(surface, "RGB")
    state.tool.draw_overlay(surface, state, _font())
    assert pygame.image.tostring(surface, "RGB") != before


def test_the_craft_index_is_none_when_there_is_no_craft(state):
    _click_body(state, "Earth")
    assert state.tool._craft_index(state) is None
    craft = state.tool._launch(state)
    assert state.tool._craft_index(state) == state.sim.world.index_of(craft.id)


def test_the_direct_plan_costs_about_the_same_as_the_transfer(state):
    """The whole lesson depends on this: the intuitive shot is given the same
    fuel the transfer costs, not less and not more."""
    _click_body(state, "Earth")
    state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    compare = state.tool.compare_plans(state)
    assert compare is not None
    assert compare["direct_dv"] > 0.0
    assert (abs(compare["direct_dv"] - compare["transfer_dv"])
            / compare["transfer_dv"] < 0.01)


def test_the_direct_cost_still_matches_the_transfer_on_an_eccentric_orbit(state):
    """Prograde and radial are only orthogonal on a circular orbit, so
    ``Maneuver.magnitude`` (a plain ``hypot``) only equals the true delta-v
    there.  One burn actually fired leaves the craft on a genuinely eccentric
    orbit; the second direct plan solved against that orbit must still be
    rescaled to cost exactly what the transfer costs, or the panel's entire
    claim -- that the two are the same fuel -- silently drifts with
    eccentricity."""
    from src import maneuver, orbits
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    world = state.sim.world
    index = world.index_of(craft.id)
    state.tool.target_id = _mars_id(state)

    first = state.tool._direct_node(state)
    assert first is not None
    maneuver.apply_burn(world, index, first)
    state.sim.refresh()

    attractor, mu, rel_pos, rel_vel = maneuver.craft_state(world, index)
    el = orbits.elements_from_state(mu, rel_pos, rel_vel)
    assert el["e"] > 0.05, "the burn left the orbit circular; nothing was tested"

    compare = state.tool._compute_comparison(state)
    assert compare["direct_dv"] is not None
    assert (abs(compare["direct_dv"] - compare["transfer_dv"])
            / compare["transfer_dv"] < 0.01)


def test_the_direct_shot_misses_badly_while_the_transfer_gets_close(state):
    """These are the two numbers the panel prints -- pinned to what this
    simulation's real J2000 state actually produces for Earth and Mars, aimed
    from the due-time geometry (both craft and target propagated to the
    instant the single burn actually fires, not frozen from the moment the
    button was pressed).  The absolute range catches a regression back to the
    stale-aim 2.31 AU miss that shipped before this was fixed."""
    _click_body(state, "Earth")
    state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    compare = state.tool.compare_plans(state)
    assert compare["direct_miss"] > 4.0 * compare["transfer_miss"]
    assert 0.4 < compare["direct_miss"] < 0.9      # measured ~0.6395 AU
    assert compare["transfer_miss"] < 0.2


def test_compare_plans_reports_the_crafts_own_sideways_speed(state):
    from src import maneuver
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    index = state.sim.world.index_of(craft.id)
    state.tool.target_id = _mars_id(state)
    compare = state.tool.compare_plans(state)

    _attractor, _mu, rel_pos, rel_vel = maneuver.craft_state(state.sim.world, index)
    real_speed = float(np.hypot(rel_vel[0], rel_vel[1]))
    assert abs(compare["sideways"] - real_speed) / real_speed < 0.03
    assert 25.0 < units.to_kms(compare["sideways"]) < 35.0


def test_compare_plans_is_none_with_no_craft(state):
    state.selected_id = None
    assert state.tool.compare_plans(state) is None


def test_compare_plans_is_none_with_no_target(state):
    _click_body(state, "Earth")
    state.tool._launch(state)
    state.tool.target_id = None
    assert state.tool.compare_plans(state) is None


def test_compare_plans_survives_the_target_being_deleted_mid_plan(state):
    _click_body(state, "Earth")
    state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    state.tool.compare_plans(state)
    world = state.sim.world
    world.remove(world.index_of(state.tool.target_id))
    state.sim.refresh()
    assert state.tool.compare_plans(state) is None



def test_the_comparisons_transfer_is_the_plan_the_transfer_button_writes(state):
    """compare_plans flies the Hohmann transfer in memory only; what it reports
    must be what pressing "Work out the transfer" then actually loads."""
    from src.app.tools import _closest_approach_for_plan
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    compared = state.tool.compare_plans(state)
    state.tool._plan_transfer(state)
    world = state.sim.world
    flown = _closest_approach_for_plan(world, world.index_of(craft.id),
                                       world.index_of(state.tool.target_id), craft.plan)
    written = (sum(abs(node.prograde) for node in craft.plan), flown["distance"])
    reported = (compared["transfer_dv"], compared["transfer_miss"])
    assert reported == pytest.approx(written, rel=1e-9), (
        "the comparison's transfer (dv, miss) %r differs from the plan the Hohmann "
        "button writes %r: compare_plans and _plan_transfer must build the same two "
        "burns (same refine_window wait, same depart/arrive dv), or the panel "
        "promises a transfer the button does not fly" % (reported, written))

def test_comparing_and_drawing_plans_never_mutates_the_world(state):
    """Measuring a plan by flying it would corrupt the simulation -- the one
    defect that matters most here.  Set the plan, measure it, restore it is
    the most likely way this gets broken, so ``craft.plan`` and
    ``world.time`` are snapshotted too, not just position, velocity and
    fuel."""
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    world = state.sim.world
    index = world.index_of(craft.id)

    pos_before = np.array(world.pos)
    vel_before = np.array(world.vel)
    fuel_before = craft.fuel_dv
    plan_before = craft.plan
    time_before = world.time

    state.tool.compare_plans(state)
    surface = pygame.Surface(SIZE)
    state.tool._draw_paths(surface, state, craft, index)

    assert np.array_equal(world.pos, pos_before)
    assert np.array_equal(world.vel, vel_before)
    assert craft.fuel_dv == fuel_before
    assert craft.plan == plan_before == ()
    assert world.time == time_before


def test_pressing_a_with_no_craft_does_nothing(state):
    event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a, mod=0)
    state.tool.on_event(event, state)
    assert state.tool._craft(state) is None


def test_pressing_a_with_no_target_does_nothing(state, monkeypatch):
    """A key never passes ``UiLayer.perform``'s ``clickable`` gate, so the
    ``K_a`` branch re-checks its own precondition (a craft and a locked
    target) before calling ``_aim_direct`` at all.  Asserting only
    ``craft.plan == ()`` affords that check to be deleted, since
    ``_aim_direct`` bails on a missing target internally anyway -- so this
    spies on the call itself."""
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    calls = []
    monkeypatch.setattr(state.tool, "_aim_direct", lambda s: calls.append(s))
    event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a, mod=0)
    state.tool.on_event(event, state)
    assert craft.plan == ()
    assert calls == []


def test_a_craft_stopped_dead_produces_no_direct_plan(state):
    """The reported bug: zeroing the craft's velocity (``0``,
    ``state.stop_selected``) leaves it close enough to exactly radial that
    the old ``abs(det) < 1e-12`` guard passed on float noise, handing back a
    burn of hundreds of thousands of AU/day -- 647,410,222 km/s in the
    reviewer's measurement, ~2000c.  ``_direct_node`` must refuse instead,
    and the overlay -- which used to call ``hud.format_speed(None)`` and
    raise ``TypeError`` in ``units.to_kms`` once this guard actually
    triggered -- must still draw."""
    _click_body(state, "Earth")
    state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    state.stop_selected()

    assert state.tool._direct_node(state) is None
    compare = state.tool.compare_plans(state)
    assert compare is not None
    assert compare["direct_dv"] is None

    surface = pygame.Surface(SIZE)
    state.tool.draw_overlay(surface, state, _font())


def test_pressing_a_sets_a_single_burn_direct_plan(state):
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a, mod=0)
    state.tool.on_event(event, state)
    assert len(craft.plan) == 1


def test_the_direct_button_exists_with_the_hotkey_a(state, ui):
    _click_body(state, "Earth")
    state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    control = next(c for c in _rows(state, ui) if c.id == "fly.direct")
    assert control.hotkey == "A"
    assert control.enabled


def test_the_comparison_overlay_is_actually_drawn(state, monkeypatch):
    """Locking a target also draws the SELECT ring, the DANGER conic and the
    "Passes Mars at ..." line, so comparing a target-locked overlay against a
    no-target one (as this test used to) still passes with ``_draw_comparison``
    stubbed to a no-op.  Calling ``_draw_comparison`` directly, once with the
    real comparison and once with it forced to ``None``, isolates the block
    it is actually responsible for."""
    _click_body(state, "Earth")
    state.tool._launch(state)
    state.tool.target_id = _mars_id(state)
    font = _font()
    line = font.height + 2

    with_compare = pygame.Surface(SIZE)
    state.tool._draw_comparison(with_compare, state, font, 10, 10, line)

    without_compare = pygame.Surface(SIZE)
    monkeypatch.setattr(state.tool, "compare_plans", lambda s: None)
    state.tool._draw_comparison(without_compare, state, font, 10, 10, line)

    assert _painted(with_compare) != _painted(without_compare)


def test_a_plan_the_tank_cannot_afford_says_so(state):
    """A finite tank only teaches anything if the interface admits when the
    plan costs more than it holds.  Otherwise the child waits 430 days for a
    burn that fires at a fifteenth of its size and goes nowhere."""
    from src import maneuver
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    craft.fuel_dv = units.from_ms(200.0)
    craft.plan = (maneuver.Maneuver(state.sim.world.time + 40.0,
                                    units.from_ms(3000.0)),)
    assert state.tool.shortfall_ms(state) > 2700.0


def test_a_plan_within_the_tank_reports_no_shortfall(state):
    from src import maneuver
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    craft.plan = (maneuver.Maneuver(state.sim.world.time + 40.0,
                                    units.from_ms(1000.0)),)
    assert state.tool.shortfall_ms(state) == 0.0


def test_the_shortfall_counts_the_whole_plan_not_just_the_next_burn(state):
    """Two burns of 3,000 against a 5,000 tank: each fits, the pair does not."""
    from src import maneuver
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    craft.fuel_dv = units.from_ms(5000.0)
    now = state.sim.world.time
    craft.plan = (maneuver.Maneuver(now + 10.0, units.from_ms(3000.0)),
                  maneuver.Maneuver(now + 20.0, units.from_ms(3000.0)))
    assert abs(state.tool.shortfall_ms(state) - 1000.0) < 1.0


def test_the_warning_is_actually_drawn(state):
    from src import maneuver
    _click_body(state, "Earth")
    craft = state.tool._launch(state)
    craft.fuel_dv = units.from_ms(100.0)
    craft.plan = (maneuver.Maneuver(state.sim.world.time + 40.0,
                                    units.from_ms(3000.0)),)
    rich = pygame.Surface(SIZE)
    state.tool.draw_overlay(rich, state, _font())
    craft.fuel_dv = units.from_ms(9300.0)
    plain = pygame.Surface(SIZE)
    state.tool.draw_overlay(plain, state, _font())
    assert (pygame.image.tostring(rich, "RGB")
            != pygame.image.tostring(plain, "RGB"))
