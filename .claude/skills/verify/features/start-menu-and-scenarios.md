# Start menu and scenarios

## Sub-features

- Opening menu New / Load / Quit, world frozen behind it (`AppState.open_start`, called from
  `App.__init__` in `src/app/main.py`; buttons `start.new`, `start.load`, `start.quit` in
  `UiLayer._build_start`, `src/app/ui.py`).
- New: `AppState.start_new` closes the dialog and unpauses (`src/app/state.py`).
- Load from the menu: `start.load` -> `AppState.open_load` (slot list, load only).
  **Not driven by any flow** (the in-game load is, see save-load.md).
- Quit from the menu: `start.quit` / Q -> `AppState.quit_now`, no arming. Not driven.
- Scenarios the player can pick: `state.SCENARIOS = ("solar_system", "black_hole")`, labels
  "Solar" / "Hole" (`SCENARIO_LABELS`), built by `src/scenarios.py` `solar_system()` (15 bodies
  with moons) and `black_hole()` (4 bodies: "Black hole", "Doomed", "Wanderer", "Far one").
  `two_body()` exists in `src/scenarios.py` but is not reachable from the UI.
- Picking a scenario: `scenario.cycle` (`AppState.cycle_scenario`) only changes the choice;
  `sim.reset` / F5 (`AppState.reset` -> `Simulation.reset(scenario)`, `src/sim.py`) loads it.

## How to get to it (user POV)

Launch the game: the menu is up and nothing moves. Click New (or press N). In game, the
bottom transport bar's first button shows the scenario label ("Solar"); clicking it toggles
to "Hole"; then click Restart (or F5) to load it.

## Driving it with the verify harness

- `start_menu_new`: asserts `dialog.kind == "start"` at boot, clicks `start.new`, asserts no
  dialog and not paused.
- `cycle_scenarios`: for each scenario, `scenario.cycle` then `sim.reset`; records
  `[scenario, n, sorted names]`; asserts the order is `SCENARIOS[1:] + SCENARIOS[:1]`.
  Golden pins n (4 for black_hole, 15 for solar_system) and names.
- `black_hole_scenario`: clicks `scenario.cycle` until "black_hole", `sim.reset`, 300 frames,
  expects a `swallow` impact and fewer bodies.
- smoke.py visits every scenario the same way (button + Restart) at four speeds.
- screens.py renders each scenario at frames 0/30/120/300 (setup via state, not events);
  `cmp-screens` requires numba and numpy PNGs to be pixel-identical.

## Gotchas

- The start dialog owns every event (`src/app/input.py` `handle_event` -> `dialog_key`):
  keys like 1-5 or Space do nothing until New is pressed.
- `scenario.cycle` without Restart changes only the label; a check that cycles and then
  reads the world sees the old scenario.
- Adding a scenario to `SCENARIOS` changes `cycle_scenarios` and the golden; screens get new
  files and smoke gets longer segments.
