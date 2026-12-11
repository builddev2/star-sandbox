# Tools (Look, Throw, Edit, Fly, Measure) and body actions

## Sub-features

- Tool switch by key 1-5 (`TOOLS` dict at the end of `src/app/tools.py`; routed in
  `src/app/input.py`) and by the hotbar buttons `tool.look`, `tool.throw`, `tool.edit`,
  `tool.fly`, `tool.measure` (`TOOL_BUTTONS` in `src/app/ui.py`).
- Look (`SelectTool`): click selects, drag pans (`DragPan`); Bodies list (`panel.bodies` / B,
  rows `select.body` payload body id, `list.scroll`), Tab cycles selection.
- Body actions on the selection (`_build_inspector_actions`, `src/app/ui.py`): `body.delete` /
  Del or Backspace (`AppState.delete_selected`), `body.stop` / 0, `body.follow` / F,
  `body.flyto` (double-click).
- Throw (`LaunchTool`): presets `PRESETS` in `src/app/tools.py` (Asteroid, Rocky planet, Ice
  planet, Gas giant, Star, Black hole) by `throw.preset` payload 0-5, or keys 2-6 while in
  Throw for presets 1-5 (Rocky planet..Black hole; Asteroid has no key there); drag-release
  aims and spawns (`LaunchTool._launch`); click without drag spawns at rest;
  `throw.circular`, `throw.target` / X. Star / Black hole presets: not driven.
- Edit (`EditTool`): `edit.field` rows, `edit.step` (+/-, payload `(field, +-notches)`),
  Up/Down pick a row and Left/Right step it, `edit.lock` (payload field) / K on the picked row,
  `edit.unlock_all` / U, `edit.collapse` / C (enabled for stars only; a hole gets no
  Collapse button, only Unlock all). Setters live in `src/edits.py`; the explain report in
  `src/explain.py` (panel: see view-and-display.md). Lock/unlock/collapse: not driven by any
  flow.
- Fly (`FlyTool`): `fly.launch` spawns a craft beside the selected body (`FlyTool._launch`);
  `fly.when` / `fly.prograde` / `fly.radial` steppers build a `Maneuver` plan
  (`src/maneuver.py`); Up/Down pick a row, Left/Right step it; `fly.target` / X then click a
  body (approach readout); `fly.hohmann` / M, `fly.direct` / A, `fly.clear` / N,
  `fly.refuel`. Target/Hohmann/direct: not driven.
- Measure (`MeasureTool`): click A, `measure.target` / X then click B -> readout "Apart ..."
  (`readout_lines`), P / `measure.time` starts `AppState.start_timer` (`src/app/state.py`),
  `measure.stop` ends it.
- Undo: the game has none; `undo` records its absence.

## How to get to it (user POV)

Press 1-5 or click the five icons centred above the transport bar. Pick a body by clicking
it or its row in the Bodies list (B). In Throw, press 2-6 or click a preset, then drag in
empty space. Edit shows field rows with -/+; Fly shows Launch craft and the plan steppers;
Measure shows the ruler readout at the top-left overlay.

## Driving it with the verify harness

- `tools_by_hotkey`: for every key in `TOOLS`: 1 then the key, asserts `tool_name`; then
  1,2,3 asserts Throw with preset index 2 (3 picks a preset inside Throw, not Edit).
- `tools_by_button`: clicks each `TOOL_BUTTONS` id, asserts the label.
- `throw_body`: key 2, drag near the Sun -> one new "Asteroid", selected; `throw.preset` 3 then
  drag -> "Gas giant".
- `fly_craft`: select Earth in the list, key 4, `fly.launch` (one craft), 3x `fly.prograde`
  +1 (plan exists), Up + Right, 240 frames; records fuel and velocity change.
- `edit_field`: select Mars, key 3, `edit.step ("mass", 3)` then Right -> mass strictly rises.
- `delete_body`: Jupiter via `body.delete`, Saturn via Del -> n drops by 2, ids gone.
- `measure`: key 5, click an isolated body, X, click another -> "Apart" line; P -> timer.
- smoke.py presses one tool hotkey per segment and throws once per scenario.

## Gotchas

- Inside Throw, keys 2-6 are presets 1-5 (`LaunchTool.on_event`): key 2 is Rocky planet, not
  Asteroid; key 1 is not consumed and switches to Look, so press 1 first to switch tools.
- Interface first, then tool, then globals (`src/app/input.py`): a click on a button never
  aims a throw; a click must avoid `app.ui.blocks(pos)` to reach the tool.
- `measure` picks bodies by screen position (`H.isolated_bodies`): it needs two bodies 24 px
  apart and away from the UI, which depends on window size (`config.open_display`).
- Hotkeys do not inherit a control's `enabled=False` (CLAUDE.md): a key path must repeat the
  precondition; a flow that only clicks buttons misses key-only bugs, so flows use both.
- `body.follow` and F both toggle follow (`toggle_follow`, `src/app/state.py` :364; F at
  `src/app/input.py` :74): a second press of either turns follow off. `follow_selected`
  (`src/app/state.py` :360) only turns it on.
- Edit on a craft: a craft has no edit fields (`edit_fields`, `src/edits.py` :65), so
  Left/Right/drag (`EditTool._scrub`, `src/app/tools.py` :770) and K (`EditTool._toggle_lock`,
  `src/app/tools.py` :685) do nothing, and `controls()` clamps `field_index` at 0
  (`src/app/tools.py` :601). Covered by `tests/test_tools_edit.py`, not by a flow.
- Asteroid's `throw.preset` button shows no hotkey (`LaunchPreset(None, "Asteroid", ...)` and
  `PRESET_KEYS`, `src/app/tools.py` :199, :209); the other five presets (Rocky planet..Black hole) show keys 2-6.
- Overlay lines are cut to the view by `src/render/clip.py` (Liang-Barsky
  `clip.draw_polyline` / `clip.draw_segment`): Throw's aim conic, Fly's predicted paths,
  comparison and assist arrows, and the Measure ruler. An off-screen Fly burn-node marker is
  omitted (`clip.point`), not moved to the edge. This replaced a per-axis +-32000 clamp that
  bent lines leaving the screen. Still unclipped (raw `int(world_to_screen)` to pygame): the
  Throw / Fly / Measure target rings (`src/app/tools.py`) and trails
  (`WorldRenderer._draw_trails`, `src/render/draw.py`; only a whole-trail bbox reject). No
  verify screenshot frames a zoomed overlay, so this is covered by `tests/test_line_clip.py`
  under `verify.sh --full` and CI's `tests-no-numba` job (numpy path), not by cmp-screens.
