# star-sandbox feature map (for the verify skill)

One file per user-facing feature. Each has exactly four sections -- `Sub-features`,
`How to get to it (user POV)`, `Driving it with the verify harness`, `Gotchas` -- and cites
the source it describes, so one reader per file can check it against `src/`.

| feature | file | functional flows (scripts/functional.py) | other checks |
|---|---|---|---|
| start menu and scenarios | [start-menu-and-scenarios.md](start-menu-and-scenarios.md) | `start_menu_new`, `cycle_scenarios`, `black_hole_scenario` | smoke, screens, events |
| tools (Look, Throw, Edit, Fly, Measure; body actions) | [tools.md](tools.md) | `tools_by_hotkey`, `tools_by_button`, `throw_body`, `fly_craft`, `edit_field`, `delete_body`, `measure`, `undo` | smoke (tool hotkeys 1-4, not Measure; a throw per scenario) |
| time controls (speed, pause, restart) | [time-controls.md](time-controls.md) | `time_speed`, `pause_unpause`, `restart_f5` | smoke (4 speeds per scenario) |
| save / load | [save-load.md](save-load.md) | `save_load` | repo-saves-untouched |
| collisions and destruction | [collisions-and-destruction.md](collisions-and-destruction.md) | `merge_slow`, `disrupt_fast`, `black_hole_scenario` | events + golden, cmp-events |
| view and display (toggles, zoom, help, explain panel, window) | [view-and-display.md](view-and-display.md) | `view_controls` (also `save_load` sets T, L) | screens |
| quit | [quit.md](quit.md) | `quit` | smoke (pygame.QUIT -> `App.run()` returns 0) |

All 19 flows: `start_menu_new tools_by_hotkey tools_by_button throw_body fly_craft edit_field
delete_body measure merge_slow disrupt_fast black_hole_scenario time_speed pause_unpause
save_load undo cycle_scenarios restart_f5 view_controls quit`. Each runs on both kernel paths; its
discrete observations must match `scripts/golden/functional.json` and its floats must agree
between paths (rtol 1e-9). CI runs these via `verify.sh --quick` on every push to main and PR.

Source anchors used throughout: `src/app/main.py` (App, step_once, run), `src/app/input.py`
(event routing, global keys), `src/app/ui.py` (every Control id, `UiLayer.perform`),
`src/app/tools.py` (tool classes, `TOOLS`), `src/app/state.py` (AppState: scenarios, time,
dialogs, saves, quit), `src/app/saves.py`, `src/save.py`, `src/collisions.py`,
`src/destruction.py`, `src/sim.py`, `src/fastkernels.py`, `src/_jitkernels.py`,
`src/scenarios.py`, `src/render/explain.py`, `src/render/clip.py` (overlay line clipping),
`src/app/config.py` (window sizes).

## Maintenance

- Edit scope of a maintenance pass is **only `.claude/skills/verify/`**: these files, SKILL.md,
  scripts, goldens. Never edit `src/` or `tests/` to make verification pass.
- A check that fails on a tree whose behaviour should not have changed is a **product
  regression: report it** (flow, log lines, evidence dir), do not loosen the check, drop the
  flow or regenerate a golden over it.
- When the source moved (a control id renamed, a key rebound, a scenario added): update the
  feature file, the flow in `functional.py`, and only then the golden -- from a clean tree,
  with both kernel paths agreeing -- and re-run `breakit.sh` (its mutation table pins exact
  source text and reports ERROR when that text moved).
- New user-facing feature: add a file here with the same four sections, a flow in
  `functional.py`, a row in the table above, and ideally a breakit mutation that the new flow
  catches.
