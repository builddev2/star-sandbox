# Save / load

## Sub-features

- Three slots `slot1..3.json` in `saves/` beside `run.command` (`src/app/saves.py`
  `default_directory`, `SlotStore`); write via `.tmp` + `os.replace`.
- In-game dialog: S or `game.saves` -> `AppState.toggle_saves` / `open_saves` (pauses,
  remembering the prior pause). Rows: `slot.save`, `slot.load`, `slot.rename`, `slot.name`
  (text field), `dialog.close` / Esc (`UiLayer._build_slots`, `src/app/ui.py`).
- Save: `AppState.save_slot` -> `save.to_data` (`src/save.py`): header (version, name,
  saved_at, summary), world (time, next_id, every body's fields incl. look, spin, rings, locks,
  plan, fuel, temperature), session (`save.Session`: scenario, time index, pause, view
  toggles, selection, camera centre, follow, `au_across`). A full slot, readable or not,
  needs a second press (armed); a readable slot keeps its name, an unreadable one gets the
  default name (`src/app/state.py`).
- Load: `AppState.load_slot` -> `save.from_data` validates before mutating, refuses bad files
  (`SaveFormatError`; slot shown as "Can't read"), then `_apply_session`, clears explain,
  effects, timer; restores the saved pause state.
- Rename (`begin_rename` ... `rename_commit`), load from the start menu (`start.load`), and
  overwrite arming: **not driven by any flow**.

## How to get to it (user POV)

Press S (or the floppy icon top right). The dialog lists three slots; Save writes the current
game, Load replaces it, Rename edits the label. Esc or S closes it, except: with
"Overwrite?" armed, Esc only disarms (a second Esc closes) while S still closes; while
renaming, Esc cancels the rename and the dialog stays open (Esc twice closes); S is typed
into the name like any other letter.

## Driving it with the verify harness

- `save_load`: 25 frames; T, L, `]` and select Mars from the list (non-default view state);
  Space (pause), S -> dialog `saves`; `slot.save` 1 -> `slot1.json` exists in the scratch
  saves dir; Esc; Space, T, L, `[`; throw a body; 30 frames; S, `slot.load` 1. Asserts: dialog
  closed; n, pos, vel, mass, time bit-identical to the moment of saving; **every body
  attribute** (name, kind, material, look, rings, spin, disk, seed, born_day, event_id,
  no_collide_until, locks, fuel, plan, temperature, radius) and the view settings (scenario,
  time index, trails, labels, sizes, explain, list, selection, follow) equal to before the
  save, read straight off the world; the file re-serialised from the loaded state equals the
  file minus `saved_at`.
- `repo-saves-untouched` (verify.sh): fingerprint of the repo's real `saves/` before and after.

## Gotchas

- Always construct the App with a scratch `saves_dir`; `App(saves_dir=None)` writes to the
  player's real `saves/`.
- The re-serialisation check alone is circular (it goes through the same `save.to_data`): a
  field dropped on save is also dropped on re-save. The body-attribute comparison is what
  caught breakit's `save-drops-look` mutation (from_data reads `look` with `.get`, so the
  file still loads).
- Pause before saving: a save made running loads running, and the frame that handles the
  Load click would advance physics before the comparison.
- The camera is saved as `au_across`, and zoom is clamped on load; the flow does not compare
  zoom.
