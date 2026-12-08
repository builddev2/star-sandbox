# View and display (toggles, zoom, help, explain panel, window)

## Sub-features

- View toggles in the top bar (`VIEW_BUTTONS`, `UiLayer._build_view_buttons`, `src/app/ui.py`):
  `view.trails` / T, `view.sizes` / R (real sizes), `view.labels` / L, `view.explain` / Y,
  `view.grid` / G, `view.window` / W, `view.fullscreen` / Cmd+F, `view.help` / `?`. Keys are
  routed in `src/app/input.py`; Cmd/Ctrl+F also works while a dialog is up.
- Display buttons need a `DisplayContext` (`NEEDS_DISPLAY`): `view.grid` is enabled only when
  `ctx.usable_grids` has more than one entry (`UiLayer._build_view_buttons`, `src/app/ui.py`);
  `view.window` steps the window through `config.WINDOW_FRACTIONS` (Full width, Two thirds,
  Half screen, One third; opens at Two thirds) via `AppState.cycle_window_size`;
  `view.fullscreen` calls `ctx.toggle_fullscreen`. `App.step_once` rebuilds the pixel-sized
  stack when the buffer changes shape.
- Zoom cluster, bottom right (`_build_zoom_cluster`): `view.zoom` (payload +1 / -1, keys
  `+`/`=` and `-`), `view.zoom_slider` (click or drag on the track ->
  `Camera.set_zoom_fraction`), `view.home` / H (`Camera.reset_view`). The mouse wheel zooms
  about the cursor (`input.py`), or scrolls the Bodies list when the cursor is over a panel
  (`UiLayer.on_event`).
- Help: `view.help` or `?` opens the shortcut panel (`hud.draw_help`); its close button, Esc,
  or any left-click that is not the close button closes it (inside the panel too), and that
  click does nothing else.
- Explain panel (`src/render/explain.py` `ExplainPanel`, recorded by `ExplainRecorder` in
  `src/app/state.py`, built from `src/explain.py`): after an edit burst settles
  (`SETTLE_MS` 350 ms of quiet) a "WHAT CHANGED" panel appears at `widgets.overlay_x`;
  `explain.close` dismisses it (the next edit brings it back); `explain.maths` ("Show the
  maths" / "Hide the maths") appears when the report has formulas. Y turns the layer off.
- Inspector and list chrome: `inspector.expand` (chevron on the inspector,
  `AppState.toggle_inspector_expanded`), `panel.bodies.close` (X on the Bodies list).

## How to get to it (user POV)

The icon row at the top right: trails, real sizes, labels, explain, grid, window, fullscreen,
`?`, then the save and power buttons. The +, slider, - and home buttons sit at the bottom
right. Edit a body (3, then +) and the "WHAT CHANGED" panel appears top left a moment later.

## Driving it with the verify harness

- `view_controls`: each of `view.trails`, `view.labels`, `view.sizes`, `view.explain` is
  clicked and then reverted by its key (T, L, R, Y); `view.zoom` +1, `-`, `=`, `view.home`
  (zoom back to home exactly); click near the slider's top (fraction > 0.9) then H; wheel
  down over empty space zooms out; `view.help` then Esc, `?` then a click outside;
  `inspector.expand` both ways; B then `panel.bodies.close`; select Mars, Edit, mass + ->
  explain report after 30 frames, `explain.maths` both ways if offered, `explain.close`
  dismisses; `view.window` then W until the label is back to the opening one (size
  restored); `view.fullscreen` then Ctrl+F (restored); `view.grid` round trip only if it is
  enabled. Golden pins, per toggle, [flipped by the button, restored by the key], the help
  sequence, the window labels walked and the display buttons' enabled flags.
- screens.py shows labels and trails at their defaults on every scenario screenshot.

## Gotchas

- Under the dummy driver there is one usable grid, so `view.grid` is drawn disabled and its
  path is not exercised; window/fullscreen run against SDL's dummy window, which proves the
  rebuild path, not what a Mac's real display (Retina scale, a real window manager) does.
- Window and fullscreen change the buffer size, and with it every body's screen position:
  a flow that uses them must put the size back before the next flow (functional.py runs
  `view_controls` just before `quit`).
- The wheel acts on the Bodies list instead of the camera when the last mouse position is
  over any panel; move the mouse to empty space (`not app.ui.blocks(pos)`) first.
- Known product gap (seen 2026-12-02, at the dummy driver's 683x703 window): the "Show / Hide
  the maths" button is placed at `rect.bottom - btn_h - gap` (`UiLayer._build_explain`), but
  `ExplainPanel.rect` sizes the panel to its text lines alone, so the button covers the last
  line of the explanation. The flow does not assert on layout; do not add a check that
  passes because of it.
